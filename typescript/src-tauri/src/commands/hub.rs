/*!
 * Daemon hub commands: start/stop the `nglab::hub` (Go crypto daemon + C++
 * HFT daemon and their IPC readers) and forward its streams to the UI.
 *
 * Commands: `hub_start`, `hub_stop`, `hub_status`; each returns a
 * [`HubSnapshot`].
 *
 * Events (emitted while the hub runs):
 *
 * | Event | Payload | Rate |
 * | :--- | :--- | :--- |
 * | `hub://status` | [`HubSnapshot`] (`{running, status: HubStatus}`) | on every change, plus a final `running: false` after stop |
 * | `hub://telemetry` | [`HubTelemetry`] (one C++ `MetricsBlock` snapshot) | at most every [`TELEMETRY_INTERVAL`], only when it changed |
 * | `hub://frame` | [`HubFrameBatch`] | at most every [`FRAME_FLUSH_INTERVAL`] |
 *
 * Frame encoding: each entry of `HubFrameBatch::frames` is ONE serialized
 * `nglab.v1.Frame` protobuf message (no length prefix), carried as a JSON array
 * of byte values (`number[]`, 0..=255). The UI decodes it with the generated
 * types: `fromBinary(FrameSchema, Uint8Array.from(bytes))`. A byte array was
 * picked over base64 so neither side needs an extra codec dependency; frames
 * are coalesced (below), so the JSON overhead stays bounded.
 *
 * Throttling: frames are coalesced per key between flushes. Every frame kind
 * of `nglab.v1` is a full snapshot (ADR-0013), so only the latest frame per key
 * is kept: ticks and positions per (venue, symbol), orders per (venue, id or
 * client id), balances per (venue, asset), heartbeats per daemon. No update of
 * a distinct key is lost, only superseded snapshots of the same key.
 */

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use nglab::hub::{Hub, HubConfig, HubHandle, HubStatus};
use nglab::pb::{encode_frame, frame::Payload, Frame, HftTelemetry, FRAME_LEN_PREFIX};
use serde::Serialize;
use tauri::{AppHandle, Emitter, State};
use tokio::sync::{broadcast, watch, Mutex};
use tokio::task::JoinHandle;

/// Event carrying a [`HubSnapshot`] whenever the hub status changes.
pub const STATUS_EVENT: &str = "hub://status";
/// Event carrying a [`HubTelemetry`] snapshot of the HFT metrics block.
pub const TELEMETRY_EVENT: &str = "hub://telemetry";
/// Event carrying a [`HubFrameBatch`] of protobuf-encoded frames.
pub const FRAME_EVENT: &str = "hub://frame";

/// Minimum interval between two `hub://telemetry` events (4 Hz).
pub const TELEMETRY_INTERVAL: Duration = Duration::from_millis(250);
/// Interval at which coalesced frames are flushed as one `hub://frame` event (10 Hz).
pub const FRAME_FLUSH_INTERVAL: Duration = Duration::from_millis(100);
/// Most distinct frames kept for one batch; frames for new keys beyond it are
/// counted in [`HubFrameBatch::dropped`].
pub const MAX_FRAMES_PER_BATCH: usize = 2048;
/// How long `hub_stop` (and app exit) waits for the final status event.
const STATUS_DRAIN_TIMEOUT: Duration = Duration::from_secs(5);

/**
 * Hub state as returned by the commands and the `hub://status` event.
 */
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HubSnapshot {
    /** Whether a hub is currently started (between `hub_start` and `hub_stop`). */
    pub running: bool,
    /** Combined daemon and IPC link status (all `null` when never started). */
    pub status: HubStatus,
}

/**
 * JSON view of one `nglab.v1.HftTelemetry` (a stable read of the C++
 * shared-memory `MetricsBlock` v1).
 *
 * Counters and latencies are JSON numbers: exact in JavaScript up to 2^53.
 * The raw TSC and the nanosecond wall clock routinely exceed 2^53, so they are
 * sent as decimal strings; `last_write_unix_ms` is a lossless-enough number for
 * display.
 */
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HubTelemetry {
    /** Seqlock counter of the snapshot (always even). */
    pub seq: u64,
    /** Ticks processed since the daemon started. */
    pub ticks_processed: u64,
    /** Orders matched since the daemon started. */
    pub orders_matched: u64,
    /** Median tick-to-decision latency, nanoseconds. */
    pub p50_latency_ns: u64,
    /** 99th percentile tick-to-decision latency, nanoseconds. */
    pub p99_latency_ns: u64,
    /** Maximum tick-to-decision latency observed, nanoseconds. */
    pub max_latency_ns: u64,
    /** Raw TSC at the last publish, as a decimal string. */
    pub last_write_tsc: String,
    /** Wall-clock time of the last publish, ns since the Unix epoch, as a decimal string. */
    pub last_write_unix_nanos: String,
    /** Wall-clock time of the last publish, ms since the Unix epoch. */
    pub last_write_unix_ms: i64,
    /** Best bid of the engine's book at the last publish. */
    pub best_bid: f64,
    /** Best ask of the engine's book at the last publish. */
    pub best_ask: f64,
    /** Latency histogram (32 buckets; bucket i counts [2^i, 2^(i+1)) ns). */
    pub latency_hist: Vec<u64>,
}

impl From<&HftTelemetry> for HubTelemetry {
    fn from(t: &HftTelemetry) -> Self {
        Self {
            seq: t.seq,
            ticks_processed: t.ticks_processed,
            orders_matched: t.orders_matched,
            p50_latency_ns: t.p50_latency_ns,
            p99_latency_ns: t.p99_latency_ns,
            max_latency_ns: t.max_latency_ns,
            last_write_tsc: t.last_write_tsc.to_string(),
            last_write_unix_nanos: t.last_write_unix_nanos.to_string(),
            last_write_unix_ms: t.last_write_unix_nanos.div_euclid(1_000_000),
            best_bid: t.best_bid,
            best_ask: t.best_ask,
            latency_hist: t.latency_hist.clone(),
        }
    }
}

/**
 * One throttled batch of frames from the crypto daemon (see the module docs
 * for the encoding).
 */
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct HubFrameBatch {
    /** Serialized `nglab.v1.Frame` messages, latest per key, as byte arrays. */
    pub frames: Vec<Vec<u8>>,
    /** Frames received from the hub since the previous batch (before coalescing). */
    pub received: u64,
    /** Frames lost since the previous batch (hub broadcast lag or batch overflow). */
    pub dropped: u64,
}

/// Coalescing key of a frame: a frame replaces the pending one with the same key.
fn frame_key(frame: &Frame) -> Option<String> {
    Some(match frame.payload.as_ref()? {
        Payload::Tick(t) => format!("tick|{}|{}", t.venue, t.symbol),
        Payload::Position(p) => format!("position|{}|{}", p.venue, p.symbol),
        Payload::Order(o) if o.id != 0 => format!("order|{}|#{}", o.venue, o.id),
        Payload::Order(o) => format!("order|{}|{}", o.venue, o.client_id),
        Payload::BalanceUpdate(b) => format!("balance|{}|{}", b.venue, b.asset),
        Payload::Heartbeat(h) => format!("heartbeat|{}", h.daemon),
        Payload::HftTelemetry(_) => "hft_telemetry".to_owned(),
    })
}

/// Latest-per-key frame buffer between two `hub://frame` flushes.
#[derive(Debug, Default)]
struct FrameCoalescer {
    /// Pending frames in first-seen order.
    pending: Vec<Arc<Frame>>,
    /// Key -> index into `pending`.
    index: HashMap<String, usize>,
    received: u64,
    dropped: u64,
}

impl FrameCoalescer {
    fn push(&mut self, frame: Arc<Frame>) {
        self.received += 1;
        let Some(key) = frame_key(&frame) else {
            // The hub never forwards payload-less frames; nothing to show.
            return;
        };
        if let Some(&slot) = self.index.get(&key) {
            self.pending[slot] = frame;
        } else if self.pending.len() < MAX_FRAMES_PER_BATCH {
            self.index.insert(key, self.pending.len());
            self.pending.push(frame);
        } else {
            self.dropped += 1;
        }
    }

    fn record_lag(&mut self, skipped: u64) {
        self.dropped += skipped;
    }

    fn is_empty(&self) -> bool {
        self.pending.is_empty() && self.received == 0 && self.dropped == 0
    }

    /// Takes the pending batch, leaving the coalescer empty.
    fn flush(&mut self) -> HubFrameBatch {
        self.index.clear();
        let frames = self
            .pending
            .drain(..)
            .filter_map(|frame| match encode_frame(&frame) {
                Ok(wire) => Some(wire[FRAME_LEN_PREFIX..].to_vec()),
                Err(err) => {
                    eprintln!("hub: dropping unencodable frame: {err}");
                    None
                }
            })
            .collect();
        HubFrameBatch {
            frames,
            received: std::mem::take(&mut self.received),
            dropped: std::mem::take(&mut self.dropped),
        }
    }
}

/// A started hub and the tasks forwarding its streams to the webview.
struct RunningHub {
    handle: HubHandle,
    /// Set to `true` to stop the frame and telemetry forwarders.
    cancel: watch::Sender<bool>,
    status_task: JoinHandle<()>,
    frame_task: JoinHandle<()>,
    telemetry_task: JoinHandle<()>,
}

/**
 * Managed Tauri state owning the (at most one) running hub.
 */
#[derive(Default)]
pub struct HubState {
    running: Mutex<Option<RunningHub>>,
}

impl HubState {
    /// Current snapshot (not running and all-`null` status when stopped).
    async fn snapshot(&self) -> HubSnapshot {
        match self.running.lock().await.as_ref() {
            Some(hub) => HubSnapshot {
                running: true,
                status: hub.handle.status(),
            },
            None => HubSnapshot {
                running: false,
                status: HubStatus::default(),
            },
        }
    }

    /// Starts the hub with `config` unless one is already running.
    async fn start(&self, app: AppHandle, config: HubConfig) -> HubSnapshot {
        let mut running = self.running.lock().await;
        if let Some(hub) = running.as_ref() {
            return HubSnapshot {
                running: true,
                status: hub.handle.status(),
            };
        }
        let handle = Hub::start(config);
        let (cancel, cancelled) = watch::channel(false);
        let status_task = tokio::spawn(forward_status(app.clone(), handle.subscribe_status()));
        let frame_task = tokio::spawn(forward_frames(
            app.clone(),
            handle.subscribe_frames(),
            cancelled.clone(),
        ));
        let telemetry_task = tokio::spawn(forward_telemetry(
            app,
            handle.subscribe_telemetry(),
            cancelled,
        ));
        let snapshot = HubSnapshot {
            running: true,
            status: handle.status(),
        };
        *running = Some(RunningHub {
            handle,
            cancel,
            status_task,
            frame_task,
            telemetry_task,
        });
        snapshot
    }

    /**
     * Stops the running hub (SIGTERM to both daemons, closes the loopback,
     * unmaps the shm segment) and its forwarders. Returns the final status, or
     * `None` if no hub was running.
     */
    pub async fn shutdown(&self) -> Option<HubStatus> {
        let hub = self.running.lock().await.take()?;
        hub.handle.shutdown().await;
        let final_status = hub.handle.status();
        // The frame broadcast stays open while the handle lives, so the frame
        // and telemetry forwarders are stopped explicitly.
        let _ = hub.cancel.send(true);
        for task in [hub.frame_task, hub.telemetry_task] {
            if let Err(err) = task.await {
                if err.is_panic() {
                    eprintln!("hub: forwarder panicked: {err}");
                }
            }
        }
        // The status channel closes once every component stopped; the status
        // forwarder then emits the final `running: false` snapshot and exits.
        drop(hub.handle);
        let mut status_task = hub.status_task;
        if tokio::time::timeout(STATUS_DRAIN_TIMEOUT, &mut status_task)
            .await
            .is_err()
        {
            eprintln!("hub: status forwarder did not finish; aborting it");
            status_task.abort();
        }
        Some(final_status)
    }
}

fn emit<S: Serialize + Clone>(app: &AppHandle, event: &str, payload: S) {
    if let Err(err) = app.emit(event, payload) {
        eprintln!("hub: failed to emit {event}: {err}");
    }
}

/// Emits every status change, then a final `running: false` snapshot once the
/// hub's status channel closes (after shutdown).
async fn forward_status(app: AppHandle, mut status: watch::Receiver<HubStatus>) {
    loop {
        let current = status.borrow_and_update().clone();
        emit(
            &app,
            STATUS_EVENT,
            HubSnapshot {
                running: true,
                status: current,
            },
        );
        if status.changed().await.is_err() {
            break;
        }
    }
    let last = status.borrow().clone();
    emit(
        &app,
        STATUS_EVENT,
        HubSnapshot {
            running: false,
            status: last,
        },
    );
}

/// Coalesces frames and emits them as one batch per [`FRAME_FLUSH_INTERVAL`].
async fn forward_frames(
    app: AppHandle,
    mut frames: broadcast::Receiver<Arc<Frame>>,
    mut cancelled: watch::Receiver<bool>,
) {
    let mut coalescer = FrameCoalescer::default();
    let mut flush = tokio::time::interval(FRAME_FLUSH_INTERVAL);
    flush.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            _ = cancelled.wait_for(|stop| *stop) => break,
            received = frames.recv() => match received {
                Ok(frame) => coalescer.push(frame),
                Err(broadcast::error::RecvError::Lagged(skipped)) => coalescer.record_lag(skipped),
                Err(broadcast::error::RecvError::Closed) => break,
            },
            _ = flush.tick() => {
                if !coalescer.is_empty() {
                    emit(&app, FRAME_EVENT, coalescer.flush());
                }
            }
        }
    }
    if !coalescer.is_empty() {
        emit(&app, FRAME_EVENT, coalescer.flush());
    }
}

/// Samples the telemetry channel every [`TELEMETRY_INTERVAL`] and emits it when
/// it changed.
async fn forward_telemetry(
    app: AppHandle,
    mut telemetry: watch::Receiver<Option<HftTelemetry>>,
    mut cancelled: watch::Receiver<bool>,
) {
    let mut sample = tokio::time::interval(TELEMETRY_INTERVAL);
    sample.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    loop {
        tokio::select! {
            biased;
            _ = cancelled.wait_for(|stop| *stop) => break,
            _ = sample.tick() => {
                match telemetry.has_changed() {
                    Ok(true) => {
                        let latest = telemetry.borrow_and_update().as_ref().map(HubTelemetry::from);
                        if let Some(latest) = latest {
                            emit(&app, TELEMETRY_EVENT, latest);
                        }
                    }
                    Ok(false) => {}
                    // No shm reader configured, or it shut down.
                    Err(_) => break,
                }
            }
        }
    }
}

/**
 * Starts the daemon hub with `HubConfig::from_env()` (both daemons, loopback
 * and shm readers; binaries from `NGLAB_CRYPTO_DAEMON_BIN` /
 * `NGLAB_HFT_DAEMON_BIN`) and begins emitting `hub://status`,
 * `hub://telemetry` and `hub://frame`. Idempotent: if the hub is already
 * running, returns its current snapshot.
 */
#[tauri::command]
pub async fn hub_start(app: AppHandle, state: State<'_, HubState>) -> Result<HubSnapshot, String> {
    Ok(state.start(app, HubConfig::from_env()).await)
}

/**
 * Stops the daemon hub and its event forwarders. Returns the final snapshot
 * (`running: false`); a no-op when the hub is not running.
 */
#[tauri::command]
pub async fn hub_stop(state: State<'_, HubState>) -> Result<HubSnapshot, String> {
    let status = state.shutdown().await.unwrap_or_default();
    Ok(HubSnapshot {
        running: false,
        status,
    })
}

/**
 * Returns the current hub snapshot.
 */
#[tauri::command]
pub async fn hub_status(state: State<'_, HubState>) -> Result<HubSnapshot, String> {
    Ok(state.snapshot().await)
}

#[cfg(test)]
mod tests {
    use super::*;
    use nglab::hub::{DaemonStatus, LinkStatus};
    use nglab::pb::{Heartbeat, Order, Tick};
    use nglab::pb::decode_frame;

    /// Decodes a flushed frame body (no length prefix) with the hub's codec.
    fn decode_body(body: &[u8]) -> Frame {
        let mut wire = u32::try_from(body.len()).unwrap().to_be_bytes().to_vec();
        wire.extend_from_slice(body);
        decode_frame(&wire).unwrap().unwrap().0
    }

    fn tick(symbol: &str, seq: u64) -> Arc<Frame> {
        Arc::new(Frame {
            payload: Some(Payload::Tick(Tick {
                symbol: symbol.into(),
                venue: "binance".into(),
                bid: 1.0,
                ask: 2.0,
                seq,
                ..Tick::default()
            })),
        })
    }

    #[test]
    fn coalesces_latest_frame_per_key_in_first_seen_order() {
        let mut c = FrameCoalescer::default();
        c.push(tick("BTC-USDT", 1));
        c.push(tick("ETH-USDT", 1));
        c.push(tick("BTC-USDT", 2));
        c.push(Arc::new(Frame {
            payload: Some(Payload::Heartbeat(Heartbeat {
                daemon: "crypto-daemon".into(),
                seq: 5,
                ..Heartbeat::default()
            })),
        }));
        c.push(Arc::new(Frame { payload: None }));
        let batch = c.flush();
        assert_eq!(batch.received, 5);
        assert_eq!(batch.dropped, 0);
        let decoded: Vec<Frame> = batch.frames.iter().map(|b| decode_body(b)).collect();
        assert_eq!(decoded.len(), 3);
        assert_eq!(decoded[0], *tick("BTC-USDT", 2));
        assert_eq!(decoded[1], *tick("ETH-USDT", 1));
        assert!(matches!(decoded[2].payload, Some(Payload::Heartbeat(_))));
        assert!(c.is_empty());
        assert_eq!(c.flush(), HubFrameBatch::default());
    }

    #[test]
    fn orders_key_by_id_or_client_id() {
        let order = |id: u64, client_id: &str| Frame {
            payload: Some(Payload::Order(Order {
                id,
                client_id: client_id.into(),
                venue: "hft-sim".into(),
                ..Order::default()
            })),
        };
        assert_eq!(frame_key(&order(7, "c")), frame_key(&order(7, "other")));
        assert_ne!(frame_key(&order(0, "a")), frame_key(&order(0, "b")));
        assert_eq!(frame_key(&Frame { payload: None }), None);
    }

    #[test]
    fn overflow_and_lag_are_counted_as_dropped() {
        let mut c = FrameCoalescer::default();
        for i in 0..MAX_FRAMES_PER_BATCH + 3 {
            c.push(tick(&format!("S{i}"), 1));
        }
        c.record_lag(10);
        let batch = c.flush();
        assert_eq!(batch.frames.len(), MAX_FRAMES_PER_BATCH);
        assert_eq!(batch.received, (MAX_FRAMES_PER_BATCH + 3) as u64);
        assert_eq!(batch.dropped, 13);
    }

    #[test]
    fn telemetry_json_keeps_large_values_exact() {
        let t = HftTelemetry {
            seq: 4,
            ticks_processed: 10,
            p99_latency_ns: 900,
            last_write_tsc: 9_007_199_254_740_993,
            last_write_unix_nanos: 1_764_000_000_123_456_789,
            latency_hist: vec![1; 32],
            ..HftTelemetry::default()
        };
        let json = serde_json::to_value(HubTelemetry::from(&t)).unwrap();
        assert_eq!(json["last_write_tsc"], "9007199254740993");
        assert_eq!(json["last_write_unix_nanos"], "1764000000123456789");
        assert_eq!(json["last_write_unix_ms"], 1_764_000_000_123_i64);
        assert_eq!(json["p99_latency_ns"], 900);
        assert_eq!(json["latency_hist"].as_array().unwrap().len(), 32);
    }

    #[test]
    fn snapshot_serializes_with_the_hub_status_shape() {
        let snapshot = HubSnapshot {
            running: true,
            status: HubStatus {
                crypto: Some(DaemonStatus::Running { pid: 1, since: 2 }),
                hft: None,
                loopback: Some(LinkStatus::Connecting),
                shm: None,
            },
        };
        assert_eq!(
            serde_json::to_value(&snapshot).unwrap(),
            serde_json::json!({
                "running": true,
                "status": {
                    "crypto": {"state": "running", "pid": 1, "since": 2},
                    "hft": null,
                    "loopback": {"state": "connecting"},
                    "shm": null,
                },
            })
        );
    }
}
