//! Tier-0 daemon hub: lifecycle of the Go and C++ daemons and their IPC readers.
//!
//! The Rust hub owns the polyglot processes (`moon/roadmaps/core_rust.md`
//! sections 2 and 4) and implements the reader side of the contracts in
//! `docs/adr/0013-polyglot-ipc-contracts.md`:
//!
//! | Component | Module | Talks to |
//! | :--- | :--- | :--- |
//! | [`Supervisor`] | [`supervisor`] | spawns, restarts, and stops one daemon process |
//! | [`LoopbackClient`] | [`loopback`] | Go `crypto-daemon` over `127.0.0.1:<port>` (length-prefixed `nglab.v1.Frame`) |
//! | [`ShmPoller`] | [`shm`] | C++ `hft_daemon` `MetricsBlock` v1 in POSIX shared memory (seqlock, read-only) |
//!
//! [`Hub::start`] wires them together and returns a cloneable [`HubHandle`],
//! the facade the Tauri layer stores in its state:
//!
//! ```no_run
//! # async fn demo() {
//! use nglab::hub::{Hub, HubConfig};
//!
//! let hub = Hub::start(HubConfig::from_env());
//! let mut status = hub.subscribe_status();
//! let mut frames = hub.subscribe_frames();
//! let mut telemetry = hub.subscribe_telemetry();
//! tokio::spawn(async move {
//!     while status.changed().await.is_ok() {
//!         let current = status.borrow_and_update().clone();
//!         println!("hub status: {}", serde_json::to_string(&current).unwrap());
//!     }
//! });
//! while let Ok(frame) = frames.recv().await {
//!     println!("frame from the crypto daemon: {frame:?}");
//! #   break;
//! }
//! let latest = telemetry.borrow_and_update().clone();
//! println!("latest HFT telemetry: {latest:?}");
//! hub.shutdown().await; // SIGTERM children, close the loopback, unmap shm
//! # }
//! ```
//!
//! Status types ([`HubStatus`], [`DaemonStatus`], [`LinkStatus`]) derive
//! `serde` and `ts_rs::TS` so they can be emitted to the UI unchanged.

pub mod loopback;
pub mod shm;
pub mod supervisor;
mod task;

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use tokio::sync::{broadcast, watch, Mutex};
use tokio::task::JoinHandle;
use ts_rs::TS;

use crate::pb::{Frame, HftTelemetry};

pub use loopback::{LoopbackClient, LoopbackConfig, LoopbackError, LoopbackStats};
pub use shm::{MetricsSnapshot, ShmConfig, ShmError, ShmPoller, ShmReader};
pub use supervisor::{
    pick_free_port, DaemonSpec, DaemonStatus, RestartMode, RestartPolicy, Supervisor,
};

/// Environment variable that overrides the HFT metrics segment name used by
/// [`HubConfig::from_env`] (default [`shm::DEFAULT_SHM_NAME`]).
pub const HFT_SHM_NAME_ENV: &str = "NGLAB_HFT_SHM_NAME";

/// Default capacity of the frame broadcast channel.
pub const DEFAULT_FRAME_BUFFER: usize = 1024;

/// State of an IPC link (the loopback connection or the shm mapping).
///
/// Serialized internally tagged, e.g. `{"state":"connected"}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum LinkStatus {
    /// Waiting for the peer: connecting to the daemon, or waiting for the
    /// segment to exist and be initialized.
    Connecting,
    /// Receiving fresh data.
    Connected,
    /// Attached, but the data stopped advancing (shm only).
    Stale,
    /// The last attempt failed (protocol error, incompatible segment, lost
    /// connection); the reader keeps retrying.
    Error {
        /// Human-readable cause.
        reason: String,
    },
    /// The reader was shut down.
    Closed,
}

/// Combined status of everything the hub manages. `None` marks a component
/// that is not enabled in the [`HubConfig`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize, TS)]
pub struct HubStatus {
    /// The Go crypto daemon process.
    pub crypto: Option<DaemonStatus>,
    /// The C++ HFT daemon process.
    pub hft: Option<DaemonStatus>,
    /// The loopback connection to the crypto daemon.
    pub loopback: Option<LinkStatus>,
    /// The shared-memory metrics segment of the HFT daemon.
    pub shm: Option<LinkStatus>,
}

/// What [`Hub::start`] should run. Every component is optional.
#[derive(Debug, Clone)]
pub struct HubConfig {
    /// Supervise the Go crypto daemon (normally [`DaemonSpec::crypto_daemon`],
    /// which passes a dynamic `--port=<n>`).
    pub crypto: Option<DaemonSpec>,
    /// Supervise the C++ HFT daemon (normally [`DaemonSpec::hft_daemon`]).
    pub hft: Option<DaemonSpec>,
    /// Read frames from the crypto daemon. The port comes from the crypto
    /// supervisor when [`crypto`](Self::crypto) is set, else from
    /// [`LoopbackConfig::port`].
    pub loopback: Option<LoopbackConfig>,
    /// Read the HFT metrics segment. Re-opened automatically when the HFT
    /// supervisor (if any) restarts the daemon.
    pub shm: Option<ShmConfig>,
    /// Capacity of the frame broadcast channel; slower subscribers lag.
    pub frame_buffer: usize,
}

impl Default for HubConfig {
    /// Nothing enabled.
    fn default() -> Self {
        Self {
            crypto: None,
            hft: None,
            loopback: None,
            shm: None,
            frame_buffer: DEFAULT_FRAME_BUFFER,
        }
    }
}

impl HubConfig {
    /// Everything enabled with the documented defaults.
    ///
    /// - crypto daemon: `$NGLAB_CRYPTO_DAEMON_BIN` or `target/go/crypto-daemon`,
    ///   with a dynamic `--port`;
    /// - HFT daemon: `$NGLAB_HFT_DAEMON_BIN` or `target/cpp/hft_daemon`, with
    ///   `--shm=<name> --spin`;
    /// - shm segment: `$NGLAB_HFT_SHM_NAME` or `/nglab_hft_metrics`;
    /// - loopback and shm readers with the ADR-0013 timings.
    pub fn from_env() -> Self {
        let shm_name = std::env::var(HFT_SHM_NAME_ENV)
            .ok()
            .filter(|name| !name.is_empty())
            .unwrap_or_else(|| shm::DEFAULT_SHM_NAME.to_owned());
        Self {
            crypto: Some(DaemonSpec::crypto_daemon()),
            hft: Some(DaemonSpec::hft_daemon(&shm_name)),
            loopback: Some(LoopbackConfig::default()),
            shm: Some(ShmConfig::new(shm_name)),
            frame_buffer: DEFAULT_FRAME_BUFFER,
        }
    }
}

/// Entry point of the hub; see [`Hub::start`].
#[derive(Debug, Clone, Copy)]
pub struct Hub;

impl Hub {
    /// Starts every component enabled in `config` and returns the handle.
    ///
    /// Must run inside a Tokio runtime (Tauri's async runtime is one); use
    /// [`Hub::start_on`] to pick a runtime explicitly.
    ///
    /// # Panics
    /// Panics if called outside a Tokio runtime context.
    #[must_use = "dropping the last HubHandle shuts the hub down"]
    pub fn start(config: HubConfig) -> HubHandle {
        let crypto = config.crypto.map(Supervisor::spawn);
        let hft = config.hft.map(Supervisor::spawn);

        let (frames, _) = broadcast::channel(config.frame_buffer.max(1));
        let loopback = config.loopback.map(|lb| {
            let port = match &crypto {
                Some(sup) => sup.subscribe_port(),
                // A fixed (or absent) port that never changes.
                None => watch::channel(lb.port).1,
            };
            LoopbackClient::spawn(lb, port, frames.clone())
        });

        let shm = config
            .shm
            .map(|cfg| ShmPoller::spawn(cfg, hft.as_ref().map(Supervisor::subscribe)));
        let telemetry = match &shm {
            Some(poller) => poller.subscribe(),
            None => watch::channel(None).1,
        };

        let initial = HubStatus {
            crypto: crypto.as_ref().map(Supervisor::status),
            hft: hft.as_ref().map(Supervisor::status),
            loopback: loopback.as_ref().map(LoopbackClient::status),
            shm: shm.as_ref().map(ShmPoller::status),
        };
        let (status_tx, status) = watch::channel(initial);
        let sources = StatusSources {
            crypto: crypto.as_ref().map(Supervisor::subscribe),
            hft: hft.as_ref().map(Supervisor::subscribe),
            loopback: loopback.as_ref().map(LoopbackClient::subscribe_status),
            shm: shm.as_ref().map(ShmPoller::subscribe_status),
        };
        let aggregator = tokio::spawn(aggregate(sources, status_tx));

        HubHandle {
            inner: Arc::new(HubInner {
                crypto,
                hft,
                loopback,
                shm,
                frames,
                telemetry,
                status,
                aggregator: Mutex::new(Some(aggregator)),
            }),
        }
    }

    /// Like [`Hub::start`], on the given runtime (usable from any thread).
    #[must_use = "dropping the last HubHandle shuts the hub down"]
    pub fn start_on(config: HubConfig, runtime: &tokio::runtime::Handle) -> HubHandle {
        let _guard = runtime.enter();
        Self::start(config)
    }
}

/// Cloneable facade over a running hub.
///
/// When the last clone is dropped without [`shutdown`](Self::shutdown), every
/// component is asked to stop in the background (children get `SIGTERM`); call
/// `shutdown` to wait for that to finish.
#[derive(Clone)]
pub struct HubHandle {
    inner: Arc<HubInner>,
}

struct HubInner {
    crypto: Option<Supervisor>,
    hft: Option<Supervisor>,
    loopback: Option<LoopbackClient>,
    shm: Option<ShmPoller>,
    frames: broadcast::Sender<Arc<Frame>>,
    telemetry: watch::Receiver<Option<HftTelemetry>>,
    status: watch::Receiver<HubStatus>,
    aggregator: Mutex<Option<JoinHandle<()>>>,
}

impl HubHandle {
    /// Current combined status.
    pub fn status(&self) -> HubStatus {
        self.inner.status.borrow().clone()
    }

    /// Latest-value combined status channel. It closes once every component
    /// has stopped, after delivering the final states.
    pub fn subscribe_status(&self) -> watch::Receiver<HubStatus> {
        self.inner.status.clone()
    }

    /// Frames decoded from the crypto daemon from now on (heartbeats
    /// included; frames without a payload are dropped). A receiver that falls
    /// more than [`HubConfig::frame_buffer`] frames behind gets
    /// `RecvError::Lagged`.
    pub fn subscribe_frames(&self) -> broadcast::Receiver<Arc<Frame>> {
        self.inner.frames.subscribe()
    }

    /// Latest HFT telemetry (`None` until the first snapshot). Updated only
    /// when the shared-memory block changed. Without an shm reader in the
    /// config the channel holds `None` and is already closed.
    pub fn subscribe_telemetry(&self) -> watch::Receiver<Option<HftTelemetry>> {
        self.inner.telemetry.clone()
    }

    /// The most recent HFT telemetry, if any.
    pub fn telemetry(&self) -> Option<HftTelemetry> {
        self.inner.telemetry.borrow().clone()
    }

    /// Port of the running crypto daemon, if the hub manages it and it is up.
    pub fn crypto_port(&self) -> Option<u16> {
        self.inner.crypto.as_ref().and_then(Supervisor::port)
    }

    /// Loopback counters, if the loopback reader is enabled.
    pub fn loopback_stats(&self) -> Option<LoopbackStats> {
        self.inner.loopback.as_ref().map(LoopbackClient::stats)
    }

    /// Stops everything and waits for it: `SIGTERM` (then `SIGKILL` after the
    /// spec's timeout) to both daemons, closes the loopback connection, and
    /// unmaps the shm segment. Idempotent, and safe to call from several
    /// clones at once.
    pub async fn shutdown(&self) {
        let inner = &self.inner;
        tokio::join!(
            async {
                if let Some(sup) = &inner.crypto {
                    sup.shutdown().await;
                }
            },
            async {
                if let Some(sup) = &inner.hft {
                    sup.shutdown().await;
                }
            },
            async {
                if let Some(client) = &inner.loopback {
                    client.shutdown().await;
                }
            },
            async {
                if let Some(poller) = &inner.shm {
                    poller.shutdown().await;
                }
            },
        );
        // Every source channel is closed now, so the aggregator publishes the
        // final states and exits.
        let mut aggregator = inner.aggregator.lock().await;
        if let Some(handle) = aggregator.take() {
            if let Err(err) = handle.await {
                if err.is_panic() {
                    tracing::error!("hub status aggregator panicked: {err}");
                }
            }
        }
    }
}

/// Per-component status channels merged into [`HubStatus`].
struct StatusSources {
    crypto: Option<watch::Receiver<DaemonStatus>>,
    hft: Option<watch::Receiver<DaemonStatus>>,
    loopback: Option<watch::Receiver<LinkStatus>>,
    shm: Option<watch::Receiver<LinkStatus>>,
}

/// Waits for a change on an optional channel. Returns `false` (and forgets the
/// channel) once it is closed; never resolves for `None`.
async fn changed<T>(rx: &mut Option<watch::Receiver<T>>) -> bool {
    let Some(inner) = rx.as_mut() else {
        return std::future::pending().await;
    };
    if inner.changed().await.is_ok() {
        return true;
    }
    *rx = None;
    false
}

/// Current value of an optional channel, marking it seen.
fn latest<T: Clone>(rx: &mut Option<watch::Receiver<T>>) -> Option<T> {
    rx.as_mut().map(|rx| rx.borrow_and_update().clone())
}

/// Republishes the combined status whenever a component changes, until every
/// component channel has closed (each closes when its task ends).
async fn aggregate(mut sources: StatusSources, tx: watch::Sender<HubStatus>) {
    let mut last = tx.borrow().clone();
    loop {
        let combined = HubStatus {
            crypto: latest(&mut sources.crypto).or(last.crypto.take()),
            hft: latest(&mut sources.hft).or(last.hft.take()),
            loopback: latest(&mut sources.loopback).or(last.loopback.take()),
            shm: latest(&mut sources.shm).or(last.shm.take()),
        };
        last = combined.clone();
        tx.send_if_modified(|current| {
            if *current == combined {
                false
            } else {
                *current = combined;
                true
            }
        });
        if sources.crypto.is_none()
            && sources.hft.is_none()
            && sources.loopback.is_none()
            && sources.shm.is_none()
        {
            break;
        }
        tokio::select! {
            _ = changed(&mut sources.crypto) => {}
            _ = changed(&mut sources.hft) => {}
            _ = changed(&mut sources.loopback) => {}
            _ = changed(&mut sources.shm) => {}
        }
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::shm::test_writer::{snapshot_for, unique_name, TestWriter};
    use super::*;
    use crate::pb::{encode_frame, frame::Payload, Heartbeat};
    use std::net::Ipv4Addr;
    use std::time::Duration;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;
    use tokio::time::timeout;

    const WAIT: Duration = Duration::from_secs(10);

    async fn wait_hub(hub: &HubHandle, mut pred: impl FnMut(&HubStatus) -> bool) -> HubStatus {
        let mut rx = hub.subscribe_status();
        let status = timeout(WAIT, rx.wait_for(|s| pred(s)))
            .await
            .expect("timed out waiting for hub status")
            .expect("hub status channel closed")
            .clone();
        status
    }

    #[test]
    fn status_serializes_for_the_ui() {
        let status = HubStatus {
            crypto: Some(DaemonStatus::Running { pid: 7, since: 1 }),
            hft: None,
            loopback: Some(LinkStatus::Error { reason: "x".into() }),
            shm: Some(LinkStatus::Stale),
        };
        assert_eq!(
            serde_json::to_value(&status).unwrap(),
            serde_json::json!({
                "crypto": {"state": "running", "pid": 7, "since": 1},
                "hft": null,
                "loopback": {"state": "error", "reason": "x"},
                "shm": {"state": "stale"},
            })
        );
    }

    #[test]
    fn typescript_declarations_match_the_json() {
        let cfg = ts_rs::Config::default();
        let daemon = DaemonStatus::decl(&cfg);
        println!("{daemon}");
        for needle in [
            r#""state": "stopped""#,
            r#""state": "running""#,
            "pid: number",
            "since: number",
            "retry_in_ms: number",
            "reason: string",
        ] {
            assert!(daemon.contains(needle), "{needle} missing from {daemon}");
        }
        assert!(!daemon.contains("bigint"), "{daemon}");
        let link = LinkStatus::decl(&cfg);
        println!("{link}");
        assert!(link.contains(r#""state": "stale""#), "{link}");
        let hub = HubStatus::decl(&cfg);
        println!("{hub}");
        assert!(hub.contains("crypto: DaemonStatus | null"), "{hub}");
        assert!(hub.contains("shm: LinkStatus | null"), "{hub}");
    }

    #[test]
    fn default_config_enables_nothing() {
        let config = HubConfig::default();
        assert!(config.crypto.is_none() && config.hft.is_none());
        assert!(config.loopback.is_none() && config.shm.is_none());
        assert_eq!(config.frame_buffer, DEFAULT_FRAME_BUFFER);
    }

    #[tokio::test]
    async fn empty_hub_starts_and_stops() {
        let hub = Hub::start(HubConfig::default());
        assert_eq!(hub.status(), HubStatus::default());
        assert_eq!(hub.telemetry(), None);
        assert_eq!(hub.crypto_port(), None);
        assert_eq!(hub.loopback_stats(), None);
        hub.shutdown().await;
        hub.shutdown().await;
    }

    #[tokio::test]
    async fn hub_supervises_reads_and_shuts_down() {
        // A stand-in crypto daemon that accepts `--port=<n>` and does nothing.
        let crypto = DaemonSpec::new("crypto-stub", "sh")
            .args(["-c", "exec sleep 30", "crypto-stub"])
            .with_dynamic_port();
        let shm_name = unique_name("hub");
        let writer = TestWriter::create(&shm_name);
        writer.publish(&snapshot_for(3));
        let mut shm = ShmConfig::new(shm_name.as_str());
        shm.poll_interval = Duration::from_millis(10);

        let hub = Hub::start(HubConfig {
            crypto: Some(crypto),
            loopback: Some(LoopbackConfig::default()),
            shm: Some(shm),
            ..HubConfig::default()
        });

        let status = wait_hub(&hub, |s| {
            matches!(s.crypto, Some(DaemonStatus::Running { .. }))
                && s.shm == Some(LinkStatus::Connected)
        })
        .await;
        assert_eq!(status.hft, None);
        // The stub never listens, so the loopback keeps trying.
        assert_eq!(status.loopback, Some(LinkStatus::Connecting));
        assert!(hub.crypto_port().is_some());

        let mut telemetry = hub.subscribe_telemetry();
        let t = timeout(WAIT, telemetry.wait_for(Option::is_some))
            .await
            .unwrap()
            .unwrap()
            .clone()
            .unwrap_or_default();
        assert_eq!(t.ticks_processed, 3);
        assert_eq!(hub.telemetry().map(|t| t.seq), Some(2));

        let mut final_status = hub.subscribe_status();
        hub.clone().shutdown().await;
        let done = hub.status();
        assert_eq!(done.crypto, Some(DaemonStatus::Stopped));
        assert_eq!(done.loopback, Some(LinkStatus::Closed));
        assert_eq!(done.shm, Some(LinkStatus::Closed));
        assert_eq!(hub.crypto_port(), None);
        // The combined channel closes after the final state.
        let _ = final_status.borrow_and_update();
        assert!(timeout(WAIT, final_status.changed())
            .await
            .unwrap()
            .is_err());
        drop(writer);
    }

    #[tokio::test]
    async fn hub_streams_frames_from_a_fixed_port() {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let hub = Hub::start(HubConfig {
            loopback: Some(LoopbackConfig {
                port: Some(port),
                ..LoopbackConfig::default()
            }),
            ..HubConfig::default()
        });
        let mut frames = hub.subscribe_frames();
        let (mut server, _) = timeout(WAIT, listener.accept()).await.unwrap().unwrap();
        let hb = Frame {
            payload: Some(Payload::Heartbeat(Heartbeat {
                daemon: "crypto-daemon".into(),
                version: "test".into(),
                seq: 1,
                ts_nanos: 0,
            })),
        };
        server.write_all(&encode_frame(&hb).unwrap()).await.unwrap();
        let got = timeout(WAIT, frames.recv()).await.unwrap().unwrap();
        assert_eq!(*got, hb);
        wait_hub(&hub, |s| s.loopback == Some(LinkStatus::Connected)).await;
        assert_eq!(hub.loopback_stats().map(|s| s.heartbeats), Some(1));
        hub.shutdown().await;
        assert_eq!(hub.status().loopback, Some(LinkStatus::Closed));
    }
}
