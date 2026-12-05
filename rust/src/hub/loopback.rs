//! Reader side of the Go -> Rust loopback bridge (ADR-0013 section 2).
//!
//! The crypto daemon is the TCP server and the only writer; the hub connects to
//! `127.0.0.1:<port>` and never sends a byte. Each frame is a 4-byte big-endian
//! length followed by a serialized [`pb::Frame`](crate::pb::Frame) of at most
//! [`MAX_FRAME_LEN`](crate::pb::MAX_FRAME_LEN) bytes.
//!
//! [`LoopbackClient`] keeps one connection alive:
//!
//! - it connects with a backoff that starts at
//!   [`LoopbackConfig::reconnect_initial`] (100 ms) and doubles up to
//!   [`LoopbackConfig::reconnect_max`] (2 s), so it simply retries until the
//!   daemon is listening;
//! - the first frame of every connection must be a `Heartbeat`, otherwise the
//!   connection is a protocol error;
//! - an oversized length prefix is rejected before the body is allocated or
//!   read, and a body that fails to decode ends the connection (the stream
//!   cannot be re-synchronized);
//! - a frame without a payload (empty, or a payload kind from a newer producer)
//!   is dropped and counted;
//! - [`LoopbackConfig::idle_timeout`] (5 s) without a complete frame means the
//!   connection is dead: it is closed and re-established;
//! - when the port changes (the supervisor restarted the daemon on a new port),
//!   it reconnects to the new port right away.
//!
//! Decoded frames (heartbeats included) are published on a `broadcast` channel.

use std::net::Ipv4Addr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use prost::Message;
use tokio::io::{AsyncRead, AsyncReadExt, BufReader};
use tokio::net::TcpStream;
use tokio::sync::{broadcast, watch};

use super::task::{StopSignal, TaskHandle};
use super::LinkStatus;
use crate::pb::{self, frame::Payload, Frame, FrameError, FRAME_LEN_PREFIX};

/// Read buffer per connection; large enough for a burst of small frames.
const READ_BUFFER: usize = 64 * 1024;

/// Timing knobs of the loopback client. The defaults are the ADR-0013 values.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoopbackConfig {
    /// Fixed daemon port to use when the hub does not manage the crypto daemon
    /// itself (ignored when it does: the supervisor's port is used then).
    pub port: Option<u16>,
    /// A connection with no complete frame for this long is dead (ADR: 5 s).
    pub idle_timeout: Duration,
    /// Bound on a single TCP connect attempt.
    pub connect_timeout: Duration,
    /// First reconnect delay (ADR: about 100 ms).
    pub reconnect_initial: Duration,
    /// Reconnect delay cap (ADR: about 2 s).
    pub reconnect_max: Duration,
}

impl Default for LoopbackConfig {
    fn default() -> Self {
        Self {
            port: None,
            idle_timeout: Duration::from_secs(5),
            connect_timeout: Duration::from_secs(1),
            reconnect_initial: Duration::from_millis(100),
            reconnect_max: Duration::from_secs(2),
        }
    }
}

/// Why a loopback connection ended.
#[derive(Debug, thiserror::Error)]
pub enum LoopbackError {
    /// The daemon closed the connection at a frame boundary.
    #[error("connection closed by the daemon")]
    Closed,
    /// A socket error, including EOF in the middle of a frame.
    #[error("loopback I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Oversized length prefix or undecodable body (protocol error).
    #[error(transparent)]
    Frame(#[from] FrameError),
    /// The first frame of the connection was not a `Heartbeat` (protocol error).
    #[error("first frame on a connection must be a Heartbeat")]
    MissingHeartbeat,
    /// No complete frame arrived within the idle timeout.
    #[error("no complete frame within {0:?}")]
    IdleTimeout(Duration),
}

impl LoopbackError {
    /// `true` for violations of the wire protocol (as opposed to I/O, EOF, or timeouts).
    pub fn is_protocol_error(&self) -> bool {
        matches!(self, Self::Frame(_) | Self::MissingHeartbeat)
    }
}

/// Reads one length-prefixed frame.
///
/// The length prefix is checked against [`MAX_FRAME_LEN`](crate::pb::MAX_FRAME_LEN)
/// before any body byte is read or allocated.
///
/// # Errors
/// [`LoopbackError::Closed`] on EOF before the first prefix byte,
/// [`LoopbackError::Io`] on other I/O errors (including EOF inside a frame),
/// and [`LoopbackError::Frame`] for an oversized prefix or an invalid body.
pub async fn read_frame<R: AsyncRead + Unpin>(reader: &mut R) -> Result<Frame, LoopbackError> {
    let mut prefix = [0u8; FRAME_LEN_PREFIX];
    let first = reader.read(&mut prefix).await?;
    if first == 0 {
        return Err(LoopbackError::Closed);
    }
    if first < FRAME_LEN_PREFIX {
        reader.read_exact(&mut prefix[first..]).await?;
    }
    let len = pb::frame_body_len(prefix)?;
    let mut body = vec![0u8; len];
    reader.read_exact(&mut body).await?;
    Frame::decode(body.as_slice()).map_err(|err| LoopbackError::Frame(err.into()))
}

/// Counters of a [`LoopbackClient`], cumulative since it started.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LoopbackStats {
    /// TCP connections established.
    pub connections: u64,
    /// Frames with a payload that were published (heartbeats included).
    pub frames: u64,
    /// Heartbeat frames among [`frames`](Self::frames).
    pub heartbeats: u64,
    /// Frames dropped because no payload was set.
    pub empty_frames: u64,
    /// Connections closed for a protocol error.
    pub protocol_errors: u64,
    /// Connections closed by the idle (heartbeat) timeout.
    pub idle_timeouts: u64,
}

#[derive(Debug, Default)]
struct Counters {
    connections: AtomicU64,
    frames: AtomicU64,
    heartbeats: AtomicU64,
    empty_frames: AtomicU64,
    protocol_errors: AtomicU64,
    idle_timeouts: AtomicU64,
}

impl Counters {
    fn bump(counter: &AtomicU64) {
        counter.fetch_add(1, Ordering::Relaxed);
    }

    fn snapshot(&self) -> LoopbackStats {
        LoopbackStats {
            connections: self.connections.load(Ordering::Relaxed),
            frames: self.frames.load(Ordering::Relaxed),
            heartbeats: self.heartbeats.load(Ordering::Relaxed),
            empty_frames: self.empty_frames.load(Ordering::Relaxed),
            protocol_errors: self.protocol_errors.load(Ordering::Relaxed),
            idle_timeouts: self.idle_timeouts.load(Ordering::Relaxed),
        }
    }
}

/// Handle to the background loopback reader.
///
/// Dropping the handle stops the reader in the background; call
/// [`shutdown`](Self::shutdown) to wait for the connection to close.
pub struct LoopbackClient {
    status: watch::Receiver<LinkStatus>,
    counters: Arc<Counters>,
    task: TaskHandle,
}

impl LoopbackClient {
    /// Starts the reader on the current Tokio runtime.
    ///
    /// `port` supplies the daemon port (`None` while the daemon is down); the
    /// client follows its changes. Decoded frames are sent on `frames`.
    ///
    /// # Panics
    /// Panics if called outside a Tokio runtime context.
    #[must_use = "dropping the client closes the connection"]
    pub fn spawn(
        config: LoopbackConfig,
        port: watch::Receiver<Option<u16>>,
        frames: broadcast::Sender<Arc<Frame>>,
    ) -> Self {
        let (status_tx, status) = watch::channel(LinkStatus::Connecting);
        let counters = Arc::new(Counters::default());
        let task_counters = Arc::clone(&counters);
        let task = TaskHandle::spawn(move |stop| {
            run(config, port, frames, status_tx, task_counters, stop)
        });
        Self {
            status,
            counters,
            task,
        }
    }

    /// Current connection state.
    pub fn status(&self) -> LinkStatus {
        self.status.borrow().clone()
    }

    /// Latest-value connection state channel (closes after shutdown).
    pub fn subscribe_status(&self) -> watch::Receiver<LinkStatus> {
        self.status.clone()
    }

    /// Counters since the client started.
    pub fn stats(&self) -> LoopbackStats {
        self.counters.snapshot()
    }

    /// Closes the connection and waits for the reader task to finish. Idempotent.
    pub async fn shutdown(&self) {
        self.task.stop().await;
    }
}

/// Waits until `rx` holds a port. Returns `None` if the port source is gone
/// for good (closed while empty).
async fn wait_for_port(rx: &mut watch::Receiver<Option<u16>>) -> Option<u16> {
    loop {
        if let Some(port) = *rx.borrow_and_update() {
            return Some(port);
        }
        if rx.changed().await.is_err() {
            return *rx.borrow();
        }
    }
}

/// Resolves once `rx` holds something other than `Some(current)`. Never
/// resolves after the port source closed (the last port stays valid).
async fn port_changed(rx: &mut watch::Receiver<Option<u16>>, current: u16) {
    loop {
        if rx.changed().await.is_err() {
            std::future::pending::<()>().await;
        }
        if *rx.borrow_and_update() != Some(current) {
            return;
        }
    }
}

/// How a wait between attempts ended.
enum Wake {
    Elapsed,
    PortChanged,
    Stop,
}

async fn pause(
    delay: Duration,
    stop: &mut StopSignal,
    port_rx: &mut watch::Receiver<Option<u16>>,
    port: u16,
) -> Wake {
    tokio::select! {
        () = tokio::time::sleep(delay) => Wake::Elapsed,
        () = port_changed(port_rx, port) => Wake::PortChanged,
        () = stop.wait() => Wake::Stop,
    }
}

async fn run(
    config: LoopbackConfig,
    mut port_rx: watch::Receiver<Option<u16>>,
    frames: broadcast::Sender<Arc<Frame>>,
    status: watch::Sender<LinkStatus>,
    counters: Arc<Counters>,
    mut stop: StopSignal,
) {
    let mut backoff = config.reconnect_initial;
    'outer: loop {
        let port = tokio::select! {
            () = stop.wait() => break,
            port = wait_for_port(&mut port_rx) => port,
        };
        let Some(port) = port else {
            status.send_replace(LinkStatus::Error {
                reason:
                    "no loopback port: the crypto daemon is not running and no fixed port is set"
                        .into(),
            });
            stop.wait().await;
            break;
        };
        status.send_replace(LinkStatus::Connecting);

        let connect = tokio::time::timeout(
            config.connect_timeout,
            TcpStream::connect((Ipv4Addr::LOCALHOST, port)),
        );
        let stream = tokio::select! {
            () = stop.wait() => break,
            () = port_changed(&mut port_rx, port) => {
                backoff = config.reconnect_initial;
                continue;
            }
            result = connect => result,
        };
        let stream = match stream {
            Ok(Ok(stream)) => stream,
            Ok(Err(err)) => {
                tracing::debug!(port, "loopback connect failed: {err}");
                match pause(backoff, &mut stop, &mut port_rx, port).await {
                    Wake::Stop => break,
                    Wake::PortChanged => backoff = config.reconnect_initial,
                    Wake::Elapsed => backoff = (backoff * 2).min(config.reconnect_max),
                }
                continue;
            }
            Err(_) => {
                tracing::debug!(port, "loopback connect timed out");
                match pause(backoff, &mut stop, &mut port_rx, port).await {
                    Wake::Stop => break,
                    Wake::PortChanged => backoff = config.reconnect_initial,
                    Wake::Elapsed => backoff = (backoff * 2).min(config.reconnect_max),
                }
                continue;
            }
        };
        Counters::bump(&counters.connections);
        tracing::info!(port, "loopback connected");

        let mut delivered = false;
        let ended = tokio::select! {
            () = stop.wait() => break 'outer,
            () = port_changed(&mut port_rx, port) => None,
            err = session(stream, &config, &frames, &status, &counters, &mut delivered) => Some(err),
        };
        let Some(err) = ended else {
            tracing::info!(port, "daemon port changed; reconnecting");
            backoff = config.reconnect_initial;
            continue;
        };

        if err.is_protocol_error() {
            Counters::bump(&counters.protocol_errors);
            tracing::warn!(port, "loopback protocol error: {err}");
        } else {
            if matches!(err, LoopbackError::IdleTimeout(_)) {
                Counters::bump(&counters.idle_timeouts);
            }
            tracing::info!(port, "loopback connection lost: {err}");
        }
        status.send_replace(LinkStatus::Error {
            reason: err.to_string(),
        });
        if delivered {
            backoff = config.reconnect_initial;
        }
        match pause(backoff, &mut stop, &mut port_rx, port).await {
            Wake::Stop => break,
            Wake::PortChanged => backoff = config.reconnect_initial,
            Wake::Elapsed => backoff = (backoff * 2).min(config.reconnect_max),
        }
    }
    status.send_replace(LinkStatus::Closed);
}

/// Reads frames until the connection fails; returns why it ended.
async fn session(
    stream: TcpStream,
    config: &LoopbackConfig,
    frames: &broadcast::Sender<Arc<Frame>>,
    status: &watch::Sender<LinkStatus>,
    counters: &Counters,
    delivered: &mut bool,
) -> LoopbackError {
    let mut reader = BufReader::with_capacity(READ_BUFFER, stream);
    let mut first = true;
    loop {
        let frame = match tokio::time::timeout(config.idle_timeout, read_frame(&mut reader)).await {
            Err(_) => return LoopbackError::IdleTimeout(config.idle_timeout),
            Ok(Err(err)) => return err,
            Ok(Ok(frame)) => frame,
        };
        if first {
            if !matches!(frame.payload, Some(Payload::Heartbeat(_))) {
                return LoopbackError::MissingHeartbeat;
            }
            first = false;
            status.send_replace(LinkStatus::Connected);
        }
        match frame.payload {
            None => Counters::bump(&counters.empty_frames),
            Some(ref payload) => {
                if matches!(payload, Payload::Heartbeat(_)) {
                    Counters::bump(&counters.heartbeats);
                }
                Counters::bump(&counters.frames);
                *delivered = true;
                // No subscribers is fine: frames are not buffered for latecomers.
                let _ = frames.send(Arc::new(frame));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pb::{encode_frame, Heartbeat, Order, Side, Tick};
    use std::time::Instant;
    use tokio::io::AsyncWriteExt;
    use tokio::net::TcpListener;
    use tokio::time::timeout;

    const WAIT: Duration = Duration::from_secs(10);

    fn heartbeat(seq: u64) -> Frame {
        Frame {
            payload: Some(Payload::Heartbeat(Heartbeat {
                daemon: "test-daemon".into(),
                version: "0.0.0".into(),
                seq,
                ts_nanos: 1,
            })),
        }
    }

    fn tick(seq: u64) -> Frame {
        Frame {
            payload: Some(Payload::Tick(Tick {
                symbol: "BTC-USDT".into(),
                venue: "binance".into(),
                bid: 100.0,
                ask: 100.5,
                seq,
                ..Default::default()
            })),
        }
    }

    fn fast_config() -> LoopbackConfig {
        LoopbackConfig {
            port: None,
            idle_timeout: Duration::from_millis(300),
            connect_timeout: Duration::from_secs(1),
            reconnect_initial: Duration::from_millis(10),
            reconnect_max: Duration::from_millis(50),
        }
    }

    struct Fixture {
        listener: TcpListener,
        client: LoopbackClient,
        frames: broadcast::Receiver<Arc<Frame>>,
        _port_tx: watch::Sender<Option<u16>>,
    }

    async fn fixture(config: LoopbackConfig) -> Fixture {
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let (port_tx, port_rx) = watch::channel(Some(port));
        let (frames_tx, frames) = broadcast::channel(64);
        let client = LoopbackClient::spawn(config, port_rx, frames_tx);
        Fixture {
            listener,
            client,
            frames,
            _port_tx: port_tx,
        }
    }

    async fn accept(listener: &TcpListener) -> TcpStream {
        timeout(WAIT, listener.accept())
            .await
            .expect("client never connected")
            .unwrap()
            .0
    }

    async fn send(stream: &mut TcpStream, frame: &Frame) {
        stream
            .write_all(&encode_frame(frame).unwrap())
            .await
            .unwrap();
    }

    async fn recv(frames: &mut broadcast::Receiver<Arc<Frame>>) -> Arc<Frame> {
        timeout(WAIT, frames.recv())
            .await
            .expect("no frame")
            .unwrap()
    }

    #[tokio::test]
    async fn read_frame_decodes_and_rejects() {
        let mut wire = encode_frame(&heartbeat(1)).unwrap();
        wire.extend(encode_frame(&tick(7)).unwrap());
        let mut cursor = wire.as_slice();
        assert_eq!(read_frame(&mut cursor).await.unwrap(), heartbeat(1));
        assert_eq!(read_frame(&mut cursor).await.unwrap(), tick(7));
        assert!(matches!(
            read_frame(&mut cursor).await,
            Err(LoopbackError::Closed)
        ));

        // EOF inside a frame is an I/O error, not a clean close.
        let truncated = &encode_frame(&tick(7)).unwrap()[..6];
        let mut cursor = truncated;
        assert!(matches!(
            read_frame(&mut cursor).await,
            Err(LoopbackError::Io(_))
        ));

        // Oversized prefix: rejected even though no body follows.
        let prefix = ((pb::MAX_FRAME_LEN + 1) as u32).to_be_bytes();
        let mut cursor = &prefix[..];
        assert!(matches!(
            read_frame(&mut cursor).await,
            Err(LoopbackError::Frame(FrameError::TooLarge(_)))
        ));
    }

    #[tokio::test]
    async fn valid_frames_are_broadcast_in_order() {
        let mut fx = fixture(LoopbackConfig::default()).await;
        let mut server = accept(&fx.listener).await;
        let order = Frame {
            payload: Some(Payload::Order(Order {
                id: 9,
                symbol: "ETH-USDT".into(),
                side: Side::Buy as i32,
                ..Default::default()
            })),
        };
        send(&mut server, &heartbeat(1)).await;
        send(&mut server, &tick(1)).await;
        send(&mut server, &Frame { payload: None }).await;
        send(&mut server, &order).await;
        send(&mut server, &heartbeat(2)).await;

        assert_eq!(*recv(&mut fx.frames).await, heartbeat(1));
        assert_eq!(*recv(&mut fx.frames).await, tick(1));
        assert_eq!(*recv(&mut fx.frames).await, order);
        assert_eq!(*recv(&mut fx.frames).await, heartbeat(2));
        assert_eq!(fx.client.status(), LinkStatus::Connected);
        let stats = fx.client.stats();
        assert_eq!(stats.connections, 1);
        assert_eq!(stats.frames, 4);
        assert_eq!(stats.heartbeats, 2);
        assert_eq!(stats.empty_frames, 1);
        assert_eq!(stats.protocol_errors, 0);

        // The reader never writes to the socket.
        let mut probe = [0u8; 1];
        assert!(timeout(Duration::from_millis(50), server.read(&mut probe))
            .await
            .is_err());

        fx.client.shutdown().await;
        assert_eq!(fx.client.status(), LinkStatus::Closed);
        // The connection is closed on shutdown.
        let n = timeout(WAIT, server.read(&mut probe))
            .await
            .unwrap()
            .unwrap_or(0);
        assert_eq!(n, 0);
    }

    #[tokio::test]
    async fn retries_until_the_daemon_listens() {
        // Reserve a port, then release it so connects are refused at first.
        let probe = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let port = probe.local_addr().unwrap().port();
        drop(probe);
        let (_port_tx, port_rx) = watch::channel(Some(port));
        let (frames_tx, mut frames) = broadcast::channel(8);
        let client = LoopbackClient::spawn(fast_config(), port_rx, frames_tx);
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(client.stats().connections, 0);

        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port))
            .await
            .unwrap();
        let mut server = accept(&listener).await;
        send(&mut server, &heartbeat(1)).await;
        assert_eq!(*recv(&mut frames).await, heartbeat(1));
        assert_eq!(client.stats().connections, 1);
        client.shutdown().await;
    }

    #[tokio::test]
    async fn oversized_frame_is_rejected_and_reconnects() {
        // With a 30 s idle timeout, a reconnect within WAIT (10 s) can only
        // come from rejecting the prefix, not from waiting for the body.
        let mut fx = fixture(LoopbackConfig {
            idle_timeout: Duration::from_secs(30),
            ..fast_config()
        })
        .await;
        let mut server = accept(&fx.listener).await;
        send(&mut server, &heartbeat(1)).await;
        assert_eq!(*recv(&mut fx.frames).await, heartbeat(1));

        // Announce 4 MiB + 1 and send no body: the reader must not wait for it.
        server
            .write_all(&((pb::MAX_FRAME_LEN + 1) as u32).to_be_bytes())
            .await
            .unwrap();
        let mut second = accept(&fx.listener).await;
        let mut probe = [0u8; 1];
        let n = timeout(WAIT, server.read(&mut probe))
            .await
            .unwrap()
            .unwrap_or(0);
        assert_eq!(n, 0, "the offending connection must be closed");

        send(&mut second, &heartbeat(1)).await;
        send(&mut second, &tick(2)).await;
        assert_eq!(*recv(&mut fx.frames).await, heartbeat(1));
        assert_eq!(*recv(&mut fx.frames).await, tick(2));
        let stats = fx.client.stats();
        assert_eq!(stats.protocol_errors, 1);
        assert_eq!(stats.idle_timeouts, 0);
        assert_eq!(stats.connections, 2);
        fx.client.shutdown().await;
    }

    #[tokio::test]
    async fn malformed_body_and_missing_heartbeat_are_protocol_errors() {
        let mut fx = fixture(fast_config()).await;

        // A connection that starts with a Tick instead of a Heartbeat.
        let mut first = accept(&fx.listener).await;
        send(&mut first, &tick(1)).await;

        // A connection with an undecodable body after the heartbeat.
        let mut second = accept(&fx.listener).await;
        send(&mut second, &heartbeat(1)).await;
        assert_eq!(*recv(&mut fx.frames).await, heartbeat(1));
        second.write_all(&[0, 0, 0, 2, 0x0a, 0x09]).await.unwrap();

        let mut third = accept(&fx.listener).await;
        send(&mut third, &heartbeat(1)).await;
        assert_eq!(*recv(&mut fx.frames).await, heartbeat(1));

        let stats = fx.client.stats();
        assert_eq!(stats.protocol_errors, 2);
        assert_eq!(stats.connections, 3);
        // The Tick that broke the first connection was never published.
        assert_eq!(stats.frames, 2);
        fx.client.shutdown().await;
    }

    #[tokio::test]
    async fn silent_connection_times_out_and_reconnects() {
        let mut fx = fixture(fast_config()).await;
        let mut first = accept(&fx.listener).await;
        send(&mut first, &heartbeat(1)).await;
        assert_eq!(*recv(&mut fx.frames).await, heartbeat(1));

        // Stay silent: after the 300 ms idle timeout the client reconnects.
        let started = Instant::now();
        let mut second = accept(&fx.listener).await;
        let waited = started.elapsed();
        assert!(
            waited >= Duration::from_millis(250),
            "reconnected too early: {waited:?}"
        );
        assert!(waited < WAIT, "{waited:?}");
        let stats = fx.client.stats();
        assert_eq!(stats.idle_timeouts, 1);
        assert_eq!(stats.protocol_errors, 0);
        assert!(matches!(
            fx.client.status(),
            LinkStatus::Error { .. } | LinkStatus::Connecting
        ));

        send(&mut second, &heartbeat(1)).await;
        assert_eq!(*recv(&mut fx.frames).await, heartbeat(1));
        assert_eq!(fx.client.status(), LinkStatus::Connected);
        fx.client.shutdown().await;
    }

    #[tokio::test]
    async fn steady_heartbeats_keep_the_connection() {
        let mut fx = fixture(fast_config()).await;
        let mut server = accept(&fx.listener).await;
        for seq in 1..=8 {
            send(&mut server, &heartbeat(seq)).await;
            assert_eq!(*recv(&mut fx.frames).await, heartbeat(seq));
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        // 800 ms in total, well past the 300 ms idle timeout, on one connection.
        let stats = fx.client.stats();
        assert_eq!(stats.connections, 1);
        assert_eq!(stats.idle_timeouts, 0);
        fx.client.shutdown().await;
    }

    #[tokio::test]
    async fn follows_port_changes() {
        let old = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let new = TcpListener::bind((Ipv4Addr::LOCALHOST, 0)).await.unwrap();
        let (port_tx, port_rx) = watch::channel(None);
        let (frames_tx, mut frames) = broadcast::channel(8);
        let client = LoopbackClient::spawn(LoopbackConfig::default(), port_rx, frames_tx);
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(client.stats().connections, 0, "no port yet");

        port_tx.send_replace(Some(old.local_addr().unwrap().port()));
        let mut a = accept(&old).await;
        send(&mut a, &heartbeat(1)).await;
        assert_eq!(*recv(&mut frames).await, heartbeat(1));

        // The daemon restarted on another port: reconnect there without waiting
        // for the idle timeout.
        port_tx.send_replace(Some(new.local_addr().unwrap().port()));
        let mut b = accept(&new).await;
        send(&mut b, &heartbeat(1)).await;
        assert_eq!(*recv(&mut frames).await, heartbeat(1));
        assert_eq!(client.stats().connections, 2);

        // The port source going away with no port leaves the client idle.
        port_tx.send_replace(None);
        drop(port_tx);
        let mut status = client.subscribe_status();
        timeout(
            WAIT,
            status.wait_for(|s| matches!(s, LinkStatus::Error { .. })),
        )
        .await
        .unwrap()
        .unwrap();
        client.shutdown().await;
        assert_eq!(client.status(), LinkStatus::Closed);
    }
}
