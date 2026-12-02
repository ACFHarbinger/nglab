//! Daemon lifecycle manager: spawn, monitor, restart with backoff, shut down.
//!
//! A [`Supervisor`] owns one child process described by a [`DaemonSpec`]. It
//! runs as a background Tokio task that:
//!
//! 1. picks a free loopback port (for daemons that take `--port=<n>`, see
//!    [`DaemonSpec::with_dynamic_port`]) and spawns the binary with
//!    `kill_on_drop`, so the child can never outlive the supervisor task;
//! 2. waits for the child to exit and, according to the [`RestartPolicy`],
//!    restarts it after an exponential, jittered backoff. More than
//!    [`RestartPolicy::max_restarts`] restarts inside [`RestartPolicy::window`]
//!    (or an exit code listed in [`RestartPolicy::fatal_exit_codes`], or a
//!    binary that cannot be executed) turns the daemon [`DaemonStatus::Failed`];
//! 3. on [`Supervisor::shutdown`], sends `SIGTERM`, waits up to
//!    [`DaemonSpec::shutdown_timeout`], then escalates to `SIGKILL`.
//!
//! Every state change is published on a `watch` channel (latest value, see
//! [`Supervisor::subscribe`]) and a `broadcast` channel (every transition, see
//! [`Supervisor::events`]). A fresh port is chosen for every spawn, because the
//! ADR-0013 recovery for a daemon that exits with status 1 after `EADDRINUSE` is
//! to retry on another port; the active port is published on
//! [`Supervisor::subscribe_port`] for the loopback client.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io;
use std::net::{Ipv4Addr, TcpListener};
use std::path::PathBuf;
use std::process::{ExitStatus, Stdio};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use rand::Rng;
use serde::{Deserialize, Serialize};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{broadcast, watch};
use ts_rs::TS;

use super::task::{StopSignal, TaskHandle};

/// Environment variable that overrides the crypto daemon binary path.
pub const CRYPTO_DAEMON_BIN_ENV: &str = "NGLAB_CRYPTO_DAEMON_BIN";

/// Environment variable that overrides the HFT daemon binary path.
pub const HFT_DAEMON_BIN_ENV: &str = "NGLAB_HFT_DAEMON_BIN";

/// Default crypto daemon binary, relative to the working directory (the
/// repository root during development). Override with [`CRYPTO_DAEMON_BIN_ENV`].
pub const DEFAULT_CRYPTO_DAEMON_BIN: &str = "target/go/crypto-daemon";

/// Default HFT daemon binary, relative to the working directory (the
/// repository root during development). Override with [`HFT_DAEMON_BIN_ENV`].
pub const DEFAULT_HFT_DAEMON_BIN: &str = "target/cpp/hft_daemon";

/// Default grace period between `SIGTERM` and `SIGKILL`. ADR-0013 asks the
/// daemons to exit within 2 s of `SIGTERM`; this leaves a margin on top.
pub const DEFAULT_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(3);

/// Capacity of the per-supervisor transition broadcast ([`Supervisor::events`]).
const EVENT_CAPACITY: usize = 64;

/// Lifecycle state of a supervised daemon, as shown to the UI.
///
/// Serialized internally tagged, e.g. `{"state":"running","pid":4242,"since":1764000000000}`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, TS)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum DaemonStatus {
    /// Not running: shut down on request, or exited cleanly under a policy
    /// that does not restart clean exits.
    Stopped,
    /// A free port is being picked and the process is being spawned.
    Starting,
    /// The process is alive.
    Running {
        /// OS process id of the daemon.
        pid: u32,
        /// When the process was spawned, in milliseconds since the Unix epoch.
        #[ts(type = "number")]
        since: u64,
    },
    /// The process exited and will be restarted after a delay.
    Backoff {
        /// Restart number within the current restart window (1-based).
        attempt: u32,
        /// Delay before the restart, in milliseconds.
        #[ts(type = "number")]
        retry_in_ms: u64,
    },
    /// The supervisor gave up; the daemon stays down until a new supervisor is started.
    Failed {
        /// Human-readable cause (last exit status, spawn error, or restart budget).
        reason: String,
    },
}

impl DaemonStatus {
    /// Returns `true` for the terminal states [`Stopped`](Self::Stopped) and
    /// [`Failed`](Self::Failed) once the supervisor task has finished.
    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Stopped | Self::Failed { .. })
    }
}

/// Which exits trigger a restart.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RestartMode {
    /// Restart after every exit, including status 0. Right for daemons that are
    /// meant to run until the hub stops them.
    Always,
    /// Restart only after a non-zero exit status or a death by signal.
    OnFailure,
    /// Never restart: a clean exit ends in `Stopped`, any other in `Failed`.
    Never,
}

/// Restart behaviour of a supervised daemon.
///
/// The delay before restart `n` (1-based, counted within [`window`](Self::window))
/// is `initial_backoff * multiplier^(n-1)`, capped at `max_backoff`, then scaled
/// by a uniform random factor in `[1 - jitter, 1 + jitter]` and capped again.
/// Once the window is quiet the count starts over, so a daemon that crashes
/// rarely is always restarted quickly.
#[derive(Debug, Clone, PartialEq)]
pub struct RestartPolicy {
    /// Which exits trigger a restart.
    pub mode: RestartMode,
    /// Delay before the first restart in a window.
    pub initial_backoff: Duration,
    /// Upper bound for any restart delay.
    pub max_backoff: Duration,
    /// Growth factor between consecutive delays (values below 1 are treated as 1).
    pub multiplier: f64,
    /// Relative jitter in `[0, 1]`: `0.2` spreads delays by +/-20 %.
    pub jitter: f64,
    /// Restarts allowed inside [`window`](Self::window); the next exit after the
    /// budget is spent makes the daemon `Failed`.
    pub max_restarts: u32,
    /// Sliding window over which restarts are counted.
    pub window: Duration,
    /// Exit codes that mean "restarting cannot help" (ADR-0013 uses 2 for usage
    /// errors such as a bad `--port`); they make the daemon `Failed` at once.
    pub fatal_exit_codes: Vec<i32>,
}

impl Default for RestartPolicy {
    fn default() -> Self {
        Self {
            mode: RestartMode::Always,
            initial_backoff: Duration::from_millis(500),
            max_backoff: Duration::from_secs(30),
            multiplier: 2.0,
            jitter: 0.2,
            max_restarts: 5,
            window: Duration::from_secs(60),
            fatal_exit_codes: vec![2],
        }
    }
}

impl RestartPolicy {
    /// Delay before restart number `attempt` (1-based) for a given jitter sample.
    ///
    /// `jitter_sample` is clamped to `[-1, 1]`; `-1` gives the shortest and `1`
    /// the longest delay allowed by [`jitter`](Self::jitter). The supervisor
    /// draws the sample uniformly at random.
    pub fn backoff_delay(&self, attempt: u32, jitter_sample: f64) -> Duration {
        let max = self.max_backoff.as_secs_f64();
        let exponent = attempt.saturating_sub(1).min(i32::MAX as u32) as i32;
        let base =
            (self.initial_backoff.as_secs_f64() * self.multiplier.max(1.0).powi(exponent)).min(max);
        let jitter = self.jitter.clamp(0.0, 1.0) * jitter_sample.clamp(-1.0, 1.0);
        let secs = (base * (1.0 + jitter)).clamp(0.0, max);
        // `secs` is finite and in [0, max], so this cannot panic.
        Duration::try_from_secs_f64(secs).unwrap_or(self.max_backoff)
    }

    fn jittered_delay(&self, attempt: u32) -> Duration {
        let sample = if self.jitter > 0.0 {
            rand::rng().random_range(-1.0..=1.0)
        } else {
            0.0
        };
        self.backoff_delay(attempt, sample)
    }
}

/// Sliding-window restart budget.
#[derive(Debug)]
struct RestartTracker {
    window: Duration,
    max_restarts: u32,
    history: VecDeque<Instant>,
}

impl RestartTracker {
    fn new(policy: &RestartPolicy) -> Self {
        Self {
            window: policy.window,
            max_restarts: policy.max_restarts,
            history: VecDeque::new(),
        }
    }

    /// Records a restart at `now` and returns its 1-based number within the
    /// window, or `None` if the budget is already spent.
    fn record(&mut self, now: Instant) -> Option<u32> {
        while let Some(&oldest) = self.history.front() {
            if now.saturating_duration_since(oldest) >= self.window {
                self.history.pop_front();
            } else {
                break;
            }
        }
        if self.history.len() >= self.max_restarts as usize {
            return None;
        }
        self.history.push_back(now);
        u32::try_from(self.history.len()).ok()
    }
}

/// Everything the supervisor needs to run one daemon.
#[derive(Debug, Clone)]
pub struct DaemonSpec {
    /// Short name used in logs and status reasons, e.g. `crypto-daemon`.
    pub name: String,
    /// Path to the executable (looked up on `PATH` when it has no separator).
    pub program: PathBuf,
    /// Fixed arguments, passed before the generated `--port=<n>`.
    pub args: Vec<OsString>,
    /// When `true`, a free loopback port is picked before every spawn and
    /// passed as a trailing `--port=<n>` argument.
    pub dynamic_port: bool,
    /// Restart behaviour after the process exits.
    pub restart: RestartPolicy,
    /// Grace period between `SIGTERM` and `SIGKILL` during shutdown.
    pub shutdown_timeout: Duration,
}

impl DaemonSpec {
    /// A spec for `program` with no arguments, no port, the default
    /// [`RestartPolicy`], and [`DEFAULT_SHUTDOWN_TIMEOUT`].
    pub fn new(name: impl Into<String>, program: impl Into<PathBuf>) -> Self {
        Self {
            name: name.into(),
            program: program.into(),
            args: Vec::new(),
            dynamic_port: false,
            restart: RestartPolicy::default(),
            shutdown_timeout: DEFAULT_SHUTDOWN_TIMEOUT,
        }
    }

    /// The Go crypto daemon (`crypto-daemon --port=<n>`), from
    /// [`CRYPTO_DAEMON_BIN_ENV`] or [`DEFAULT_CRYPTO_DAEMON_BIN`].
    pub fn crypto_daemon() -> Self {
        Self::new("crypto-daemon", Self::crypto_daemon_bin()).with_dynamic_port()
    }

    /// The C++ HFT daemon writing the metrics segment `shm_name`
    /// (`hft_daemon --shm=<name> --spin`), from [`HFT_DAEMON_BIN_ENV`] or
    /// [`DEFAULT_HFT_DAEMON_BIN`]. `--spin` keeps it running until `SIGTERM`.
    pub fn hft_daemon(shm_name: &str) -> Self {
        Self::new("hft_daemon", Self::hft_daemon_bin())
            .arg(format!("--shm={shm_name}"))
            .arg("--spin")
    }

    /// Resolved crypto daemon path: `$NGLAB_CRYPTO_DAEMON_BIN` if set and
    /// non-empty, else [`DEFAULT_CRYPTO_DAEMON_BIN`].
    pub fn crypto_daemon_bin() -> PathBuf {
        bin_from_env(CRYPTO_DAEMON_BIN_ENV, DEFAULT_CRYPTO_DAEMON_BIN)
    }

    /// Resolved HFT daemon path: `$NGLAB_HFT_DAEMON_BIN` if set and non-empty,
    /// else [`DEFAULT_HFT_DAEMON_BIN`].
    pub fn hft_daemon_bin() -> PathBuf {
        bin_from_env(HFT_DAEMON_BIN_ENV, DEFAULT_HFT_DAEMON_BIN)
    }

    /// Appends one argument.
    #[must_use]
    pub fn arg(mut self, arg: impl Into<OsString>) -> Self {
        self.args.push(arg.into());
        self
    }

    /// Appends several arguments.
    #[must_use]
    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<OsString>,
    {
        self.args.extend(args.into_iter().map(Into::into));
        self
    }

    /// Picks a free loopback port before every spawn and passes `--port=<n>`.
    #[must_use]
    pub fn with_dynamic_port(mut self) -> Self {
        self.dynamic_port = true;
        self
    }

    /// Replaces the restart policy.
    #[must_use]
    pub fn with_restart_policy(mut self, policy: RestartPolicy) -> Self {
        self.restart = policy;
        self
    }

    /// Replaces the `SIGTERM` -> `SIGKILL` grace period.
    #[must_use]
    pub fn with_shutdown_timeout(mut self, timeout: Duration) -> Self {
        self.shutdown_timeout = timeout;
        self
    }
}

fn bin_from_env(var: &str, default: &str) -> PathBuf {
    std::env::var_os(var)
        .filter(|value| !value.is_empty())
        .map_or_else(|| PathBuf::from(default), PathBuf::from)
}

/// Picks a currently free TCP port on `127.0.0.1`.
///
/// Binds `127.0.0.1:0`, reads the port the OS assigned, and releases it. Another
/// process can grab the port before the daemon binds it; the daemon then exits
/// with status 1 and the supervisor retries with a new port.
///
/// # Errors
/// Any error from binding the probe socket.
pub fn pick_free_port() -> io::Result<u16> {
    let probe = TcpListener::bind((Ipv4Addr::LOCALHOST, 0))?;
    Ok(probe.local_addr()?.port())
}

/// Handle to one supervised daemon.
///
/// Dropping the handle requests a graceful shutdown in the background; call
/// [`shutdown`](Self::shutdown) to wait for it.
pub struct Supervisor {
    name: String,
    status: watch::Receiver<DaemonStatus>,
    events: broadcast::Sender<DaemonStatus>,
    port: watch::Receiver<Option<u16>>,
    task: TaskHandle,
}

impl Supervisor {
    /// Starts supervising `spec` on the current Tokio runtime.
    ///
    /// # Panics
    /// Panics if called outside a Tokio runtime context.
    #[must_use = "dropping the supervisor stops the daemon"]
    pub fn spawn(spec: DaemonSpec) -> Self {
        // The task starts right away, so the first observable state is `Starting`
        // (never the terminal `Stopped`, which would end `wait_for` loops early).
        let (status_tx, status) = watch::channel(DaemonStatus::Starting);
        let (events, _) = broadcast::channel(EVENT_CAPACITY);
        let (port_tx, port) = watch::channel(None);
        let name = spec.name.clone();
        let publisher = StatusPublisher {
            status: status_tx,
            events: events.clone(),
        };
        let task = TaskHandle::spawn(move |stop| supervise(spec, publisher, port_tx, stop));
        Self {
            name,
            status,
            events,
            port,
            task,
        }
    }

    /// The daemon name from its spec.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Current lifecycle state.
    pub fn status(&self) -> DaemonStatus {
        self.status.borrow().clone()
    }

    /// Latest-value status channel. It closes after the supervisor task ends
    /// (after shutdown or once the daemon is `Failed`).
    pub fn subscribe(&self) -> watch::Receiver<DaemonStatus> {
        self.status.clone()
    }

    /// Every status transition from now on (bounded; a slow receiver sees
    /// `RecvError::Lagged`).
    pub fn events(&self) -> broadcast::Receiver<DaemonStatus> {
        self.events.subscribe()
    }

    /// Port passed to the running process, if it was spawned with a dynamic port.
    pub fn port(&self) -> Option<u16> {
        *self.port.borrow()
    }

    /// Channel of the active `--port` value (`None` while the process is down).
    pub fn subscribe_port(&self) -> watch::Receiver<Option<u16>> {
        self.port.clone()
    }

    /// Stops the daemon (`SIGTERM`, then `SIGKILL` after the spec's
    /// `shutdown_timeout`) and waits for the supervisor task to finish.
    /// Idempotent.
    pub async fn shutdown(&self) {
        self.task.stop().await;
    }
}

/// Publishes a status to both the watch and the broadcast channel.
struct StatusPublisher {
    status: watch::Sender<DaemonStatus>,
    events: broadcast::Sender<DaemonStatus>,
}

impl StatusPublisher {
    fn set(&self, status: DaemonStatus) {
        // No receivers is fine: nobody is listening to transitions right now.
        let _ = self.events.send(status.clone());
        self.status.send_replace(status);
    }
}

/// Why a process run ended.
enum RunEnd {
    /// The process exited (or could not be waited on).
    Exited(io::Result<ExitStatus>),
    /// The spawn failed with an error worth retrying.
    SpawnFailed(String),
}

/// What to do after a run ended.
enum Decision {
    Restart(String),
    Stop,
    Fail(String),
}

async fn supervise(
    spec: DaemonSpec,
    status: StatusPublisher,
    port_tx: watch::Sender<Option<u16>>,
    mut stop: StopSignal,
) {
    let mut tracker = RestartTracker::new(&spec.restart);
    loop {
        if stop.is_set() {
            break;
        }
        status.set(DaemonStatus::Starting);
        let end = match spawn_child(&spec) {
            Ok((mut child, port)) => {
                port_tx.send_replace(port);
                let pid = child.id().unwrap_or_default();
                tracing::info!(daemon = %spec.name, pid, port, "daemon started");
                status.set(DaemonStatus::Running {
                    pid,
                    since: unix_millis(),
                });
                let end = tokio::select! {
                    exit = child.wait() => RunEnd::Exited(exit),
                    () = stop.wait() => {
                        terminate(&spec, &mut child).await;
                        port_tx.send_replace(None);
                        break;
                    }
                };
                port_tx.send_replace(None);
                end
            }
            Err(SpawnError::Fatal(reason)) => {
                tracing::error!(daemon = %spec.name, "{reason}");
                status.set(DaemonStatus::Failed { reason });
                return;
            }
            Err(SpawnError::Transient(reason)) => RunEnd::SpawnFailed(reason),
        };

        match decide(&spec.restart, end) {
            Decision::Stop => {
                tracing::info!(daemon = %spec.name, "daemon exited cleanly; not restarting");
                status.set(DaemonStatus::Stopped);
                return;
            }
            Decision::Fail(reason) => {
                tracing::error!(daemon = %spec.name, "{reason}; not restarting");
                status.set(DaemonStatus::Failed { reason });
                return;
            }
            Decision::Restart(last) => {
                let Some(attempt) = tracker.record(Instant::now()) else {
                    let reason = format!(
                        "{} restart budget spent ({} restarts within {:?}); last run: {last}",
                        spec.name, spec.restart.max_restarts, spec.restart.window
                    );
                    tracing::error!(daemon = %spec.name, "{reason}");
                    status.set(DaemonStatus::Failed { reason });
                    return;
                };
                let delay = spec.restart.jittered_delay(attempt);
                tracing::warn!(daemon = %spec.name, attempt, ?delay, "{last}; restarting");
                status.set(DaemonStatus::Backoff {
                    attempt,
                    retry_in_ms: u64::try_from(delay.as_millis()).unwrap_or(u64::MAX),
                });
                tokio::select! {
                    () = tokio::time::sleep(delay) => {}
                    () = stop.wait() => break,
                }
            }
        }
    }
    status.set(DaemonStatus::Stopped);
}

fn decide(policy: &RestartPolicy, end: RunEnd) -> Decision {
    let (success, description) = match end {
        RunEnd::SpawnFailed(reason) => (false, reason),
        RunEnd::Exited(Err(err)) => (false, format!("waiting for the process failed: {err}")),
        RunEnd::Exited(Ok(exit)) => {
            if let Some(code) = exit.code() {
                if policy.fatal_exit_codes.contains(&code) {
                    return Decision::Fail(format!("{} (fatal exit code)", describe_exit(exit)));
                }
            }
            (exit.success(), describe_exit(exit))
        }
    };
    match (policy.mode, success) {
        (RestartMode::Always, _) | (RestartMode::OnFailure, false) => {
            Decision::Restart(description)
        }
        (RestartMode::OnFailure | RestartMode::Never, true) => Decision::Stop,
        (RestartMode::Never, false) => Decision::Fail(description),
    }
}

fn describe_exit(exit: ExitStatus) -> String {
    if let Some(code) = exit.code() {
        return format!("exited with status {code}");
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::ExitStatusExt;
        if let Some(signal) = exit.signal() {
            return format!("killed by signal {signal}");
        }
    }
    format!("exited ({exit})")
}

enum SpawnError {
    /// Retrying cannot help (missing binary, not executable).
    Fatal(String),
    /// Worth another attempt after backoff.
    Transient(String),
}

fn spawn_child(spec: &DaemonSpec) -> Result<(Child, Option<u16>), SpawnError> {
    let port = if spec.dynamic_port {
        let port = pick_free_port()
            .map_err(|err| SpawnError::Transient(format!("no free loopback port: {err}")))?;
        Some(port)
    } else {
        None
    };

    let mut cmd = Command::new(&spec.program);
    cmd.args(&spec.args);
    if let Some(port) = port {
        cmd.arg(format!("--port={port}"));
    }
    // ADR-0013: stdout carries nothing; logs go to stderr, which is forwarded
    // to `tracing`. The daemons never read stdin.
    cmd.stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().map_err(|err| {
        let msg = format!("cannot spawn {}: {err}", spec.program.display());
        match err.kind() {
            io::ErrorKind::NotFound | io::ErrorKind::PermissionDenied => SpawnError::Fatal(msg),
            _ => SpawnError::Transient(msg),
        }
    })?;

    if let Some(stderr) = child.stderr.take() {
        let name = spec.name.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                tracing::info!(target: "nglab::hub::daemon", daemon = %name, "{line}");
            }
        });
    }
    Ok((child, port))
}

/// Graceful stop: `SIGTERM`, wait up to the spec's timeout, then `SIGKILL`.
async fn terminate(spec: &DaemonSpec, child: &mut Child) {
    if let Ok(Some(exit)) = child.try_wait() {
        tracing::info!(daemon = %spec.name, "daemon already {}", describe_exit(exit));
        return;
    }
    if send_sigterm(child) {
        match tokio::time::timeout(spec.shutdown_timeout, child.wait()).await {
            Ok(Ok(exit)) => {
                tracing::info!(daemon = %spec.name, "daemon {} after SIGTERM", describe_exit(exit));
                return;
            }
            Ok(Err(err)) => {
                tracing::warn!(daemon = %spec.name, "waiting after SIGTERM failed: {err}");
            }
            Err(_) => tracing::warn!(
                daemon = %spec.name,
                timeout = ?spec.shutdown_timeout,
                "daemon ignored SIGTERM; sending SIGKILL"
            ),
        }
    }
    if let Err(err) = child.kill().await {
        tracing::error!(daemon = %spec.name, "SIGKILL failed: {err}");
    }
}

#[cfg(unix)]
fn send_sigterm(child: &Child) -> bool {
    let Some(pid) = child.id().and_then(|pid| libc::pid_t::try_from(pid).ok()) else {
        return false;
    };
    // SAFETY: kill(2) has no memory-safety preconditions. `pid` is our own child
    // and it has not been reaped (`try_wait` just returned `None`, and nothing
    // else waits on it), so the pid cannot have been recycled.
    unsafe { libc::kill(pid, libc::SIGTERM) == 0 }
}

#[cfg(not(unix))]
fn send_sigterm(_child: &Child) -> bool {
    // No SIGTERM equivalent: fall through to the forced kill.
    false
}

fn unix_millis() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;
    use tokio::time::timeout;

    const WAIT: Duration = Duration::from_secs(10);

    fn fast_policy(mode: RestartMode, max_restarts: u32) -> RestartPolicy {
        RestartPolicy {
            mode,
            initial_backoff: Duration::from_millis(10),
            max_backoff: Duration::from_millis(100),
            multiplier: 2.0,
            jitter: 0.0,
            max_restarts,
            window: Duration::from_secs(60),
            fatal_exit_codes: vec![2],
        }
    }

    fn sh(script: &str) -> DaemonSpec {
        DaemonSpec::new("stub", "sh").args(["-c", script])
    }

    async fn wait_status(
        rx: &mut watch::Receiver<DaemonStatus>,
        pred: impl FnMut(&DaemonStatus) -> bool,
    ) -> DaemonStatus {
        timeout(WAIT, rx.wait_for(pred))
            .await
            .expect("timed out waiting for status")
            .expect("status channel closed")
            .clone()
    }

    /// Collects transitions until a terminal state.
    async fn collect_until_terminal(
        events: &mut broadcast::Receiver<DaemonStatus>,
    ) -> Vec<DaemonStatus> {
        let mut seen = Vec::new();
        loop {
            let status = timeout(WAIT, events.recv())
                .await
                .expect("timed out waiting for a transition")
                .expect("event stream ended");
            let done = status.is_terminal();
            seen.push(status);
            if done {
                return seen;
            }
        }
    }

    #[test]
    fn backoff_grows_exponentially_and_is_capped() {
        let policy = RestartPolicy {
            initial_backoff: Duration::from_millis(100),
            max_backoff: Duration::from_secs(1),
            multiplier: 2.0,
            jitter: 0.0,
            ..RestartPolicy::default()
        };
        let delays: Vec<u128> = (1..=6)
            .map(|n| policy.backoff_delay(n, 0.0).as_millis())
            .collect();
        assert_eq!(delays, vec![100, 200, 400, 800, 1000, 1000]);
        // Attempt 0 behaves like attempt 1; huge attempts stay capped.
        assert_eq!(policy.backoff_delay(0, 0.0), Duration::from_millis(100));
        assert_eq!(policy.backoff_delay(u32::MAX, 0.0), Duration::from_secs(1));
    }

    #[test]
    fn jitter_stays_within_bounds_and_below_the_cap() {
        let policy = RestartPolicy {
            initial_backoff: Duration::from_millis(100),
            max_backoff: Duration::from_millis(250),
            multiplier: 2.0,
            jitter: 0.5,
            ..RestartPolicy::default()
        };
        assert_eq!(policy.backoff_delay(1, -1.0), Duration::from_millis(50));
        assert_eq!(policy.backoff_delay(1, 1.0), Duration::from_millis(150));
        // Out-of-range samples are clamped.
        assert_eq!(policy.backoff_delay(1, -7.0), Duration::from_millis(50));
        // 200 ms * 1.5 = 300 ms would exceed the cap.
        assert_eq!(policy.backoff_delay(2, 1.0), Duration::from_millis(250));
        for _ in 0..1000 {
            let d = policy.jittered_delay(1);
            assert!(d >= Duration::from_millis(50) && d <= Duration::from_millis(150));
        }
    }

    #[test]
    fn restart_budget_is_a_sliding_window() {
        let policy = RestartPolicy {
            max_restarts: 2,
            window: Duration::from_secs(10),
            ..RestartPolicy::default()
        };
        let mut tracker = RestartTracker::new(&policy);
        let t0 = Instant::now();
        assert_eq!(tracker.record(t0), Some(1));
        assert_eq!(tracker.record(t0 + Duration::from_secs(1)), Some(2));
        assert_eq!(tracker.record(t0 + Duration::from_secs(2)), None);
        // The first restart leaves the window: one slot frees up.
        assert_eq!(tracker.record(t0 + Duration::from_secs(10)), Some(2));
        // A long quiet period resets the attempt count (and the backoff).
        assert_eq!(tracker.record(t0 + Duration::from_secs(60)), Some(1));
    }

    #[test]
    fn status_serializes_as_tagged_union() {
        let running = DaemonStatus::Running {
            pid: 42,
            since: 1_764_000_000_000,
        };
        let json = serde_json::to_value(&running).unwrap();
        assert_eq!(
            json,
            serde_json::json!({"state": "running", "pid": 42, "since": 1_764_000_000_000u64})
        );
        let backoff = DaemonStatus::Backoff {
            attempt: 2,
            retry_in_ms: 400,
        };
        assert_eq!(
            serde_json::to_value(&backoff).unwrap(),
            serde_json::json!({"state": "backoff", "attempt": 2, "retry_in_ms": 400})
        );
        assert_eq!(
            serde_json::to_value(DaemonStatus::Stopped).unwrap(),
            serde_json::json!({"state": "stopped"})
        );
        let failed: DaemonStatus =
            serde_json::from_str(r#"{"state":"failed","reason":"boom"}"#).unwrap();
        assert_eq!(
            failed,
            DaemonStatus::Failed {
                reason: "boom".into()
            }
        );
    }

    #[test]
    fn bin_paths_fall_back_to_documented_defaults() {
        // Use variables nobody sets, so the test never mutates the environment.
        assert_eq!(
            bin_from_env("NGLAB_TEST_UNSET_DAEMON_BIN", DEFAULT_CRYPTO_DAEMON_BIN),
            PathBuf::from("target/go/crypto-daemon")
        );
        assert_eq!(DEFAULT_HFT_DAEMON_BIN, "target/cpp/hft_daemon");
        let hft = DaemonSpec::hft_daemon("/nglab_unit_test");
        assert_eq!(
            hft.args,
            vec![OsString::from("--shm=/nglab_unit_test"), "--spin".into()]
        );
        assert!(!hft.dynamic_port);
        assert!(DaemonSpec::crypto_daemon().dynamic_port);
    }

    #[test]
    fn picked_port_is_free_and_bindable() {
        let port = pick_free_port().unwrap();
        assert_ne!(port, 0);
        let listener = TcpListener::bind((Ipv4Addr::LOCALHOST, port)).unwrap();
        assert_eq!(listener.local_addr().unwrap().port(), port);
    }

    #[tokio::test]
    async fn crashing_daemon_backs_off_then_fails() {
        let sup = Supervisor::spawn(
            sh("exit 1").with_restart_policy(fast_policy(RestartMode::Always, 3)),
        );
        let mut events = sup.events();
        let seen = collect_until_terminal(&mut events).await;

        let backoffs: Vec<(u32, u64)> = seen
            .iter()
            .filter_map(|s| match s {
                DaemonStatus::Backoff {
                    attempt,
                    retry_in_ms,
                } => Some((*attempt, *retry_in_ms)),
                _ => None,
            })
            .collect();
        assert_eq!(backoffs, vec![(1, 10), (2, 20), (3, 40)]);
        let runs = seen
            .iter()
            .filter(|s| matches!(s, DaemonStatus::Running { .. }))
            .count();
        assert_eq!(runs, 4, "initial run + 3 restarts: {seen:?}");
        assert_eq!(seen.first(), Some(&DaemonStatus::Starting));
        match seen.last() {
            Some(DaemonStatus::Failed { reason }) => {
                assert!(reason.contains("restart budget"), "{reason}");
                assert!(reason.contains("exited with status 1"), "{reason}");
            }
            other => panic!("expected Failed, got {other:?}"),
        }
        assert!(matches!(sup.status(), DaemonStatus::Failed { .. }));
        sup.shutdown().await;
        assert!(matches!(sup.status(), DaemonStatus::Failed { .. }));
    }

    #[tokio::test]
    async fn restart_counts_reset_after_a_quiet_window() {
        let mut policy = fast_policy(RestartMode::Always, 2);
        // Each run lasts ~150 ms, longer than the window, so the budget never runs out.
        policy.window = Duration::from_millis(100);
        let sup = Supervisor::spawn(sh("sleep 0.15; exit 1").with_restart_policy(policy));
        let mut events = sup.events();
        let mut attempts = Vec::new();
        while attempts.len() < 4 {
            match timeout(WAIT, events.recv()).await.unwrap().unwrap() {
                DaemonStatus::Backoff { attempt, .. } => attempts.push(attempt),
                DaemonStatus::Failed { reason } => panic!("unexpected failure: {reason}"),
                _ => {}
            }
        }
        assert_eq!(attempts, vec![1, 1, 1, 1]);
        sup.shutdown().await;
        assert_eq!(sup.status(), DaemonStatus::Stopped);
    }

    #[tokio::test]
    async fn fatal_exit_code_fails_without_restart() {
        let sup = Supervisor::spawn(
            sh("exit 2").with_restart_policy(fast_policy(RestartMode::Always, 5)),
        );
        let mut events = sup.events();
        let seen = collect_until_terminal(&mut events).await;
        assert!(
            !seen
                .iter()
                .any(|s| matches!(s, DaemonStatus::Backoff { .. })),
            "{seen:?}"
        );
        match seen.last() {
            Some(DaemonStatus::Failed { reason }) => {
                assert!(reason.contains("status 2"), "{reason}")
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn restart_modes_handle_clean_exits() {
        let never_ok =
            Supervisor::spawn(sh("exit 0").with_restart_policy(fast_policy(RestartMode::Never, 5)));
        let never_err =
            Supervisor::spawn(sh("exit 3").with_restart_policy(fast_policy(RestartMode::Never, 5)));
        let on_failure_ok = Supervisor::spawn(
            sh("exit 0").with_restart_policy(fast_policy(RestartMode::OnFailure, 5)),
        );

        let mut rx = never_ok.subscribe();
        assert_eq!(
            wait_status(&mut rx, |s| s.is_terminal()).await,
            DaemonStatus::Stopped
        );
        let mut rx = on_failure_ok.subscribe();
        assert_eq!(
            wait_status(&mut rx, |s| s.is_terminal()).await,
            DaemonStatus::Stopped
        );
        let mut rx = never_err.subscribe();
        match wait_status(&mut rx, |s| s.is_terminal()).await {
            DaemonStatus::Failed { reason } => assert!(reason.contains("status 3"), "{reason}"),
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn missing_binary_fails_immediately() {
        let spec = DaemonSpec::new("ghost", "/nonexistent/nglab/ghost-daemon")
            .with_restart_policy(fast_policy(RestartMode::Always, 5));
        let sup = Supervisor::spawn(spec);
        let mut rx = sup.subscribe();
        match wait_status(&mut rx, |s| s.is_terminal()).await {
            DaemonStatus::Failed { reason } => {
                assert!(
                    reason.contains("/nonexistent/nglab/ghost-daemon"),
                    "{reason}"
                )
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn dynamic_port_is_passed_and_published() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("args");
        // `$0` is the output path; the supervisor appends `--port=<n>` as `$1`.
        let spec = DaemonSpec::new("stub", "sh")
            .args([
                "-c",
                r#"echo "$1" > "$0.tmp" && mv "$0.tmp" "$0"; exec sleep 30"#,
            ])
            .arg(out.as_os_str())
            .with_dynamic_port()
            .with_restart_policy(fast_policy(RestartMode::Never, 0));
        let sup = Supervisor::spawn(spec);
        let mut port_rx = sup.subscribe_port();
        let port = timeout(WAIT, port_rx.wait_for(Option::is_some))
            .await
            .unwrap()
            .unwrap()
            .unwrap_or_default();
        assert_ne!(port, 0);
        assert_eq!(sup.port(), Some(port));
        let written = wait_for_file(&out).await;
        assert_eq!(written.trim(), format!("--port={port}"));
        sup.shutdown().await;
        assert_eq!(sup.status(), DaemonStatus::Stopped);
        assert_eq!(sup.port(), None);
    }

    async fn wait_for_file(path: &Path) -> String {
        timeout(WAIT, async {
            loop {
                if let Ok(text) = std::fs::read_to_string(path) {
                    return text;
                }
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("stub never wrote its marker file")
    }

    #[tokio::test]
    async fn shutdown_sends_sigterm() {
        // A long grace period: finishing well before it proves SIGTERM worked.
        let spec = DaemonSpec::new("sleeper", "sleep")
            .arg("30")
            .with_shutdown_timeout(Duration::from_secs(30));
        let sup = Supervisor::spawn(spec);
        let mut rx = sup.subscribe();
        let pid = match wait_status(&mut rx, |s| matches!(s, DaemonStatus::Running { .. })).await {
            DaemonStatus::Running { pid, .. } => pid,
            other => panic!("expected Running, got {other:?}"),
        };
        assert!(Path::new(&format!("/proc/{pid}")).exists());

        let started = Instant::now();
        let mut events = sup.events();
        sup.shutdown().await;
        // `sleep` dies on SIGTERM at once; no SIGKILL escalation was needed.
        assert!(started.elapsed() < WAIT, "{:?}", started.elapsed());
        assert_eq!(sup.status(), DaemonStatus::Stopped);
        assert_eq!(events.recv().await.unwrap(), DaemonStatus::Stopped);
        assert!(
            !Path::new(&format!("/proc/{pid}")).exists(),
            "child {pid} not reaped"
        );
        // Idempotent.
        sup.shutdown().await;
    }

    #[tokio::test]
    async fn shutdown_escalates_to_sigkill() {
        let dir = tempfile::tempdir().unwrap();
        let ready = dir.path().join("ready");
        let spec = DaemonSpec::new("stubborn", "sh")
            .args(["-c", r#"trap "" TERM; : > "$0"; exec sleep 30"#])
            .arg(ready.as_os_str())
            .with_shutdown_timeout(Duration::from_millis(300));
        let sup = Supervisor::spawn(spec);
        wait_for_file(&ready).await;
        // Give `exec sleep` a moment to replace the shell (the ignored
        // disposition survives exec).
        tokio::time::sleep(Duration::from_millis(50)).await;
        let pid = match sup.status() {
            DaemonStatus::Running { pid, .. } => pid,
            other => panic!("expected Running, got {other:?}"),
        };

        let started = Instant::now();
        sup.shutdown().await;
        let took = started.elapsed();
        assert!(
            took >= Duration::from_millis(300),
            "SIGTERM was not ignored: {took:?}"
        );
        assert!(took < WAIT, "{took:?}");
        assert_eq!(sup.status(), DaemonStatus::Stopped);
        assert!(
            !Path::new(&format!("/proc/{pid}")).exists(),
            "child {pid} survived SIGKILL"
        );
    }

    #[tokio::test]
    async fn shutdown_during_backoff_stops_immediately() {
        let mut policy = fast_policy(RestartMode::Always, 5);
        policy.initial_backoff = Duration::from_secs(30);
        policy.max_backoff = Duration::from_secs(30);
        let sup = Supervisor::spawn(sh("exit 1").with_restart_policy(policy));
        let mut rx = sup.subscribe();
        wait_status(&mut rx, |s| matches!(s, DaemonStatus::Backoff { .. })).await;
        let started = Instant::now();
        sup.shutdown().await;
        // The 30 s backoff sleep is cancelled, not waited out.
        assert!(started.elapsed() < WAIT, "{:?}", started.elapsed());
        assert_eq!(sup.status(), DaemonStatus::Stopped);
    }

    #[tokio::test]
    async fn dropping_the_supervisor_stops_the_child() {
        let sup = Supervisor::spawn(DaemonSpec::new("sleeper", "sleep").arg("30"));
        let mut rx = sup.subscribe();
        let pid = match wait_status(&mut rx, |s| matches!(s, DaemonStatus::Running { .. })).await {
            DaemonStatus::Running { pid, .. } => pid,
            other => panic!("expected Running, got {other:?}"),
        };
        drop(sup);
        // The task observes the stop request and SIGTERMs the child.
        assert_eq!(
            wait_status(&mut rx, DaemonStatus::is_terminal).await,
            DaemonStatus::Stopped
        );
        timeout(WAIT, async {
            while Path::new(&format!("/proc/{pid}")).exists() {
                tokio::time::sleep(Duration::from_millis(10)).await;
            }
        })
        .await
        .expect("child survived the dropped supervisor");
    }
}
