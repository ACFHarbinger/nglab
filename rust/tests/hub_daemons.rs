//! End-to-end tests of `nglab::hub` against the REAL Go and C++ daemons.
//!
//! They are `#[ignore]`d because they need built binaries. Point the hub at
//! them and run the ignored tests:
//!
//! ```text
//! NGLAB_CRYPTO_DAEMON_BIN=$PWD/target/go/crypto-daemon \
//! NGLAB_HFT_DAEMON_BIN=$PWD/target/cpp/hft_daemon \
//!     cargo test -p nglab --test hub_daemons -- --ignored --test-threads=1
//! ```
//!
//! A test whose variable is unset prints a note and passes without doing
//! anything, so `--ignored` runs with only one binary available still work.
#![cfg(unix)]

use std::path::Path;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{Duration, Instant};

use nglab::hub::supervisor::{CRYPTO_DAEMON_BIN_ENV, HFT_DAEMON_BIN_ENV};
use nglab::hub::{
    DaemonSpec, DaemonStatus, Hub, HubConfig, HubHandle, HubStatus, LinkStatus, LoopbackConfig,
    ShmConfig,
};
use nglab::pb::frame::Payload;
use tokio::time::timeout;

const WAIT: Duration = Duration::from_secs(20);

/// The binary from `var`, or `None` (with a note) when it is not configured.
fn configured(var: &str) -> Option<String> {
    match std::env::var(var) {
        Ok(path) if !path.is_empty() => {
            assert!(Path::new(&path).is_file(), "{var}={path} does not exist");
            Some(path)
        }
        _ => {
            eprintln!("skipping: {var} is not set");
            None
        }
    }
}

fn unique_shm_name() -> String {
    static NEXT: AtomicU32 = AtomicU32::new(0);
    format!(
        "/nglab_it_{}_{}",
        std::process::id(),
        NEXT.fetch_add(1, Ordering::Relaxed)
    )
}

async fn wait_hub(hub: &HubHandle, mut pred: impl FnMut(&HubStatus) -> bool) -> HubStatus {
    let mut rx = hub.subscribe_status();
    let status = timeout(WAIT, rx.wait_for(|s| pred(s)))
        .await
        .unwrap_or_else(|_| panic!("timed out; last hub status: {:?}", hub.status()))
        .expect("hub status channel closed")
        .clone();
    status
}

fn running_pid(status: &Option<DaemonStatus>) -> Option<u32> {
    match status {
        Some(DaemonStatus::Running { pid, .. }) => Some(*pid),
        _ => None,
    }
}

fn unix_nanos() -> i64 {
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .expect("clock before 1970");
    i64::try_from(now.as_nanos()).expect("timestamp overflow")
}

fn kill_9(pid: u32) {
    let ok = std::process::Command::new("kill")
        .args(["-9", &pid.to_string()])
        .status()
        .expect("run kill")
        .success();
    assert!(ok, "kill -9 {pid} failed");
}

async fn next_heartbeat(
    frames: &mut tokio::sync::broadcast::Receiver<std::sync::Arc<nglab::pb::Frame>>,
) -> nglab::pb::Heartbeat {
    timeout(WAIT, async {
        loop {
            let frame = frames.recv().await.expect("frame stream ended");
            if let Some(Payload::Heartbeat(hb)) = &frame.payload {
                return hb.clone();
            }
        }
    })
    .await
    .expect("no heartbeat from the crypto daemon")
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs NGLAB_CRYPTO_DAEMON_BIN pointing at a built crypto-daemon"]
async fn real_crypto_daemon_streams_frames_and_survives_a_crash() {
    if configured(CRYPTO_DAEMON_BIN_ENV).is_none() {
        return;
    }
    let hub = Hub::start(HubConfig {
        crypto: Some(DaemonSpec::crypto_daemon()),
        loopback: Some(LoopbackConfig::default()),
        ..HubConfig::default()
    });
    let mut frames = hub.subscribe_frames();

    // ADR-0013: the first frame of a connection is a Heartbeat, then one per second.
    let first = next_heartbeat(&mut frames).await;
    assert!(!first.daemon.is_empty());
    let second = next_heartbeat(&mut frames).await;
    assert!(second.seq > first.seq, "{first:?} then {second:?}");
    let status = wait_hub(&hub, |s| {
        running_pid(&s.crypto).is_some() && s.loopback == Some(LinkStatus::Connected)
    })
    .await;
    let old_pid = running_pid(&status.crypto).unwrap_or_default();
    let old_port = hub.crypto_port();
    assert!(old_port.is_some());

    // Crash: the supervisor restarts it on a fresh port and the loopback follows.
    kill_9(old_pid);
    wait_hub(&hub, |s| {
        running_pid(&s.crypto).is_some_and(|pid| pid != old_pid)
            && s.loopback == Some(LinkStatus::Connected)
    })
    .await;
    next_heartbeat(&mut frames).await;
    let stats = hub.loopback_stats().unwrap_or_default();
    assert!(stats.connections >= 2, "{stats:?}");
    assert_eq!(stats.protocol_errors, 0, "{stats:?}");

    // ADR-0013: the daemon exits within 2 s of SIGTERM (no SIGKILL needed).
    let started = Instant::now();
    hub.shutdown().await;
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
    let done = hub.status();
    assert_eq!(done.crypto, Some(DaemonStatus::Stopped));
    assert_eq!(done.loopback, Some(LinkStatus::Closed));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
#[ignore = "needs NGLAB_HFT_DAEMON_BIN pointing at a built hft_daemon"]
async fn real_hft_daemon_publishes_telemetry_and_survives_a_crash() {
    if configured(HFT_DAEMON_BIN_ENV).is_none() {
        return;
    }
    let name = unique_shm_name();
    let hub = Hub::start(HubConfig {
        hft: Some(DaemonSpec::hft_daemon(&name)),
        shm: Some(ShmConfig::new(name.as_str())),
        ..HubConfig::default()
    });

    let status = wait_hub(&hub, |s| {
        running_pid(&s.hft).is_some() && s.shm == Some(LinkStatus::Connected)
    })
    .await;
    let old_pid = running_pid(&status.hft).unwrap_or_default();
    let mut telemetry = hub.subscribe_telemetry();
    let first = timeout(WAIT, telemetry.wait_for(Option::is_some))
        .await
        .expect("no telemetry from hft_daemon")
        .expect("telemetry channel closed")
        .clone()
        .unwrap_or_default();
    assert_eq!(first.seq % 2, 0, "snapshots are taken at even seq");
    assert_eq!(first.latency_hist.len(), 32);
    // `--spin` keeps publishing: the sequence advances.
    let later = timeout(
        WAIT,
        telemetry.wait_for(|t| t.as_ref().is_some_and(|t| t.seq > first.seq)),
    )
    .await
    .expect("telemetry stopped advancing")
    .expect("telemetry channel closed")
    .clone()
    .unwrap_or_default();
    assert!(later.last_write_unix_nanos >= first.last_write_unix_nanos);

    // Crash: the new process re-creates the segment and the poller re-opens it.
    // Only the new writer can publish a timestamp later than the crash.
    kill_9(old_pid);
    let crashed_at = unix_nanos();
    wait_hub(&hub, |s| {
        running_pid(&s.hft).is_some_and(|pid| pid != old_pid)
    })
    .await;
    timeout(
        WAIT,
        telemetry.wait_for(|t| {
            t.as_ref()
                .is_some_and(|t| t.last_write_unix_nanos > crashed_at)
        }),
    )
    .await
    .expect("the hub never re-attached to the restarted daemon's segment")
    .expect("telemetry channel closed");
    wait_hub(&hub, |s| s.shm == Some(LinkStatus::Connected)).await;

    hub.shutdown().await;
    let done = hub.status();
    assert_eq!(done.hft, Some(DaemonStatus::Stopped));
    assert_eq!(done.shm, Some(LinkStatus::Closed));
    // ADR-0013: after SIGTERM the writer unlinks its segment.
    let dev_shm = Path::new("/dev/shm");
    if dev_shm.is_dir() {
        assert!(
            !dev_shm.join(&name[1..]).exists(),
            "hft_daemon left {name} behind"
        );
    }
}
