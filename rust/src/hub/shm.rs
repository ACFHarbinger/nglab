//! Read-only seqlock reader for the C++ `MetricsBlock` v1 (ADR-0013 section 3).
//!
//! The HFT daemon is the single writer of a 384-byte POSIX shared-memory
//! segment (default [`DEFAULT_SHM_NAME`]). The hub maps it `PROT_READ` and
//! never writes to it, so a reader can never block or corrupt the writer.
//!
//! - [`MetricsBlockV1`] mirrors the frozen layout; compile-time assertions pin
//!   every field offset from the ADR table, the size, and the alignment.
//! - [`ShmReader::open`] maps the segment and validates the header: a missing
//!   or not yet initialized segment is [`ShmError::is_not_ready`] (retry later);
//!   a wrong magic, `layout_version`, or `block_size` is
//!   [`ShmError::is_incompatible`] and the payload is never interpreted.
//! - [`ShmReader::snapshot`] performs the seqlock read protocol with a bounded
//!   number of retries and returns a consistent [`MetricsSnapshot`].
//! - [`ShmPoller`] polls at [`ShmConfig::poll_interval`], publishes each new
//!   snapshot as [`pb::HftTelemetry`](crate::pb::HftTelemetry), reports
//!   staleness, and re-opens the segment by name after the daemon restarts.
//!
//! The mapping is released when the [`ShmReader`] is dropped.

use std::ffi::CString;
use std::hint::spin_loop;
use std::mem::{align_of, offset_of, size_of};
use std::ptr::{addr_of, NonNull};
use std::sync::atomic::{fence, Ordering};
use std::time::{Duration, Instant};

use tokio::sync::watch;
use tokio::time::MissedTickBehavior;

use super::supervisor::DaemonStatus;
use super::task::{StopSignal, TaskHandle};
use super::LinkStatus;
use crate::pb::HftTelemetry;

/// Default segment name (`/dev/shm/nglab_hft_metrics` on Linux).
pub const DEFAULT_SHM_NAME: &str = "/nglab_hft_metrics";

/// `magic` value: ASCII `"NGLABHFT"` read as a little-endian `u64`.
pub const METRICS_MAGIC: u64 = 0x5446_4842_414C_474E;

/// The only `layout_version` this reader understands.
pub const METRICS_LAYOUT_VERSION: u32 = 1;

/// Size of the v1 block in bytes (6 cache lines).
pub const METRICS_BLOCK_SIZE: usize = 384;

/// Number of latency histogram buckets.
pub const LATENCY_BUCKETS: usize = 32;

/// Default number of seqlock attempts before [`ShmError::Busy`] (ADR: about 64).
pub const DEFAULT_MAX_SPINS: u32 = 64;

/// `#[repr(C)]` mirror of the C++ `nglab::pod::MetricsBlockV1`.
///
/// All integers are little-endian on the wire; the reader converts with
/// `from_le`, so the mirror is also correct on big-endian hosts. Readers never
/// create a reference to the mapped block: fields are read through raw
/// pointers with volatile loads (see [`ShmReader::snapshot`]).
#[repr(C, align(64))]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricsBlockV1 {
    /// [`METRICS_MAGIC`], stored last at init with release ordering.
    pub magic: u64,
    /// [`METRICS_LAYOUT_VERSION`].
    pub layout_version: u32,
    /// [`METRICS_BLOCK_SIZE`].
    pub block_size: u32,
    /// Seqlock counter: odd while the payload is being written.
    pub seq: u64,
    /// Ticks processed since daemon start.
    pub ticks_processed: u64,
    /// Orders matched since daemon start.
    pub orders_matched: u64,
    /// Writer-computed median latency in nanoseconds.
    pub p50_latency_ns: u64,
    /// Writer-computed 99th-percentile latency in nanoseconds.
    pub p99_latency_ns: u64,
    /// Maximum latency since daemon start, in nanoseconds.
    pub max_latency_ns: u64,
    /// Raw TSC at publish (same host and boot only).
    pub last_write_tsc: i64,
    /// `CLOCK_REALTIME` nanoseconds at publish.
    pub last_write_unix_nanos: i64,
    /// Best bid, `0.0` when the bid side is empty.
    pub best_bid: f64,
    /// Best ask, `0.0` when the ask side is empty.
    pub best_ask: f64,
    /// Cumulative counts; bucket `i` covers `[2^i, 2^(i+1))` ns.
    pub latency_hist: [u64; LATENCY_BUCKETS],
    /// Zero padding up to 384 bytes.
    pub reserved: [u8; 32],
}

// The ADR-0013 table, byte for byte.
const _: () = assert!(offset_of!(MetricsBlockV1, magic) == 0);
const _: () = assert!(offset_of!(MetricsBlockV1, layout_version) == 8);
const _: () = assert!(offset_of!(MetricsBlockV1, block_size) == 12);
const _: () = assert!(offset_of!(MetricsBlockV1, seq) == 16);
const _: () = assert!(offset_of!(MetricsBlockV1, ticks_processed) == 24);
const _: () = assert!(offset_of!(MetricsBlockV1, orders_matched) == 32);
const _: () = assert!(offset_of!(MetricsBlockV1, p50_latency_ns) == 40);
const _: () = assert!(offset_of!(MetricsBlockV1, p99_latency_ns) == 48);
const _: () = assert!(offset_of!(MetricsBlockV1, max_latency_ns) == 56);
const _: () = assert!(offset_of!(MetricsBlockV1, last_write_tsc) == 64);
const _: () = assert!(offset_of!(MetricsBlockV1, last_write_unix_nanos) == 72);
const _: () = assert!(offset_of!(MetricsBlockV1, best_bid) == 80);
const _: () = assert!(offset_of!(MetricsBlockV1, best_ask) == 88);
const _: () = assert!(offset_of!(MetricsBlockV1, latency_hist) == 96);
const _: () = assert!(offset_of!(MetricsBlockV1, reserved) == 352);
const _: () = assert!(size_of::<[u64; LATENCY_BUCKETS]>() == 256);
const _: () = assert!(size_of::<MetricsBlockV1>() == METRICS_BLOCK_SIZE);
const _: () = assert!(align_of::<MetricsBlockV1>() == 64);
const _: () = assert!(u64::from_le_bytes(*b"NGLABHFT") == METRICS_MAGIC);

/// A consistent copy of the seqlock-protected payload.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricsSnapshot {
    /// The even sequence number the snapshot was taken at.
    pub seq: u64,
    /// Ticks processed since daemon start.
    pub ticks_processed: u64,
    /// Orders matched since daemon start.
    pub orders_matched: u64,
    /// Median latency in nanoseconds.
    pub p50_latency_ns: u64,
    /// 99th-percentile latency in nanoseconds.
    pub p99_latency_ns: u64,
    /// Maximum latency in nanoseconds.
    pub max_latency_ns: u64,
    /// Raw TSC at publish.
    pub last_write_tsc: i64,
    /// `CLOCK_REALTIME` nanoseconds at publish.
    pub last_write_unix_nanos: i64,
    /// Best bid (`0.0` when empty).
    pub best_bid: f64,
    /// Best ask (`0.0` when empty).
    pub best_ask: f64,
    /// Cumulative latency histogram.
    pub latency_hist: [u64; LATENCY_BUCKETS],
}

impl From<MetricsSnapshot> for HftTelemetry {
    fn from(s: MetricsSnapshot) -> Self {
        Self {
            seq: s.seq,
            ticks_processed: s.ticks_processed,
            orders_matched: s.orders_matched,
            p50_latency_ns: s.p50_latency_ns,
            p99_latency_ns: s.p99_latency_ns,
            max_latency_ns: s.max_latency_ns,
            last_write_tsc: s.last_write_tsc,
            last_write_unix_nanos: s.last_write_unix_nanos,
            best_bid: s.best_bid,
            best_ask: s.best_ask,
            latency_hist: s.latency_hist.to_vec(),
        }
    }
}

/// Errors from opening or reading the metrics segment.
#[derive(Debug, thiserror::Error)]
pub enum ShmError {
    /// The name is not a valid POSIX shm name (`/` followed by 1..=254 bytes, no `/` or NUL).
    #[error("invalid shared-memory name {0:?}")]
    InvalidName(String),
    /// The segment does not exist yet, is smaller than 384 bytes, or has
    /// `magic == 0` (writer still initializing). Retry later.
    #[error("metrics segment {name} not ready: {reason}")]
    NotReady {
        /// Segment name.
        name: String,
        /// What is missing.
        reason: &'static str,
    },
    /// `magic` is neither 0 nor [`METRICS_MAGIC`]: not an `NGLab` metrics block.
    #[error("metrics segment has magic {0:#018x}, expected {METRICS_MAGIC:#018x}")]
    BadMagic(u64),
    /// A `layout_version` other than [`METRICS_LAYOUT_VERSION`].
    #[error(
        "metrics segment has layout_version {0}, this reader supports {METRICS_LAYOUT_VERSION}"
    )]
    UnsupportedVersion(u32),
    /// A `block_size` other than [`METRICS_BLOCK_SIZE`].
    #[error("metrics segment has block_size {0}, expected {METRICS_BLOCK_SIZE}")]
    BadBlockSize(u32),
    /// The seqlock stayed odd or kept changing for this many attempts.
    #[error("seqlock still busy after {0} attempts")]
    Busy(u32),
    /// A system call failed.
    #[error("{op} failed: {source}")]
    Io {
        /// The failing call (`shm_open`, `fstat`, `mmap`).
        op: &'static str,
        /// The OS error.
        source: std::io::Error,
    },
}

impl ShmError {
    /// `true` when the segment may become readable later (missing, too small,
    /// or not initialized yet).
    pub fn is_not_ready(&self) -> bool {
        matches!(self, Self::NotReady { .. })
    }

    /// `true` when the segment exists but is not a v1 metrics block; it must be
    /// refused rather than interpreted.
    pub fn is_incompatible(&self) -> bool {
        matches!(
            self,
            Self::BadMagic(_) | Self::UnsupportedVersion(_) | Self::BadBlockSize(_)
        )
    }
}

/// Checks the POSIX portable shm name rules and returns it as a C string.
fn shm_name(name: &str) -> Result<CString, ShmError> {
    let invalid = || ShmError::InvalidName(name.to_owned());
    let rest = name.strip_prefix('/').ok_or_else(invalid)?;
    if rest.is_empty() || rest.len() > 254 || rest.contains('/') {
        return Err(invalid());
    }
    CString::new(name).map_err(|_| invalid())
}

/// A read-only mapping of one metrics segment.
///
/// The mapping is unmapped on drop. It survives `shm_unlink` by the writer and
/// then keeps showing the dead writer's last values: re-open by name after the
/// daemon restarts (the [`ShmPoller`] does this automatically).
pub struct ShmReader {
    name: String,
    block: NonNull<MetricsBlockV1>,
    identity: (u64, u64),
    max_spins: u32,
}

// SAFETY: the reader only performs volatile loads through a pointer into a
// process-wide `MAP_SHARED`, `PROT_READ` mapping that lives exactly as long as
// the `ShmReader`. Nothing is thread-local and nothing is written, so moving
// the reader to another thread or sharing it between threads is sound.
unsafe impl Send for ShmReader {}
// SAFETY: see the `Send` impl; `&ShmReader` only allows the same loads.
unsafe impl Sync for ShmReader {}

impl ShmReader {
    /// Opens `name` read-only and validates its header.
    ///
    /// # Errors
    /// - [`ShmError::InvalidName`] for a malformed name;
    /// - [`ShmError::NotReady`] if the segment is missing, smaller than 384
    ///   bytes, or has `magic == 0`;
    /// - [`ShmError::BadMagic`], [`ShmError::UnsupportedVersion`], or
    ///   [`ShmError::BadBlockSize`] for a block this reader must refuse;
    /// - [`ShmError::Io`] for other system-call failures.
    pub fn open(name: &str) -> Result<Self, ShmError> {
        let c_name = shm_name(name)?;
        let (base, identity) = sys::map_readonly(name, &c_name)?;
        let reader = Self {
            name: name.to_owned(),
            block: base.cast(),
            identity,
            max_spins: DEFAULT_MAX_SPINS,
        };
        // On error the reader is dropped here, which unmaps the segment.
        reader.validate_header()?;
        Ok(reader)
    }

    /// Sets how many seqlock attempts [`snapshot`](Self::snapshot) makes (at least 1).
    #[must_use]
    pub fn with_max_spins(mut self, max_spins: u32) -> Self {
        self.max_spins = max_spins.max(1);
        self
    }

    /// The segment name this reader was opened with.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// `true` if both readers map the same underlying segment (same device and
    /// inode), i.e. the name was not re-created in between.
    pub fn same_segment(&self, other: &Self) -> bool {
        self.identity == other.identity
    }

    fn validate_header(&self) -> Result<(), ShmError> {
        let p = self.block.as_ptr().cast_const();
        // SAFETY: `p` points to a live, 64-aligned mapping of at least 384
        // readable bytes for as long as `self` exists; every field is naturally
        // aligned (asserted above). No reference to shared memory is created.
        let magic = u64::from_le(unsafe { addr_of!((*p).magic).read_volatile() });
        // Pairs with the writer's release store of `magic`.
        fence(Ordering::Acquire);
        if magic == 0 {
            return Err(ShmError::NotReady {
                name: self.name.clone(),
                reason: "header not initialized (magic is 0)",
            });
        }
        if magic != METRICS_MAGIC {
            return Err(ShmError::BadMagic(magic));
        }
        // SAFETY: as above.
        let version = u32::from_le(unsafe { addr_of!((*p).layout_version).read_volatile() });
        if version != METRICS_LAYOUT_VERSION {
            return Err(ShmError::UnsupportedVersion(version));
        }
        // SAFETY: as above.
        let size = u32::from_le(unsafe { addr_of!((*p).block_size).read_volatile() });
        if size as usize != METRICS_BLOCK_SIZE {
            return Err(ShmError::BadBlockSize(size));
        }
        Ok(())
    }

    /// Takes a consistent snapshot with the seqlock read protocol.
    ///
    /// ```text
    /// s1 = seq (acquire); if odd -> retry
    /// copy payload words
    /// fence(acquire); s2 = seq; if s2 != s1 -> retry
    /// ```
    ///
    /// The mapping is `PROT_READ`, so the words are read with
    /// `ptr::read_volatile` (one aligned 8-byte load each) instead of atomics,
    /// which would require writable memory; the `Acquire` fences provide the
    /// ordering. A torn copy is always detected because the writer makes `seq`
    /// odd before touching the payload and even again afterwards.
    ///
    /// # Errors
    /// [`ShmError::Busy`] if no stable copy was obtained within the configured
    /// number of attempts (the writer is mid-publish, or died mid-publish).
    pub fn snapshot(&self) -> Result<MetricsSnapshot, ShmError> {
        let p = self.block.as_ptr().cast_const();
        for _ in 0..self.max_spins {
            // SAFETY: see `validate_header`.
            let s1 = u64::from_le(unsafe { addr_of!((*p).seq).read_volatile() });
            fence(Ordering::Acquire);
            if s1 & 1 == 1 {
                spin_loop();
                continue;
            }
            // SAFETY: see `validate_header`.
            let snapshot = unsafe { read_payload(p, s1) };
            fence(Ordering::Acquire);
            // SAFETY: see `validate_header`.
            let s2 = u64::from_le(unsafe { addr_of!((*p).seq).read_volatile() });
            if s1 == s2 {
                return Ok(snapshot);
            }
            spin_loop();
        }
        Err(ShmError::Busy(self.max_spins))
    }
}

/// Copies the payload words. The result is only meaningful if `seq` is
/// unchanged afterwards.
///
/// # Safety
/// `p` must point to a live mapping of at least 384 readable bytes, aligned to 64.
unsafe fn read_payload(p: *const MetricsBlockV1, seq: u64) -> MetricsSnapshot {
    // SAFETY (for every read below): guaranteed by the caller; each field is a
    // naturally aligned 8-byte word inside the mapping.
    unsafe {
        let u = |field: *const u64| u64::from_le(field.read_volatile());
        let i = |field: *const i64| i64::from_le(field.read_volatile());
        let f =
            |field: *const f64| f64::from_bits(u64::from_le(field.cast::<u64>().read_volatile()));
        let hist_base = addr_of!((*p).latency_hist).cast::<u64>();
        let mut latency_hist = [0u64; LATENCY_BUCKETS];
        for (bucket, slot) in latency_hist.iter_mut().enumerate() {
            *slot = u(hist_base.add(bucket));
        }
        MetricsSnapshot {
            seq,
            ticks_processed: u(addr_of!((*p).ticks_processed)),
            orders_matched: u(addr_of!((*p).orders_matched)),
            p50_latency_ns: u(addr_of!((*p).p50_latency_ns)),
            p99_latency_ns: u(addr_of!((*p).p99_latency_ns)),
            max_latency_ns: u(addr_of!((*p).max_latency_ns)),
            last_write_tsc: i(addr_of!((*p).last_write_tsc)),
            last_write_unix_nanos: i(addr_of!((*p).last_write_unix_nanos)),
            best_bid: f(addr_of!((*p).best_bid)),
            best_ask: f(addr_of!((*p).best_ask)),
            latency_hist,
        }
    }
}

impl Drop for ShmReader {
    fn drop(&mut self) {
        sys::unmap(self.block.cast(), METRICS_BLOCK_SIZE);
    }
}

impl std::fmt::Debug for ShmReader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ShmReader")
            .field("name", &self.name)
            .field("max_spins", &self.max_spins)
            .finish_non_exhaustive()
    }
}

#[cfg(unix)]
mod sys {
    use std::ffi::CStr;
    use std::io;
    use std::ptr::NonNull;

    use super::{ShmError, METRICS_BLOCK_SIZE};

    /// Closes a file descriptor on drop.
    struct Fd(libc::c_int);

    impl Drop for Fd {
        fn drop(&mut self) {
            // SAFETY: we own the descriptor and close it exactly once.
            unsafe { libc::close(self.0) };
        }
    }

    /// `shm_open(O_RDONLY)` + `fstat` + `mmap(PROT_READ)`; the descriptor is
    /// closed before returning (the mapping outlives it). Returns the base
    /// address and the segment's `(st_dev, st_ino)`.
    pub(super) fn map_readonly(
        name: &str,
        c_name: &CStr,
    ) -> Result<(NonNull<u8>, (u64, u64)), ShmError> {
        // POSIX sets FD_CLOEXEC on descriptors from shm_open, so no O_CLOEXEC
        // (which not every platform accepts here).
        // SAFETY: `c_name` is a valid NUL-terminated string.
        let raw = unsafe { libc::shm_open(c_name.as_ptr(), libc::O_RDONLY, 0) };
        if raw < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::NotFound {
                return Err(ShmError::NotReady {
                    name: name.to_owned(),
                    reason: "segment does not exist",
                });
            }
            return Err(ShmError::Io {
                op: "shm_open",
                source: err,
            });
        }
        let fd = Fd(raw);

        // SAFETY: `stat` is plain old data; all-zero is a valid value.
        let mut st: libc::stat = unsafe { std::mem::zeroed() };
        // SAFETY: `fd` is open and `st` is a valid out-pointer.
        if unsafe { libc::fstat(fd.0, &raw mut st) } != 0 {
            return Err(ShmError::Io {
                op: "fstat",
                source: io::Error::last_os_error(),
            });
        }
        // The writer may be between shm_open and ftruncate.
        let big_enough = usize::try_from(st.st_size).is_ok_and(|size| size >= METRICS_BLOCK_SIZE);
        if !big_enough {
            return Err(ShmError::NotReady {
                name: name.to_owned(),
                reason: "segment smaller than 384 bytes",
            });
        }

        // SAFETY: we ask the kernel for a fresh read-only shared mapping of an
        // open descriptor whose object is at least METRICS_BLOCK_SIZE bytes.
        let addr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                METRICS_BLOCK_SIZE,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd.0,
                0,
            )
        };
        if addr == libc::MAP_FAILED {
            return Err(ShmError::Io {
                op: "mmap",
                source: io::Error::last_os_error(),
            });
        }
        let base = NonNull::new(addr.cast::<u8>()).ok_or(ShmError::Io {
            op: "mmap",
            source: io::Error::other("mmap returned a null mapping"),
        })?;
        // Lossless on every supported platform; the identity only needs to be
        // stable, not meaningful.
        #[allow(clippy::unnecessary_cast)]
        let identity = (st.st_dev as u64, st.st_ino as u64);
        Ok((base, identity))
    }

    pub(super) fn unmap(base: NonNull<u8>, len: usize) {
        // SAFETY: `base`/`len` describe a mapping created by `map_readonly`
        // that is unmapped exactly once (from `ShmReader::drop`).
        unsafe { libc::munmap(base.as_ptr().cast(), len) };
    }
}

#[cfg(not(unix))]
mod sys {
    use std::ffi::CStr;
    use std::ptr::NonNull;

    use super::ShmError;

    pub(super) fn map_readonly(
        _name: &str,
        _c_name: &CStr,
    ) -> Result<(NonNull<u8>, (u64, u64)), ShmError> {
        Err(ShmError::Io {
            op: "shm_open",
            source: std::io::Error::new(
                std::io::ErrorKind::Unsupported,
                "POSIX shared memory is only available on Unix",
            ),
        })
    }

    pub(super) fn unmap(_base: NonNull<u8>, _len: usize) {}
}

/// Settings of the [`ShmPoller`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShmConfig {
    /// Segment name, e.g. [`DEFAULT_SHM_NAME`].
    pub name: String,
    /// How often the segment is sampled.
    pub poll_interval: Duration,
    /// The data counts as stale when `seq` and `last_write_unix_nanos` have not
    /// advanced for this long.
    pub stale_after: Duration,
    /// Minimum delay between (re-)open attempts while the segment is missing,
    /// incompatible, or stale.
    pub reopen_interval: Duration,
    /// Seqlock attempts per sample (see [`ShmReader::with_max_spins`]).
    pub max_spins: u32,
}

impl Default for ShmConfig {
    fn default() -> Self {
        Self::new(DEFAULT_SHM_NAME)
    }
}

impl ShmConfig {
    /// Defaults (100 ms polling, stale after 2 s, re-open every 500 ms, 64
    /// spins) for the segment `name`.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            poll_interval: Duration::from_millis(100),
            stale_after: Duration::from_secs(2),
            reopen_interval: Duration::from_millis(500),
            max_spins: DEFAULT_MAX_SPINS,
        }
    }
}

/// Background task that samples the metrics segment.
///
/// Dropping the handle stops the task in the background (which unmaps the
/// segment); call [`shutdown`](Self::shutdown) to wait for it.
pub struct ShmPoller {
    telemetry: watch::Receiver<Option<HftTelemetry>>,
    status: watch::Receiver<LinkStatus>,
    task: TaskHandle,
}

impl ShmPoller {
    /// Starts polling on the current Tokio runtime.
    ///
    /// When `daemon` is the HFT daemon's status channel, the segment is
    /// re-opened by name as soon as a new daemon process is running.
    ///
    /// # Panics
    /// Panics if called outside a Tokio runtime context.
    #[must_use = "dropping the poller stops it"]
    pub fn spawn(config: ShmConfig, daemon: Option<watch::Receiver<DaemonStatus>>) -> Self {
        let (telemetry_tx, telemetry) = watch::channel(None);
        let (status_tx, status) = watch::channel(LinkStatus::Connecting);
        let task =
            TaskHandle::spawn(move |stop| poll(config, daemon, telemetry_tx, status_tx, stop));
        Self {
            telemetry,
            status,
            task,
        }
    }

    /// Latest telemetry (`None` until the first snapshot). A new value is
    /// published only when the snapshot changed.
    pub fn subscribe(&self) -> watch::Receiver<Option<HftTelemetry>> {
        self.telemetry.clone()
    }

    /// The most recent snapshot, if any.
    pub fn latest(&self) -> Option<HftTelemetry> {
        self.telemetry.borrow().clone()
    }

    /// Current segment state.
    pub fn status(&self) -> LinkStatus {
        self.status.borrow().clone()
    }

    /// Latest-value segment state channel (closes after shutdown).
    pub fn subscribe_status(&self) -> watch::Receiver<LinkStatus> {
        self.status.clone()
    }

    /// Stops polling, unmaps the segment, and waits for the task. Idempotent.
    pub async fn shutdown(&self) {
        self.task.stop().await;
    }
}

/// Resolves with the next daemon status; never resolves without a channel.
async fn next_daemon_status(
    daemon: &mut Option<watch::Receiver<DaemonStatus>>,
) -> Option<DaemonStatus> {
    let Some(rx) = daemon.as_mut() else {
        return std::future::pending().await;
    };
    if rx.changed().await.is_ok() {
        return Some(rx.borrow_and_update().clone());
    }
    *daemon = None;
    None
}

fn set_status(tx: &watch::Sender<LinkStatus>, status: LinkStatus) {
    tx.send_if_modified(|current| {
        if *current == status {
            false
        } else {
            *current = status;
            true
        }
    });
}

async fn poll(
    config: ShmConfig,
    mut daemon: Option<watch::Receiver<DaemonStatus>>,
    telemetry: watch::Sender<Option<HftTelemetry>>,
    status: watch::Sender<LinkStatus>,
    mut stop: StopSignal,
) {
    let mut reader: Option<ShmReader> = None;
    let mut last_marker: Option<(u64, i64)> = None;
    let mut last_progress = Instant::now();
    let mut next_open = Instant::now();
    let mut force_reopen = false;
    let mut daemon_pid: Option<u32> = None;
    let mut last_error = String::new();

    let mut ticker = tokio::time::interval(config.poll_interval);
    ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);

    loop {
        tokio::select! {
            () = stop.wait() => break,
            _ = ticker.tick() => {}
            Some(daemon_status) = next_daemon_status(&mut daemon) => {
                if let DaemonStatus::Running { pid, .. } = daemon_status {
                    if daemon_pid.replace(pid) != Some(pid) {
                        // A new writer: the old mapping shows a dead block.
                        force_reopen = true;
                    }
                }
            }
        }

        let now = Instant::now();
        let stale = reader.is_some() && now.duration_since(last_progress) >= config.stale_after;
        if (reader.is_none() || stale || force_reopen) && (force_reopen || now >= next_open) {
            force_reopen = false;
            next_open = now + config.reopen_interval;
            match ShmReader::open(&config.name) {
                Ok(fresh) => {
                    let fresh = fresh.with_max_spins(config.max_spins);
                    if reader
                        .as_ref()
                        .is_some_and(|current| current.same_segment(&fresh))
                    {
                        // Same segment: nothing to switch to.
                    } else {
                        tracing::info!(segment = %config.name, "attached to HFT metrics segment");
                        reader = Some(fresh);
                        last_marker = None;
                        last_progress = now;
                        last_error.clear();
                    }
                }
                Err(err) => {
                    // The previous mapping (if any) belongs to a writer that is
                    // gone or was replaced: drop it.
                    reader = None;
                    let message = err.to_string();
                    if err.is_not_ready() {
                        set_status(&status, LinkStatus::Connecting);
                    } else {
                        if message != last_error {
                            tracing::warn!(segment = %config.name, "refusing metrics segment: {message}");
                        }
                        set_status(
                            &status,
                            LinkStatus::Error {
                                reason: message.clone(),
                            },
                        );
                    }
                    last_error = message;
                }
            }
        }

        let Some(current) = reader.as_ref() else {
            continue;
        };
        match current.snapshot() {
            Ok(snapshot) => {
                let marker = (snapshot.seq, snapshot.last_write_unix_nanos);
                if last_marker != Some(marker) {
                    last_marker = Some(marker);
                    last_progress = now;
                    telemetry.send_replace(Some(snapshot.into()));
                }
            }
            Err(ShmError::Busy(spins)) => {
                tracing::trace!(segment = %config.name, spins, "seqlock busy; retrying next tick");
            }
            Err(err) => {
                tracing::warn!(segment = %config.name, "snapshot failed: {err}");
            }
        }
        if now.duration_since(last_progress) >= config.stale_after {
            set_status(&status, LinkStatus::Stale);
        } else {
            set_status(&status, LinkStatus::Connected);
        }
    }
    drop(reader);
    status.send_replace(LinkStatus::Closed);
}

#[cfg(all(test, unix))]
pub(crate) mod test_writer {
    //! An in-process writer that follows the ADR-0013 writer lifecycle, for tests.

    use super::*;
    use std::sync::atomic::{AtomicU32, AtomicU64};

    static NEXT: AtomicU32 = AtomicU32::new(0);

    /// A unique segment name for this test process.
    pub(crate) fn unique_name(tag: &str) -> String {
        let n = NEXT.fetch_add(1, Ordering::Relaxed);
        format!("/nglab_test_{}_{tag}_{n}", std::process::id())
    }

    /// Owner of a read-write mapping; unlinks the segment on drop.
    pub(crate) struct TestWriter {
        name: CString,
        base: *mut u8,
        unlink_on_drop: bool,
    }

    // SAFETY: the writer only touches its own mapping through atomics.
    unsafe impl Send for TestWriter {}
    // SAFETY: all accesses are atomic.
    unsafe impl Sync for TestWriter {}

    impl TestWriter {
        /// Creates the segment with `len` bytes and maps it read-write, without
        /// initializing the header (magic stays 0).
        pub(crate) fn create_raw(name: &str, len: usize) -> Self {
            let c_name = CString::new(name).unwrap();
            // SAFETY: plain syscalls on a valid C string; results are checked.
            unsafe {
                libc::shm_unlink(c_name.as_ptr());
                let fd = libc::shm_open(
                    c_name.as_ptr(),
                    libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                    0o600,
                );
                assert!(fd >= 0, "shm_open: {}", std::io::Error::last_os_error());
                assert_eq!(libc::ftruncate(fd, len as libc::off_t), 0);
                let base = if len >= METRICS_BLOCK_SIZE {
                    let addr = libc::mmap(
                        std::ptr::null_mut(),
                        METRICS_BLOCK_SIZE,
                        libc::PROT_READ | libc::PROT_WRITE,
                        libc::MAP_SHARED,
                        fd,
                        0,
                    );
                    assert_ne!(addr, libc::MAP_FAILED);
                    addr.cast::<u8>()
                } else {
                    std::ptr::null_mut()
                };
                libc::close(fd);
                Self {
                    name: c_name,
                    base,
                    unlink_on_drop: true,
                }
            }
        }

        /// Creates and fully initializes a v1 block (header last, magic released).
        pub(crate) fn create(name: &str) -> Self {
            let writer = Self::create_raw(name, METRICS_BLOCK_SIZE);
            writer.init_header(
                METRICS_MAGIC,
                METRICS_LAYOUT_VERSION,
                METRICS_BLOCK_SIZE as u32,
            );
            writer
        }

        fn word(&self, offset: usize) -> &AtomicU64 {
            assert!(
                !self.base.is_null() && offset.is_multiple_of(8) && offset < METRICS_BLOCK_SIZE
            );
            // SAFETY: the mapping is read-write, 64-aligned, and lives as long
            // as `self`; `offset` is an 8-aligned in-bounds word.
            unsafe { AtomicU64::from_ptr(self.base.add(offset).cast()) }
        }

        /// Writes `layout_version`/`block_size`, then stores `magic` with release.
        pub(crate) fn init_header(&self, magic: u64, version: u32, block_size: u32) {
            let version_and_size = u64::from(version) | (u64::from(block_size) << 32);
            self.word(offset_of!(MetricsBlockV1, layout_version))
                .store(version_and_size.to_le(), Ordering::Relaxed);
            self.word(offset_of!(MetricsBlockV1, seq))
                .store(0, Ordering::Relaxed);
            self.word(offset_of!(MetricsBlockV1, magic))
                .store(magic.to_le(), Ordering::Release);
        }

        /// Publishes `snapshot`'s payload with the seqlock write protocol.
        pub(crate) fn publish(&self, snapshot: &MetricsSnapshot) {
            self.begin_write();
            self.store_payload(snapshot);
            self.end_write();
        }

        /// Makes `seq` odd (write in progress).
        pub(crate) fn begin_write(&self) {
            let seq = self.word(offset_of!(MetricsBlockV1, seq));
            let s = u64::from_le(seq.load(Ordering::Relaxed));
            seq.store((s + 1).to_le(), Ordering::Relaxed);
            fence(Ordering::Release);
        }

        /// Stores the payload words (relaxed).
        pub(crate) fn store_payload(&self, s: &MetricsSnapshot) {
            let put = |offset: usize, v: u64| self.word(offset).store(v.to_le(), Ordering::Relaxed);
            put(
                offset_of!(MetricsBlockV1, ticks_processed),
                s.ticks_processed,
            );
            put(offset_of!(MetricsBlockV1, orders_matched), s.orders_matched);
            put(offset_of!(MetricsBlockV1, p50_latency_ns), s.p50_latency_ns);
            put(offset_of!(MetricsBlockV1, p99_latency_ns), s.p99_latency_ns);
            put(offset_of!(MetricsBlockV1, max_latency_ns), s.max_latency_ns);
            put(
                offset_of!(MetricsBlockV1, last_write_tsc),
                s.last_write_tsc as u64,
            );
            put(
                offset_of!(MetricsBlockV1, last_write_unix_nanos),
                s.last_write_unix_nanos as u64,
            );
            put(offset_of!(MetricsBlockV1, best_bid), s.best_bid.to_bits());
            put(offset_of!(MetricsBlockV1, best_ask), s.best_ask.to_bits());
            for (i, v) in s.latency_hist.iter().enumerate() {
                put(offset_of!(MetricsBlockV1, latency_hist) + 8 * i, *v);
            }
        }

        /// Makes `seq` even again (release).
        pub(crate) fn end_write(&self) {
            let seq = self.word(offset_of!(MetricsBlockV1, seq));
            let s = u64::from_le(seq.load(Ordering::Relaxed));
            seq.store((s + 1).to_le(), Ordering::Release);
        }

        /// Unlinks the name now (like a writer's clean exit); the mapping stays.
        pub(crate) fn unlink(&mut self) {
            // SAFETY: valid C string.
            unsafe { libc::shm_unlink(self.name.as_ptr()) };
            self.unlink_on_drop = false;
        }
    }

    impl Drop for TestWriter {
        fn drop(&mut self) {
            // SAFETY: unmapping our own mapping once; unlinking by name.
            unsafe {
                if !self.base.is_null() {
                    libc::munmap(self.base.cast(), METRICS_BLOCK_SIZE);
                }
                if self.unlink_on_drop {
                    libc::shm_unlink(self.name.as_ptr());
                }
            }
        }
    }

    /// A snapshot whose every word is derived from `k`, so a torn read is detectable.
    pub(crate) fn snapshot_for(k: u64) -> MetricsSnapshot {
        let mut latency_hist = [0u64; LATENCY_BUCKETS];
        for (i, slot) in latency_hist.iter_mut().enumerate() {
            *slot = k.wrapping_mul(31).wrapping_add(i as u64);
        }
        MetricsSnapshot {
            seq: 0,
            ticks_processed: k,
            orders_matched: k.wrapping_mul(2),
            p50_latency_ns: k.wrapping_add(1),
            p99_latency_ns: k.wrapping_add(2),
            max_latency_ns: k.wrapping_add(3),
            last_write_tsc: k as i64,
            last_write_unix_nanos: 1_764_000_000_000_000_000 + k as i64,
            best_bid: k as f64,
            best_ask: k as f64 + 0.5,
            latency_hist,
        }
    }

    /// Asserts that `s` is internally consistent and returns its `k`.
    pub(crate) fn check_consistent(s: &MetricsSnapshot) -> u64 {
        let k = s.ticks_processed;
        let mut expected = snapshot_for(k);
        expected.seq = s.seq;
        assert_eq!(*s, expected, "torn snapshot");
        k
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::test_writer::*;
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use tokio::time::timeout;

    const WAIT: Duration = Duration::from_secs(10);

    #[test]
    fn rejects_invalid_names() {
        for bad in ["", "/", "no_slash", "/a/b", "/nul\0byte"] {
            assert!(
                matches!(ShmReader::open(bad), Err(ShmError::InvalidName(_))),
                "{bad:?}"
            );
        }
        let long = format!("/{}", "x".repeat(255));
        assert!(matches!(
            ShmReader::open(&long),
            Err(ShmError::InvalidName(_))
        ));
    }

    #[test]
    fn missing_segment_is_not_ready() {
        let err = ShmReader::open(&unique_name("missing")).unwrap_err();
        assert!(err.is_not_ready(), "{err}");
    }

    #[test]
    fn short_segment_is_not_ready() {
        let name = unique_name("short");
        let _writer = TestWriter::create_raw(&name, 100);
        let err = ShmReader::open(&name).unwrap_err();
        assert!(err.is_not_ready(), "{err}");
    }

    #[test]
    fn uninitialized_header_is_not_ready() {
        let name = unique_name("zero");
        let _writer = TestWriter::create_raw(&name, METRICS_BLOCK_SIZE);
        let err = ShmReader::open(&name).unwrap_err();
        assert!(err.is_not_ready(), "{err}");
    }

    #[test]
    fn incompatible_headers_are_refused() {
        let name = unique_name("badmagic");
        let writer = TestWriter::create_raw(&name, METRICS_BLOCK_SIZE);
        writer.init_header(0xDEAD_BEEF, METRICS_LAYOUT_VERSION, 384);
        let err = ShmReader::open(&name).unwrap_err();
        assert!(matches!(err, ShmError::BadMagic(0xDEAD_BEEF)), "{err}");
        assert!(err.is_incompatible());

        let name = unique_name("badversion");
        let writer = TestWriter::create_raw(&name, METRICS_BLOCK_SIZE);
        writer.init_header(METRICS_MAGIC, 2, 384);
        let err = ShmReader::open(&name).unwrap_err();
        assert!(matches!(err, ShmError::UnsupportedVersion(2)), "{err}");

        let name = unique_name("badsize");
        let writer = TestWriter::create_raw(&name, METRICS_BLOCK_SIZE);
        writer.init_header(METRICS_MAGIC, METRICS_LAYOUT_VERSION, 448);
        let err = ShmReader::open(&name).unwrap_err();
        assert!(matches!(err, ShmError::BadBlockSize(448)), "{err}");
        drop(writer);
    }

    #[test]
    fn reads_what_the_writer_published() {
        let name = unique_name("roundtrip");
        let writer = TestWriter::create(&name);
        let reader = ShmReader::open(&name).unwrap();
        assert_eq!(reader.name(), name);

        let initial = reader.snapshot().unwrap();
        assert_eq!(initial.seq, 0);
        assert_eq!(initial.ticks_processed, 0);

        let published = snapshot_for(41);
        writer.publish(&published);
        let got = reader.snapshot().unwrap();
        assert_eq!(got.seq, 2);
        assert_eq!(MetricsSnapshot { seq: 0, ..got }, published);

        let telemetry = HftTelemetry::from(got);
        assert_eq!(telemetry.seq, 2);
        assert_eq!(telemetry.ticks_processed, 41);
        assert_eq!(telemetry.best_ask, 41.5);
        assert_eq!(telemetry.latency_hist.len(), LATENCY_BUCKETS);
        assert_eq!(telemetry.latency_hist[31], published.latency_hist[31]);
    }

    #[test]
    fn writer_mid_publish_reports_busy() {
        let name = unique_name("busy");
        let writer = TestWriter::create(&name);
        let reader = ShmReader::open(&name).unwrap().with_max_spins(8);
        writer.begin_write();
        assert!(matches!(reader.snapshot(), Err(ShmError::Busy(8))));
        writer.store_payload(&snapshot_for(5));
        writer.end_write();
        assert_eq!(reader.snapshot().unwrap().ticks_processed, 5);
    }

    #[test]
    fn concurrent_writer_never_yields_a_torn_snapshot() {
        let name = unique_name("notear");
        let writer = Arc::new(TestWriter::create(&name));
        let reader = ShmReader::open(&name).unwrap().with_max_spins(1024);
        let done = Arc::new(AtomicBool::new(false));
        // Publish #1 up front so every stable state satisfies `seq == 2 * k`.
        writer.publish(&snapshot_for(1));

        let writer_thread = {
            let writer = Arc::clone(&writer);
            let done = Arc::clone(&done);
            std::thread::spawn(move || {
                let mut k = 2u64;
                while !done.load(Ordering::Relaxed) {
                    writer.publish(&snapshot_for(k));
                    k += 1;
                }
                k
            })
        };

        let deadline = Instant::now() + Duration::from_millis(500);
        let (mut ok, mut busy, mut last_k, mut last_seq) = (0u64, 0u64, 0u64, 0u64);
        while Instant::now() < deadline {
            match reader.snapshot() {
                Ok(s) => {
                    assert_eq!(s.seq % 2, 0, "odd seq returned");
                    let k = check_consistent(&s);
                    assert!(s.seq >= last_seq && k >= last_k, "went backwards");
                    // Publish #k leaves seq == 2k.
                    assert_eq!(s.seq, 2 * k);
                    (last_k, last_seq) = (k, s.seq);
                    ok += 1;
                }
                Err(ShmError::Busy(_)) => busy += 1,
                Err(err) => panic!("unexpected error: {err}"),
            }
        }
        done.store(true, Ordering::Relaxed);
        let published = writer_thread.join().unwrap();
        assert!(ok > 0, "no successful snapshot ({busy} busy)");
        assert!(published > 2, "writer never ran");
        assert!(last_k >= 1, "reader never observed a publish");
    }

    #[test]
    fn mapping_is_released_on_drop() {
        let name = unique_name("unmap");
        let _writer = TestWriter::create(&name);
        let maps_mention = |name: &str| {
            std::fs::read_to_string("/proc/self/maps")
                .map(|maps| maps.lines().filter(|l| l.contains(&name[1..])).count())
                .unwrap_or(0)
        };
        let before = maps_mention(&name);
        let reader = ShmReader::open(&name).unwrap();
        if std::path::Path::new("/proc/self/maps").exists() {
            assert_eq!(maps_mention(&name), before + 1);
            drop(reader);
            assert_eq!(maps_mention(&name), before);
        }
    }

    fn fast_config(name: &str) -> ShmConfig {
        ShmConfig {
            name: name.to_owned(),
            poll_interval: Duration::from_millis(10),
            stale_after: Duration::from_millis(200),
            reopen_interval: Duration::from_millis(20),
            max_spins: DEFAULT_MAX_SPINS,
        }
    }

    async fn wait_status(poller: &ShmPoller, pred: impl FnMut(&LinkStatus) -> bool) {
        let mut rx = poller.subscribe_status();
        timeout(WAIT, rx.wait_for(pred))
            .await
            .expect("timed out waiting for shm status")
            .expect("status channel closed");
    }

    async fn wait_telemetry(
        rx: &mut watch::Receiver<Option<HftTelemetry>>,
        ticks: u64,
    ) -> HftTelemetry {
        timeout(
            WAIT,
            rx.wait_for(|t| t.as_ref().is_some_and(|t| t.ticks_processed == ticks)),
        )
        .await
        .expect("telemetry never arrived")
        .expect("telemetry channel closed")
        .clone()
        .unwrap_or_default()
    }

    #[tokio::test]
    async fn poller_publishes_detects_staleness_and_reattaches() {
        let name = unique_name("poller");
        let poller = ShmPoller::spawn(fast_config(&name), None);
        // Nothing to read yet.
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(poller.status(), LinkStatus::Connecting);
        assert_eq!(poller.latest(), None);

        let mut writer = TestWriter::create(&name);
        writer.publish(&snapshot_for(7));
        let mut telemetry = poller.subscribe();
        let first = wait_telemetry(&mut telemetry, 7).await;
        assert_eq!(first.seq, 2);
        assert_eq!(first.latency_hist.len(), LATENCY_BUCKETS);
        wait_status(&poller, |s| *s == LinkStatus::Connected).await;

        // The writer stops publishing: stale, but the name still maps the same
        // segment, so the reader keeps it.
        wait_status(&poller, |s| *s == LinkStatus::Stale).await;
        writer.publish(&snapshot_for(8));
        wait_telemetry(&mut telemetry, 8).await;
        wait_status(&poller, |s| *s == LinkStatus::Connected).await;

        // The writer exits (unlink) and a new one re-creates the name: the
        // poller must re-open by name and read the new block.
        writer.unlink();
        let replacement = TestWriter::create(&name);
        replacement.publish(&snapshot_for(100));
        let fresh = wait_telemetry(&mut telemetry, 100).await;
        assert_eq!(fresh.seq, 2);
        wait_status(&poller, |s| *s == LinkStatus::Connected).await;
        drop(writer);

        poller.shutdown().await;
        assert_eq!(poller.status(), LinkStatus::Closed);
    }

    #[tokio::test]
    async fn poller_reopens_when_the_daemon_restarts() {
        let name = unique_name("restart");
        let mut config = fast_config(&name);
        // Long staleness timeout: only the daemon status can trigger the re-open.
        config.stale_after = Duration::from_secs(60);
        config.reopen_interval = Duration::from_secs(60);
        let (daemon_tx, daemon_rx) = watch::channel(DaemonStatus::Running { pid: 1, since: 0 });

        let mut old = TestWriter::create(&name);
        old.publish(&snapshot_for(1));
        let poller = ShmPoller::spawn(config, Some(daemon_rx));
        let mut telemetry = poller.subscribe();
        wait_telemetry(&mut telemetry, 1).await;

        // Old writer crashes without unlinking; the new one re-creates the name.
        old.unlink();
        let new = TestWriter::create(&name);
        new.publish(&snapshot_for(2));
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(poller.latest().map(|t| t.ticks_processed), Some(1));

        daemon_tx.send_replace(DaemonStatus::Running { pid: 2, since: 1 });
        wait_telemetry(&mut telemetry, 2).await;
        drop(old);
        poller.shutdown().await;
    }

    #[tokio::test]
    async fn poller_reports_incompatible_segments() {
        let name = unique_name("pollbad");
        let writer = TestWriter::create_raw(&name, METRICS_BLOCK_SIZE);
        writer.init_header(0x0123_4567_89AB_CDEF, METRICS_LAYOUT_VERSION, 384);
        let poller = ShmPoller::spawn(fast_config(&name), None);
        wait_status(
            &poller,
            |s| matches!(s, LinkStatus::Error { reason } if reason.contains("magic")),
        )
        .await;
        assert_eq!(poller.latest(), None);
        poller.shutdown().await;
    }
}
