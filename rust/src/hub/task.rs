//! Stoppable background tasks shared by the hub components.
//!
//! Every hub component (supervisor, loopback client, shm poller) runs as one
//! Tokio task that owns its resources and watches a stop flag. [`TaskHandle`]
//! raises the flag and joins the task; dropping the handle raises the flag too,
//! so a forgotten component still winds down (and its child process is
//! terminated) instead of running detached forever.

use std::future::Future;

use tokio::sync::{watch, Mutex};
use tokio::task::JoinHandle;

/// Owner side of a stoppable task.
pub(crate) struct TaskHandle {
    stop: watch::Sender<bool>,
    join: Mutex<Option<JoinHandle<()>>>,
}

impl TaskHandle {
    /// Spawns `body` on the current Tokio runtime, handing it the stop signal.
    ///
    /// # Panics
    /// Panics if called outside a Tokio runtime context.
    pub(crate) fn spawn<F, Fut>(body: F) -> Self
    where
        F: FnOnce(StopSignal) -> Fut,
        Fut: Future<Output = ()> + Send + 'static,
    {
        let (stop, rx) = watch::channel(false);
        let join = tokio::spawn(body(StopSignal(rx)));
        Self {
            stop,
            join: Mutex::new(Some(join)),
        }
    }

    /// Raises the stop flag and waits for the task to finish.
    ///
    /// Idempotent: concurrent and repeated calls all return once the task has
    /// exited.
    pub(crate) async fn stop(&self) {
        // Err only means the task already finished and dropped its receiver.
        let _ = self.stop.send(true);
        let mut join = self.join.lock().await;
        if let Some(handle) = join.take() {
            if let Err(err) = handle.await {
                if err.is_panic() {
                    tracing::error!("hub task panicked: {err}");
                }
            }
        }
    }
}

impl Drop for TaskHandle {
    fn drop(&mut self) {
        let _ = self.stop.send(true);
    }
}

/// Task side of a stoppable task: resolves once a stop was requested.
pub(crate) struct StopSignal(watch::Receiver<bool>);

impl StopSignal {
    /// Waits until a stop is requested (or the [`TaskHandle`] is gone).
    ///
    /// Cancel-safe, so it can sit in a `tokio::select!` branch.
    pub(crate) async fn wait(&mut self) {
        // An error means the handle was dropped, which also means "stop".
        let _ = self.0.wait_for(|stop| *stop).await;
    }

    /// Returns `true` if a stop was already requested.
    pub(crate) fn is_set(&self) -> bool {
        *self.0.borrow()
    }
}
