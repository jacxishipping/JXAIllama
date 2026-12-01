//! Bounded worker pool for `rci-scheduler`.
//!
//! The pool owns parallelism for the engine: a fixed set of worker
//! threads pulls jobs from a [`crossbeam_channel`] queue. Kernels run
//! single-threaded in M1, so there is no nested oversubscription —
//! the pool is the only source of threads.
//!
//! Queue depth is unbounded in M1: jobs are accepted as fast as the
//! caller submits them. Bounded-queue admission control is M6 work.
//! Thread affinity / NUMA placement is also out of scope for M1
//! (M6); workers are plain OS threads with no affinity set.
//!
//! Shutdown: dropping the pool closes the job channel, so workers
//! drain the jobs already queued and then exit; [`WorkerPool::drop`]
//! joins every worker thread, so a dropped pool never leaks a
//! thread. [`WorkerPool`] is `Send` but not `Sync` (it owns
//! [`std::thread::JoinHandle`]s); call [`WorkerPool::run_all`] from
//! one thread, or share the pool behind a lock.
//!
//! Panicking tasks: a task panic is caught on the worker thread and
//! reported as [`PoolError::TaskPanicked`]; it never kills a worker,
//! never hangs [`WorkerPool::run_all`], and the pool stays usable
//! afterwards. The panic payload (and its message) is deliberately
//! not propagated — the scheduler has no logging sink in M1 — so a
//! caller that needs the panic message should catch it inside the
//! task itself and return it as a value. No `resume_unwind` is used
//! anywhere in this module.

use std::error::Error;
use std::fmt;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::thread::{self, JoinHandle};

use crossbeam_channel::{Receiver, Sender, unbounded};

/// A unit of work for the pool. Every job is a closure that reports
/// its own outcome; the wrapper closures built by [`WorkerPool`]
/// catch task panics, so a job itself never unwinds out of the
/// worker loop.
type Job = Box<dyn FnOnce() + Send + 'static>;

/// Errors from the worker pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PoolError {
    /// The requested thread count was zero. Use
    /// [`WorkerPool::new_for_config`] to resolve an
    /// `Option<usize>` thread count (including `None` meaning
    /// "all available cores") instead of passing a raw count.
    ZeroThreads,
    /// Spawning a worker thread failed (OS resource exhaustion).
    SpawnFailed,
    /// A task panicked on its worker thread. [`WorkerPool::run_all`]
    /// still waits for every other task in the batch to finish
    /// before returning this error, and the pool remains usable.
    TaskPanicked,
    /// The pool was shut down while work was in flight. This
    /// cannot happen through the public API — [`WorkerPool::run_all`]
    /// and [`WorkerPool::submit`] borrow the pool, so `Drop`
    /// cannot run concurrently — but the error exists so a
    /// disconnected channel is reported instead of panicking.
    Shutdown,
}

impl fmt::Display for PoolError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroThreads => write!(f, "worker pool thread count must be at least 1"),
            Self::SpawnFailed => write!(f, "failed to spawn a worker thread"),
            Self::TaskPanicked => write!(f, "a pooled task panicked on its worker thread"),
            Self::Shutdown => write!(f, "worker pool shut down while work was in flight"),
        }
    }
}

impl Error for PoolError {}

/// Fixed-size pool of worker threads.
///
/// Construct with [`WorkerPool::new`] for an explicit thread count,
/// or [`WorkerPool::new_for_config`] to resolve an
/// `EngineConfig`-style `Option<usize>` thread count against the
/// available cores (mirroring `EngineConfig::resolved_threads`;
/// this crate deliberately has no `rci-core` dependency, so the
/// resolution is re-implemented here and kept in sync by test).
///
/// # Example
///
/// ```
/// use rci_scheduler::WorkerPool;
///
/// let pool = WorkerPool::new(2).unwrap();
/// let squares = pool
///     .run_all((0..4).map(|i| Box::new(move || i * i) as Box<dyn FnOnce() -> i32 + Send>).collect())
///     .unwrap();
/// assert_eq!(squares, vec![0, 1, 4, 9]);
/// ```
pub struct WorkerPool {
    sender: Option<Sender<Job>>,
    workers: Vec<JoinHandle<()>>,
    num_threads: usize,
}

impl WorkerPool {
    /// Create a pool with exactly `num_threads` workers.
    ///
    /// # Errors
    ///
    /// [`PoolError::ZeroThreads`] when `num_threads` is 0,
    /// [`PoolError::SpawnFailed`] when the OS refuses to spawn a
    /// worker thread.
    pub fn new(num_threads: usize) -> Result<Self, PoolError> {
        if num_threads == 0 {
            return Err(PoolError::ZeroThreads);
        }
        let (sender, receiver) = unbounded::<Job>();
        let mut workers = Vec::with_capacity(num_threads);
        for index in 0..num_threads {
            let worker_rx = receiver.clone();
            match thread::Builder::new()
                .name(format!("rci-worker-{index}"))
                .spawn(move || worker_loop(worker_rx))
            {
                Ok(handle) => workers.push(handle),
                Err(_) => {
                    // Tear down the workers already spawned before
                    // reporting the failure: closing the channel
                    // lets them drain and exit, then join them.
                    drop(sender);
                    drop(receiver);
                    for worker in workers {
                        let _ = worker.join();
                    }
                    return Err(PoolError::SpawnFailed);
                }
            }
        }
        // The pool's own receiver clone is dropped: workers hold
        // the remaining clones, so the channel closes exactly when
        // the pool's sender is dropped in `Drop`.
        drop(receiver);
        Ok(Self {
            sender: Some(sender),
            workers,
            num_threads,
        })
    }

    /// Create a pool from an `EngineConfig`-style thread count.
    ///
    /// Mirrors `EngineConfig::resolved_threads`: `None` means
    /// "all available cores" (`available_cores`), an explicit
    /// value is used as-is. The result is always at least 1, so
    /// `Some(0)` is clamped to 1 here — rejecting zero is
    /// `EngineConfig::validate`'s job, not the pool's.
    ///
    /// # Errors
    ///
    /// [`PoolError::SpawnFailed`] when the OS refuses to spawn a
    /// worker thread. This constructor never returns
    /// [`PoolError::ZeroThreads`]: the resolved count is clamped
    /// to at least 1.
    pub fn new_for_config(
        num_threads: Option<usize>,
        available_cores: usize,
    ) -> Result<Self, PoolError> {
        let resolved = match num_threads {
            Some(n) => n.max(1),
            None => available_cores.max(1),
        };
        Self::new(resolved)
    }

    /// The number of worker threads in this pool.
    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Run all `tasks` on the pool and return their results in
    /// submission order, regardless of the order workers finish
    /// them in.
    ///
    /// Every task runs to completion, even if another task in the
    /// batch panics. An empty task list returns an empty `Ok`.
    ///
    /// # Errors
    ///
    /// [`PoolError::TaskPanicked`] if any task panicked (the
    /// successful results of that batch are discarded with the
    /// error; run the batch again if they are needed),
    /// [`PoolError::Shutdown`] if the pool shut down mid-batch.
    pub fn run_all<T: Send + 'static>(
        &self,
        tasks: Vec<Box<dyn FnOnce() -> T + Send>>,
    ) -> Result<Vec<T>, PoolError> {
        let count = tasks.len();
        if count == 0 {
            return Ok(Vec::new());
        }
        let sender = self.sender.as_ref().ok_or(PoolError::Shutdown)?;
        let (result_tx, result_rx) = unbounded::<(usize, Result<T, PoolError>)>();
        for (index, task) in tasks.into_iter().enumerate() {
            let tx = result_tx.clone();
            let job = Box::new(move || {
                let outcome = match catch_unwind(AssertUnwindSafe(task)) {
                    Ok(value) => Ok(value),
                    Err(_) => Err(PoolError::TaskPanicked),
                };
                // The receiver lives for the whole `run_all` call,
                // so a failed send cannot happen here; ignore it
                // rather than panicking inside a worker.
                let _ = tx.send((index, outcome));
            });
            sender.send(job).map_err(|_| PoolError::Shutdown)?;
        }
        drop(result_tx);
        let mut slots: Vec<Option<Result<T, PoolError>>> = (0..count).map(|_| None).collect();
        for _ in 0..count {
            let (index, outcome) = result_rx.recv().map_err(|_| PoolError::Shutdown)?;
            slots[index] = Some(outcome);
        }
        let mut results = Vec::with_capacity(count);
        for slot in slots {
            match slot {
                Some(Ok(value)) => results.push(value),
                Some(Err(err)) => return Err(err),
                None => return Err(PoolError::Shutdown),
            }
        }
        Ok(results)
    }

    /// Submit a single task and return a receiver for its result.
    /// The receiver yields `Ok(value)` on success or
    /// `Err(PoolError::TaskPanicked)` if the task panicked. If the
    /// pool is dropped before the task runs, the task still runs
    /// (workers drain the queue on shutdown) and the result is
    /// delivered; if the receiver is dropped first, the result is
    /// discarded.
    ///
    /// # Errors
    ///
    /// [`PoolError::Shutdown`] if the pool was already shut down.
    pub fn submit<T: Send + 'static>(
        &self,
        task: Box<dyn FnOnce() -> T + Send>,
    ) -> Result<Receiver<Result<T, PoolError>>, PoolError> {
        let sender = self.sender.as_ref().ok_or(PoolError::Shutdown)?;
        let (tx, rx) = unbounded::<Result<T, PoolError>>();
        let job = Box::new(move || {
            let outcome = match catch_unwind(AssertUnwindSafe(task)) {
                Ok(value) => Ok(value),
                Err(_) => Err(PoolError::TaskPanicked),
            };
            let _ = tx.send(outcome);
        });
        sender.send(job).map_err(|_| PoolError::Shutdown)?;
        Ok(rx)
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        // Closing the channel lets workers drain the jobs already
        // queued and then exit their receive loop; joining waits
        // for them, so no thread outlives the pool. A worker never
        // panics — jobs catch their own panics and the worker loop
        // catches anything else — so a failed join is unexpected
        // and is ignored rather than panicking during drop.
        self.sender.take();
        for worker in self.workers.drain(..) {
            let _ = worker.join();
        }
    }
}

/// Worker main loop: run jobs until the job channel closes.
/// The backstop `catch_unwind` guarantees a worker thread never
/// dies from a job panic — the job wrappers already report panics
/// as `PoolError::TaskPanicked`, so this only guards against a
/// panic outside a wrapper.
fn worker_loop(receiver: Receiver<Job>) {
    while let Ok(job) = receiver.recv() {
        let _ = catch_unwind(AssertUnwindSafe(job));
    }
}
