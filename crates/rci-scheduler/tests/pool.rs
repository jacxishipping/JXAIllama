use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use rci_scheduler::{PoolError, WorkerPool};

fn available_cores() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

#[test]
fn pool_executes_tasks_and_returns_results_in_order() {
    let pool = WorkerPool::new(4).unwrap();
    assert_eq!(pool.num_threads(), 4);
    let tasks: Vec<Box<dyn FnOnce() -> i32 + Send>> = (0..20)
        .map(|i| Box::new(move || i * i) as Box<dyn FnOnce() -> i32 + Send>)
        .collect();
    let results = pool.run_all(tasks).unwrap();
    let expected: Vec<i32> = (0..20).map(|i| i * i).collect();
    assert_eq!(results, expected);
}

#[test]
fn pool_runs_every_task_exactly_once() {
    let pool = WorkerPool::new(4).unwrap();
    let counter = Arc::new(AtomicUsize::new(0));
    let tasks: Vec<Box<dyn FnOnce() + Send>> = (0..50)
        .map(|_| {
            let counter = Arc::clone(&counter);
            Box::new(move || {
                counter.fetch_add(1, Ordering::SeqCst);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    pool.run_all(tasks).unwrap();
    assert_eq!(counter.load(Ordering::SeqCst), 50);
}

#[test]
fn pool_rejects_zero_threads() {
    assert!(matches!(WorkerPool::new(0), Err(PoolError::ZeroThreads)));
}

#[test]
fn pool_single_thread_works() {
    let pool = WorkerPool::new(1).unwrap();
    assert_eq!(pool.num_threads(), 1);
    let tasks: Vec<Box<dyn FnOnce() -> usize + Send>> = (0usize..8)
        .map(|i| Box::new(move || i + 1) as Box<dyn FnOnce() -> usize + Send>)
        .collect();
    assert_eq!(pool.run_all(tasks).unwrap(), vec![1, 2, 3, 4, 5, 6, 7, 8]);
}

#[test]
fn pool_empty_batch_returns_empty() {
    let pool = WorkerPool::new(2).unwrap();
    let empty: Vec<Box<dyn FnOnce() -> i32 + Send>> = Vec::new();
    assert_eq!(pool.run_all(empty).unwrap(), Vec::<i32>::new());
}

#[test]
fn pool_drop_joins_threads() {
    // A task that is still running when the pool is dropped must
    // finish before `drop` returns: workers drain the queue and
    // are joined. No timing assertion — the flag is set by the
    // task itself, so it is true exactly when the join happened.
    let done = Arc::new(AtomicBool::new(false));
    let pool = WorkerPool::new(2).unwrap();
    let done_in_task = Arc::clone(&done);
    let rx = pool
        .submit(Box::new(move || {
            thread::sleep(Duration::from_millis(50));
            done_in_task.store(true, Ordering::SeqCst);
            42
        }) as Box<dyn FnOnce() -> i32 + Send>)
        .unwrap();
    drop(pool);
    assert!(
        done.load(Ordering::SeqCst),
        "drop must join workers, so the queued task must have finished"
    );
    assert_eq!(rx.recv().unwrap(), Ok(42));
}

#[test]
fn pool_panicking_task_is_reported_and_pool_survives() {
    let pool = WorkerPool::new(2).unwrap();
    let tasks: Vec<Box<dyn FnOnce() -> i32 + Send>> = vec![
        Box::new(|| 1),
        Box::new(|| -> i32 { panic!("deliberate test panic") }),
        Box::new(|| 3),
    ];
    assert_eq!(pool.run_all(tasks).unwrap_err(), PoolError::TaskPanicked);
    // The pool is still usable after a task panic.
    let tasks: Vec<Box<dyn FnOnce() -> i32 + Send>> = vec![Box::new(|| 7), Box::new(|| 8)];
    assert_eq!(pool.run_all(tasks).unwrap(), vec![7, 8]);
}

#[test]
fn pool_submit_single_task() {
    let pool = WorkerPool::new(2).unwrap();
    let rx = pool
        .submit(Box::new(|| 42) as Box<dyn FnOnce() -> i32 + Send>)
        .unwrap();
    assert_eq!(rx.recv().unwrap(), Ok(42));
}

#[test]
fn pool_submit_reports_panicking_task() {
    let pool = WorkerPool::new(2).unwrap();
    let rx = pool
        .submit(Box::new(|| -> i32 { panic!("deliberate test panic") })
            as Box<dyn FnOnce() -> i32 + Send>)
        .unwrap();
    assert_eq!(rx.recv().unwrap(), Err(PoolError::TaskPanicked));
}

#[test]
fn pool_new_for_config_resolves_thread_count() {
    // None => all available cores, mirroring
    // EngineConfig::resolved_threads.
    let pool = WorkerPool::new_for_config(None, available_cores()).unwrap();
    assert_eq!(pool.num_threads(), available_cores());

    // An explicit value is used as-is.
    let pool = WorkerPool::new_for_config(Some(2), available_cores()).unwrap();
    assert_eq!(pool.num_threads(), 2);

    // Some(0) is clamped to 1, mirroring resolved_threads
    // (rejecting zero is EngineConfig::validate's job).
    let pool = WorkerPool::new_for_config(Some(0), available_cores()).unwrap();
    assert_eq!(pool.num_threads(), 1);

    // Zero available cores is clamped to 1.
    let pool = WorkerPool::new_for_config(None, 0).unwrap();
    assert_eq!(pool.num_threads(), 1);
}

#[test]
fn pool_tasks_can_share_results_across_threads() {
    // Sanity: tasks may coordinate through shared state (the pool
    // owns parallelism; tasks themselves stay single-threaded).
    let pool = WorkerPool::new(4).unwrap();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let tasks: Vec<Box<dyn FnOnce() + Send>> = (0..10)
        .map(|i| {
            let seen = Arc::clone(&seen);
            Box::new(move || {
                seen.lock().unwrap().push(i);
            }) as Box<dyn FnOnce() + Send>
        })
        .collect();
    pool.run_all(tasks).unwrap();
    let mut seen = seen.lock().unwrap().clone();
    seen.sort_unstable();
    assert_eq!(seen, (0..10).collect::<Vec<_>>());
}
