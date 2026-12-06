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

/// The CPU the calling thread is currently running on. Used to
/// prove a pinned worker really is confined to its core.
fn current_cpu() -> i32 {
    // SAFETY: `sched_getcpu` takes no arguments and only reads the
    // calling thread's state.
    unsafe { libc::sched_getcpu() }
}

/// Tasks that report the CPU they ran on. With enough tasks, every
/// worker in the pool pulls some work, so the observed set of CPUs
/// is the set of cores the pool actually runs on.
fn run_cpu_tasks(pool: &WorkerPool, count: usize) -> Vec<i32> {
    let tasks: Vec<Box<dyn FnOnce() -> i32 + Send>> = (0..count)
        .map(|_| Box::new(current_cpu) as Box<dyn FnOnce() -> i32 + Send>)
        .collect();
    pool.run_all(tasks).unwrap()
}

#[test]
fn pool_with_affinity_pins_workers_to_cores() {
    // Pin to the first two online cores (or just core 0 on a
    // single-core host). A pinned thread cannot run anywhere else,
    // so every observed CPU must be in the pinned set.
    let cores: Vec<usize> = (0..available_cores().min(2)).collect();
    let pool = WorkerPool::with_affinity(cores.len(), &cores).unwrap();
    assert_eq!(pool.affinity(), Some(cores.as_slice()));
    let observed = run_cpu_tasks(&pool, 200);
    assert!(
        observed.iter().all(|&cpu| cores.contains(&(cpu as usize))),
        "a task ran outside the pinned cores {cores:?}: {observed:?}"
    );

    // Exact per-core coverage needs both workers to run, which a
    // flood of tiny tasks does not guarantee (one worker can drain
    // the queue). Two slow tasks submitted back-to-back do: the
    // first occupies one worker, so the second must run on the
    // other, and each reports its worker's pinned core.
    let mut receivers = Vec::new();
    for _ in 0..cores.len() {
        let rx = pool
            .submit(Box::new(|| {
                thread::sleep(Duration::from_millis(100));
                current_cpu()
            }) as Box<dyn FnOnce() -> i32 + Send>)
            .unwrap();
        receivers.push(rx);
    }
    let mut cpus: Vec<i32> = receivers
        .into_iter()
        .map(|rx| rx.recv().unwrap().unwrap())
        .collect();
    cpus.sort_unstable();
    let expected: Vec<i32> = cores.iter().map(|&c| c as i32).collect();
    assert_eq!(cpus, expected);
}

#[test]
fn pool_with_affinity_rejects_empty_cores() {
    assert!(matches!(
        WorkerPool::with_affinity(2, &[]),
        Err(PoolError::InvalidAffinity)
    ));
}

#[test]
fn pool_with_affinity_rejects_core_above_cpu_set_size() {
    // Far above CPU_SETSIZE (1024 on Linux): rejected before any
    // thread is spawned, so `CPU_SET` never sees it.
    assert!(matches!(
        WorkerPool::with_affinity(2, &[1_000_000]),
        Err(PoolError::AffinityFailed)
    ));
}

#[test]
fn pool_with_affinity_rejects_zero_threads() {
    assert!(matches!(
        WorkerPool::with_affinity(0, &[0]),
        Err(PoolError::ZeroThreads)
    ));
}

#[test]
fn pool_affinity_accessor_reports_pinned_cores() {
    let unpinned = WorkerPool::new(2).unwrap();
    assert_eq!(unpinned.affinity(), None);
    let pinned = WorkerPool::with_affinity(2, &[0, 1]).unwrap();
    assert_eq!(pinned.affinity(), Some([0, 1].as_slice()));
}

#[test]
fn pool_with_numa_node_binds_to_node_cpus() {
    use rci_hardware::NumaNode;

    let node = NumaNode {
        id: 0,
        cpus: vec![0, 1],
        total_memory_bytes: None,
    };
    let pool = WorkerPool::with_numa_node(2, &node).unwrap();
    assert_eq!(pool.affinity(), Some([0, 1].as_slice()));
    let observed = run_cpu_tasks(&pool, 200);
    assert!(observed.iter().all(|&cpu| cpu == 0 || cpu == 1));

    let empty = NumaNode {
        id: 1,
        cpus: vec![],
        total_memory_bytes: None,
    };
    assert!(matches!(
        WorkerPool::with_numa_node(2, &empty),
        Err(PoolError::InvalidAffinity)
    ));
}

#[test]
fn pool_with_numa_node_uses_real_topology() {
    // On this VM there is exactly one node covering all online
    // CPUs, so the policy is "single node, no placement": the pool
    // pins to that node's cores and every task runs on them.
    let hardware = rci_hardware::discover();
    assert!(!hardware.numa_nodes.is_empty());
    let node = &hardware.numa_nodes[0];
    assert!(!node.cpus.is_empty());
    let pool = WorkerPool::with_numa_node(2, node).unwrap();
    let expected: Vec<usize> = node.cpus.iter().map(|&cpu| cpu as usize).collect();
    assert_eq!(pool.affinity(), Some(expected.as_slice()));
    let observed = run_cpu_tasks(&pool, 200);
    assert!(
        observed
            .iter()
            .all(|&cpu| node.cpus.contains(&(cpu as u32))),
        "a task ran outside node {}'s cores",
        node.id
    );
}
