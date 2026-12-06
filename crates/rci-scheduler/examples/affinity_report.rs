//! Report NUMA topology and verify worker pinning end to end:
//! read the nodes with `rci_hardware::discover`, build a pool
//! pinned to node 0's cores, and print the CPU each task ran on.
//! On a single-node host this prints one node and pins to its
//! cores — "single node, no placement" — which is the honest
//! outcome there, not a failure.

use std::collections::BTreeSet;

use rci_hardware::discover;
use rci_scheduler::WorkerPool;

fn main() {
    let hardware = discover();
    println!("NUMA nodes: {}", hardware.numa_nodes.len());
    for node in &hardware.numa_nodes {
        println!(
            "node {}: cpus {:?} memory {:?}",
            node.id, node.cpus, node.total_memory_bytes
        );
    }
    let Some(node) = hardware.numa_nodes.first() else {
        println!("no NUMA nodes reported; skipping placement");
        return;
    };
    if node.cpus.is_empty() {
        println!("node {} reports no CPUs; skipping placement", node.id);
        return;
    }
    let pool = WorkerPool::with_numa_node(2, node).expect("pin workers to node 0");
    println!("pinned to cores {:?}", pool.affinity().unwrap_or(&[]));
    let tasks: Vec<Box<dyn FnOnce() -> i32 + Send>> = (0..16)
        .map(|_| Box::new(|| unsafe { libc::sched_getcpu() }) as Box<dyn FnOnce() -> i32 + Send>)
        .collect();
    let cpus = pool.run_all(tasks).expect("run tasks");
    let observed: BTreeSet<i32> = cpus.iter().copied().collect();
    println!("tasks ran on CPUs: {cpus:?}");
    println!("observed CPUs: {observed:?}");
    assert!(
        observed
            .iter()
            .all(|&cpu| node.cpus.contains(&(cpu as u32))),
        "a task ran outside node {}'s cores",
        node.id
    );
    println!(
        "placement verified: every task ran on node {}'s cores",
        node.id
    );
}
