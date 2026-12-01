use rci_memory::{MemoryError, MemoryPlanner, PlannedAllocation, PlannerError};

fn alloc(
    name: &str,
    size: usize,
    alignment: usize,
    first_use: usize,
    last_use: usize,
) -> PlannedAllocation {
    PlannedAllocation::new(name, size, alignment, first_use, last_use)
}

#[test]
fn reuse_reduces_peak_below_the_naive_sum() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    let allocations = vec![alloc("a", 100, 1, 0, 1), alloc("b", 100, 1, 2, 3)];
    let plan = planner.plan(&allocations, 4).unwrap();
    // b is live only after a is dead, so it reuses a's range.
    assert_eq!(plan.range("a").unwrap(), plan.range("b").unwrap());
    assert_eq!(plan.range("a").unwrap(), &(0..100));
    assert_eq!(plan.peak_bytes(), 100);
    assert!(plan.peak_bytes() < 200);
    assert_eq!(plan.capacity(), 1000);
}

#[test]
fn overlapping_live_tensors_get_disjoint_ranges() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    let allocations = vec![
        alloc("a", 64, 1, 0, 2),
        alloc("b", 64, 1, 1, 3),
        alloc("c", 64, 1, 3, 3),
    ];
    let plan = planner.plan(&allocations, 4).unwrap();
    let a = plan.range("a").unwrap();
    let b = plan.range("b").unwrap();
    let c = plan.range("c").unwrap();
    // a and b are live together at step 1 and 2: disjoint.
    assert!(a.end <= b.start || b.end <= a.start);
    // b and c are live together at step 3: disjoint.
    assert!(b.end <= c.start || c.end <= b.start);
    // a is dead by step 3, so c may reuse a's range.
    assert_eq!(c, a);
    assert_eq!(plan.peak_bytes(), 128);
}

#[test]
fn touching_lifetimes_do_not_share() {
    // last_use == first_use means both are live at that step,
    // so the ranges must not be shared.
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    let allocations = vec![alloc("a", 32, 1, 0, 1), alloc("b", 32, 1, 1, 2)];
    let plan = planner.plan(&allocations, 3).unwrap();
    assert_ne!(plan.range("a").unwrap(), plan.range("b").unwrap());
    assert_eq!(plan.peak_bytes(), 64);
}

#[test]
fn invalid_lifetime_is_an_error() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    let allocations = vec![alloc("a", 32, 1, 3, 1)];
    let err = planner.plan(&allocations, 4).unwrap_err();
    assert!(matches!(err, PlannerError::InvalidLifetime { .. }));
    assert!(err.to_string().contains('a'));
}

#[test]
fn use_step_out_of_range_is_an_error() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    // last_use == num_steps is one past the last valid step.
    let err = planner.plan(&[alloc("a", 32, 1, 0, 4)], 4).unwrap_err();
    assert!(matches!(err, PlannerError::StepOutOfRange { .. }));
    let err = planner.plan(&[alloc("a", 32, 1, 4, 4)], 4).unwrap_err();
    assert!(matches!(err, PlannerError::StepOutOfRange { .. }));
}

#[test]
fn duplicate_allocation_name_is_an_error() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    let err = planner
        .plan(&[alloc("a", 32, 1, 0, 0), alloc("a", 32, 1, 1, 1)], 2)
        .unwrap_err();
    assert!(matches!(err, PlannerError::DuplicateAllocation { .. }));
}

#[test]
fn over_capacity_is_workspace_exhausted() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    // Two simultaneously live 600-byte allocations need 1200.
    let err = planner
        .plan(&[alloc("a", 600, 1, 0, 1), alloc("b", 600, 1, 0, 1)], 2)
        .unwrap_err();
    assert!(matches!(
        err,
        PlannerError::Memory(MemoryError::WorkspaceExhausted { .. })
    ));
    // A single allocation larger than the capacity also fails.
    let err = planner.plan(&[alloc("a", 1001, 1, 0, 0)], 1).unwrap_err();
    assert!(matches!(
        err,
        PlannerError::Memory(MemoryError::WorkspaceExhausted { .. })
    ));
    // But exactly the capacity fits.
    let plan = planner.plan(&[alloc("a", 1000, 1, 0, 0)], 1).unwrap();
    assert_eq!(plan.peak_bytes(), 1000);
}

#[test]
fn alignment_is_respected_and_checked() {
    let planner = MemoryPlanner::new(1024, 64).unwrap();
    let allocations = vec![
        alloc("a", 10, 64, 0, 0),
        alloc("b", 10, 64, 0, 0),
        alloc("c", 10, 16, 0, 0),
    ];
    let plan = planner.plan(&allocations, 1).unwrap();
    // Each range starts at a multiple of its own alignment.
    assert_eq!(plan.range("a").unwrap().start % 64, 0);
    assert_eq!(plan.range("b").unwrap().start % 64, 0);
    assert_eq!(plan.range("c").unwrap().start % 16, 0);
    // Alignment above the workspace alignment is rejected.
    let err = planner.plan(&[alloc("a", 10, 128, 0, 0)], 1).unwrap_err();
    assert!(matches!(
        err,
        PlannerError::Memory(MemoryError::InvalidAlignment(128))
    ));
    // A non-power-of-two alignment is rejected.
    let err = planner.plan(&[alloc("a", 10, 3, 0, 0)], 1).unwrap_err();
    assert!(matches!(
        err,
        PlannerError::Memory(MemoryError::InvalidAlignment(3))
    ));
    // A bad planner alignment is rejected at construction.
    assert!(matches!(
        MemoryPlanner::new(1024, 3),
        Err(MemoryError::InvalidAlignment(3))
    ));
}

#[test]
fn planning_is_deterministic_regardless_of_input_order() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    let forward = vec![
        alloc("a", 100, 1, 0, 1),
        alloc("b", 50, 1, 0, 0),
        alloc("c", 100, 1, 2, 3),
    ];
    let backward = vec![
        alloc("c", 100, 1, 2, 3),
        alloc("b", 50, 1, 0, 0),
        alloc("a", 100, 1, 0, 1),
    ];
    let first = planner.plan(&forward, 4).unwrap();
    let second = planner.plan(&forward, 4).unwrap();
    let shuffled = planner.plan(&backward, 4).unwrap();
    assert_eq!(first.ranges(), second.ranges());
    assert_eq!(first.ranges(), shuffled.ranges());
    assert_eq!(first.peak_bytes(), shuffled.peak_bytes());
}

#[test]
fn empty_and_zero_size_plans() {
    let planner = MemoryPlanner::new(1000, 1).unwrap();
    let plan = planner.plan(&[], 0).unwrap();
    assert_eq!(plan.peak_bytes(), 0);
    assert!(plan.ranges().is_empty());
    let plan = planner.plan(&[alloc("z", 0, 1, 0, 0)], 1).unwrap();
    assert_eq!(plan.range("z").unwrap(), &(0..0));
    assert_eq!(plan.peak_bytes(), 0);
}
