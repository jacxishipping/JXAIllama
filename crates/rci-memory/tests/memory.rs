use rci_memory::{
    AlignedBuffer, Arena, KvBlockPool, MappedFile, MemoryError, MemoryMetrics, MemorySnapshot,
    Workspace, check_admission, estimate, system_available_bytes,
};
use std::io::Write as _;

#[test]
fn aligned_buffer_alignment_and_zero_fill() {
    for alignment in [1, 2, 16, 64, 256, 4096] {
        let buffer = AlignedBuffer::new(100, alignment).unwrap();
        assert_eq!(buffer.address() % alignment, 0);
        assert_eq!(buffer.len(), 100);
        assert!(buffer.as_slice().iter().all(|&b| b == 0));
    }
    let empty = AlignedBuffer::new(0, 64).unwrap();
    assert!(empty.is_empty());
    assert_eq!(empty.as_slice().len(), 0);
    assert!(matches!(
        AlignedBuffer::new(10, 0),
        Err(MemoryError::InvalidAlignment(0))
    ));
    assert!(matches!(
        AlignedBuffer::new(10, 3),
        Err(MemoryError::InvalidAlignment(3))
    ));
    assert!(matches!(
        AlignedBuffer::new(10, 8192),
        Err(MemoryError::InvalidAlignment(8192))
    ));
}

#[test]
fn workspace_alloc_alignment_bounds_and_reset() {
    let mut ws = Workspace::new(1024, 64).unwrap();
    assert_eq!(ws.capacity(), 1024);
    let a = ws.alloc(10, 1).unwrap();
    assert_eq!(a, 0..10);
    let b = ws.alloc(10, 64).unwrap();
    assert_eq!(b.start % 64, 0);
    assert!(b.start >= 10);
    // Returned slices are aligned in absolute terms.
    let base = ws.slice(b.clone()).unwrap().as_ptr() as usize;
    assert_eq!(base % 64, 0);
    ws.slice_mut(a.clone()).unwrap().fill(7);
    assert!(ws.slice(a).unwrap().iter().all(|&v| v == 7));
    assert_eq!(ws.used(), b.end);
    assert_eq!(ws.peak_used(), b.end);
    assert_eq!(ws.remaining(), 1024 - b.end);
    // Out of bounds and unallocated ranges fail.
    assert!(ws.slice(900..1024).is_err());
    assert!(ws.slice(0..2000).is_err());
    // Exhaustion is a controlled error.
    assert!(matches!(
        ws.alloc(10_000, 1),
        Err(MemoryError::WorkspaceExhausted { .. })
    ));
    // Alignment above the workspace alignment is rejected.
    assert!(matches!(
        ws.alloc(1, 128),
        Err(MemoryError::InvalidAlignment(128))
    ));
    ws.reset();
    assert_eq!(ws.used(), 0);
    assert_eq!(ws.peak_used(), b.end);
    let c = ws.alloc(1024, 1).unwrap();
    assert_eq!(c, 0..1024);
    assert!(ws.alloc(1, 1).is_err());
}

#[test]
fn arena_allocations_survive_growth() {
    let mut arena = Arena::new(64).unwrap();
    let mut handles = Vec::new();
    for i in 0..100_u8 {
        let handle = arena.alloc(100, 16).unwrap();
        arena.get_mut(handle).unwrap().fill(i);
        handles.push((handle, i));
    }
    assert!(arena.chunk_count() >= 1);
    assert_eq!(arena.allocated_bytes(), 100 * 100);
    for (handle, value) in handles {
        assert!(arena.get(handle).unwrap().iter().all(|&v| v == value));
    }
    // A large allocation gets a dedicated chunk.
    let big = arena.alloc(20 * 1024 * 1024, 64).unwrap();
    assert_eq!(big.len, 20 * 1024 * 1024);
    assert_eq!(arena.get(big).unwrap().len(), 20 * 1024 * 1024);
    // A foreign handle returns None.
    let foreign = rci_memory::ArenaHandle {
        chunk: 999,
        offset: 0,
        len: 1,
    };
    assert!(arena.get(foreign).is_none());
    assert!(matches!(
        Arena::new(3),
        Err(MemoryError::InvalidAlignment(3))
    ));
}

#[test]
fn mmap_reads_match_file_bytes() {
    let mut file = tempfile::NamedTempFile::new().unwrap();
    let bytes: Vec<u8> = (0..=255_u8).cycle().take(100_000).collect();
    file.write_all(&bytes).unwrap();
    file.flush().unwrap();
    let mapped = MappedFile::open(file.path()).unwrap();
    assert_eq!(mapped.len(), 100_000);
    assert_eq!(mapped.as_bytes(), bytes.as_slice());
    assert_eq!(mapped.slice(10..20).unwrap(), &bytes[10..20]);
    assert_eq!(mapped.slice(0..0).unwrap(), &[] as &[u8]);
    assert!(matches!(
        mapped.slice(99_999..100_001),
        Err(MemoryError::OutOfBounds { .. })
    ));
    let (reversed_start, reversed_end) = (20_usize, 10_usize);
    assert!(mapped.slice(reversed_start..reversed_end).is_err());
    mapped.preload().unwrap();
    let preloaded = MappedFile::open_with_preload(file.path(), true).unwrap();
    assert_eq!(preloaded.as_bytes(), bytes.as_slice());

    // Empty file maps to an empty slice.
    let empty = tempfile::NamedTempFile::new().unwrap();
    let mapped_empty = MappedFile::open(empty.path()).unwrap();
    assert!(mapped_empty.is_empty());
    assert_eq!(mapped_empty.as_bytes(), &[] as &[u8]);

    // Missing file is a controlled error.
    assert!(matches!(
        MappedFile::open(std::path::Path::new("/nonexistent/rci-test-file")),
        Err(MemoryError::Io(_))
    ));
}

#[test]
fn admission_estimates() {
    let fits = estimate(100, 100, Some(1_000_000_000));
    assert!(fits.fits);
    assert!(fits.required_bytes > 200); // overhead is included
    assert_eq!(
        fits.margin_bytes,
        Some(1_000_000_000 - fits.required_bytes as i128)
    );
    let too_big = estimate(u64::MAX / 2, u64::MAX / 2, Some(1000));
    assert!(!too_big.fits);
    assert!(too_big.margin_bytes.unwrap() < 0);
    let unknown = estimate(100, 100, None);
    assert!(!unknown.fits);
    assert_eq!(unknown.margin_bytes, None);
    // On Linux the system figure is available.
    assert!(system_available_bytes().is_some());
    // A tiny model fits on this machine; a huge one does not.
    assert!(check_admission(1024, 1024).is_ok());
    assert!(matches!(
        check_admission(u64::MAX / 2, u64::MAX / 2),
        Err(MemoryError::InsufficientMemory { .. })
    ));
}

#[test]
fn metrics_snapshot() {
    let mut metrics = MemoryMetrics::new();
    metrics.add_mapped(4096);
    metrics.record_workspace(1024, 512);
    metrics.record_arena(65536, 1000);
    let snap = metrics.snapshot();
    assert_eq!(snap.mapped_bytes, 4096);
    assert_eq!(snap.workspace_capacity, 1024);
    assert_eq!(snap.workspace_peak_used, 512);
    assert_eq!(snap.arena_bytes, 65536);
    assert_eq!(snap.arena_allocated, 1000);
    metrics.remove_mapped(4096);
    assert_eq!(metrics.snapshot().mapped_bytes, 0);
}

// ---------------------------------------------------------------- KvBlockPool (M6 Slice 1)

#[test]
fn kv_block_pool_allocate_free_reuse() {
    let mut pool = KvBlockPool::new(32, 4).unwrap();
    assert_eq!(pool.block_floats(), 32);
    assert_eq!(pool.capacity(), 4);
    assert_eq!(pool.allocated(), 0);
    assert_eq!(pool.free_count(), 4);
    assert_eq!(pool.peak(), 0);

    let a = pool.allocate().unwrap();
    let b = pool.allocate().unwrap();
    let c = pool.allocate().unwrap();
    assert_ne!(a, b);
    assert_ne!(b, c);
    assert_ne!(a, c);
    assert_eq!(pool.allocated(), 3);
    assert_eq!(pool.peak(), 3);
    assert_eq!(pool.free_count(), 1);

    // Write through one block, free it, re-allocate: the
    // freed id comes back, zeroed.
    pool.block_mut(b).unwrap().fill(7.0);
    assert_eq!(pool.block(b).unwrap()[0], 7.0);
    pool.free(b).unwrap();
    assert_eq!(pool.allocated(), 2);
    assert_eq!(pool.block(b), None); // freed: not readable
    let d = pool.allocate().unwrap();
    assert_eq!(d, b);
    assert_eq!(pool.block(d).unwrap()[0], 0.0);
    assert_eq!(pool.allocated(), 3);
    assert_eq!(pool.peak(), 3);
    let _ = (a, c);
}

#[test]
fn kv_block_pool_exhaustion_is_controlled() {
    let mut pool = KvBlockPool::new(8, 2).unwrap();
    let _a = pool.allocate().unwrap();
    let b = pool.allocate().unwrap();
    let err = pool.allocate();
    assert!(err.is_err(), "third allocate past capacity must fail");
    assert!(matches!(
        err,
        Err(MemoryError::BlockPoolExhausted { capacity: 2 })
    ));
    assert_eq!(pool.allocated(), 2);
    // Freeing one block makes room again.
    pool.free(b).unwrap();
    assert!(pool.allocate().is_ok());
}

#[test]
fn kv_block_pool_rejects_bad_ids_and_args() {
    assert!(KvBlockPool::new(0, 4).is_err());
    assert!(KvBlockPool::new(32, 0).is_err());
    let mut pool = KvBlockPool::new(8, 2).unwrap();
    let a = pool.allocate().unwrap();
    // Double-free is an error.
    pool.free(a).unwrap();
    assert!(matches!(
        pool.free(a),
        Err(MemoryError::InvalidBlockId { .. })
    ));
}

// ---------------------------------------------------------------- Session admission (M6 Slice 2)

#[test]
fn session_estimate_fits_and_margin() {
    // Known availability: 1 GiB free, session needs 100 MiB
    // KV + 50 MiB activations + 64 MiB overhead + 256 MiB
    // margin = 470 MiB -> fits with 578 MiB to spare.
    let est = rci_memory::estimate_session(
        100 * 1024 * 1024,
        50 * 1024 * 1024,
        rci_memory::SESSION_MARGIN_BYTES,
        Some(1024 * 1024 * 1024),
    );
    assert!(est.fits);
    assert_eq!(
        est.required_bytes,
        100 * 1024 * 1024 + 50 * 1024 * 1024 + 64 * 1024 * 1024 + 256 * 1024 * 1024
    );
    assert!(est.margin_remaining.unwrap() > 0);
    // Same session, only 400 MiB available -> does not fit.
    let est = rci_memory::estimate_session(
        100 * 1024 * 1024,
        50 * 1024 * 1024,
        rci_memory::SESSION_MARGIN_BYTES,
        Some(400 * 1024 * 1024),
    );
    assert!(!est.fits);
    assert!(est.margin_remaining.unwrap() < 0);
    // Unknown availability -> fits is false, no margin.
    let est = rci_memory::estimate_session(1, 1, 0, None);
    assert!(!est.fits);
    assert_eq!(est.margin_remaining, None);
    // Absurd sizes saturate instead of wrapping: required
    // sticks at u64::MAX, which exceeds any real
    // availability, so it does not fit.
    let est = rci_memory::estimate_session(u64::MAX, u64::MAX, u64::MAX, Some(u64::MAX - 1));
    assert_eq!(est.required_bytes, u64::MAX);
    assert!(!est.fits);
}

#[test]
fn admit_session_rejects_when_it_does_not_fit() {
    // A session that cannot fit on any machine.
    let err = rci_memory::admit_session(u64::MAX / 2, u64::MAX / 2, 0);
    assert!(matches!(err, Err(MemoryError::InsufficientMemory { .. })));
    // A tiny session fits on this machine (availability is
    // known here, and 1 KiB + overhead + margin is far
    // below it).
    assert!(rci_memory::admit_session(1024, 1024, 0).is_ok());
}

// ---------------------------------------------------------------- Process metrics (M6 Slice 2)

#[test]
fn process_metrics_read_real_values() {
    // Touch memory so the process has a resident set and
    // faults to report.
    let v: Vec<u8> = vec![7; 8 * 1024 * 1024];
    std::hint::black_box(&v);
    let mut metrics = MemoryMetrics::new();
    metrics.refresh_process();
    let snap = metrics.snapshot();
    #[cfg(target_os = "linux")]
    {
        // VmHWM is reported faithfully on native Linux
        // and under qemu-user alike.
        assert!(snap.peak_rss_bytes > 0, "VmHWM should be readable");
        // No absolute assertion on the fault counters:
        // qemu-user synthesizes /proc/self/stat with
        // minflt/majflt zeroed (verified 2026-12-04 with a
        // standalone aarch64 binary under qemu: VmHWM
        // 19240 kB, minflt 0, majflt 0, after an 8 MiB
        // allocation), so "allocating faults pages in"
        // does not hold there. The counters are read
        // faithfully — they are just 0 under emulation.
        // Monotonicity still holds everywhere.
        let mut metrics2 = MemoryMetrics::new();
        metrics2.refresh_process();
        let snap2 = metrics2.snapshot();
        assert!(snap2.page_faults_minor >= snap.page_faults_minor);
        assert!(snap2.page_faults_major >= snap.page_faults_major);
        // Snapshot round-trips through serde (the report
        // format), including the new fields.
        let json = serde_json::to_string(&snap).unwrap();
        let back: MemorySnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(back, snap);
    }
    #[cfg(not(target_os = "linux"))]
    {
        assert_eq!(snap.peak_rss_bytes, 0);
        assert_eq!(snap.page_faults_minor, 0);
        assert_eq!(snap.page_faults_major, 0);
    }
}
