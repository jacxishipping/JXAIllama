use rci_memory::{
    AlignedBuffer, Arena, MappedFile, MemoryError, MemoryMetrics, Workspace, check_admission,
    estimate, system_available_bytes,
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
