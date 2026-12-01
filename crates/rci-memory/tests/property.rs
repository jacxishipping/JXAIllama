//! Property tests for `rci-memory`: allocations from a
//! workspace or arena never overlap and never exceed capacity.

use proptest::prelude::*;
use rci_memory::{Arena, Workspace};

proptest! {
    #[test]
    fn workspace_allocations_never_overlap(
        sizes in prop::collection::vec(0..=256_usize, 1..=20),
    ) {
        let mut ws = Workspace::new(8192, 64).unwrap();
        let mut ranges = Vec::new();
        for size in sizes {
            match ws.alloc(size, 16) {
                Ok(range) => {
                    prop_assert!(range.end <= 8192);
                    prop_assert_eq!(range.start % 16, 0);
                    for other in &ranges {
                        let other: &std::ops::Range<usize> = other;
                        prop_assert!(range.end <= other.start || other.end <= range.start,
                            "overlapping ranges {range:?} and {other:?}");
                    }
                    ranges.push(range);
                }
                Err(_) => {
                    // Only exhaustion is acceptable once full.
                    prop_assert!(ws.remaining() < size);
                }
            }
        }
    }

    #[test]
    fn arena_allocations_are_readable(
        sizes in prop::collection::vec(1..=512_usize, 1..=20),
    ) {
        let mut arena = Arena::new(64).unwrap();
        let mut handles = Vec::new();
        for (i, size) in sizes.iter().enumerate() {
            let handle = arena.alloc(*size, 16).unwrap();
            arena.get_mut(handle).unwrap().fill(i as u8);
            handles.push((handle, i as u8, *size));
        }
        for (handle, value, size) in handles {
            let bytes = arena.get(handle).unwrap();
            prop_assert_eq!(bytes.len(), size);
            prop_assert!(bytes.iter().all(|&b| b == value));
        }
    }
}
