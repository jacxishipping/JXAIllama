//! Fuzz property tests for `rci-gguf`: arbitrary bytes must
//! never panic the parser — they parse or they fail safely.

use proptest::prelude::*;
use rci_gguf::parse;

proptest! {
    #[test]
    fn arbitrary_bytes_never_panic(bytes in prop::collection::vec(any::<u8>(), 0..=512)) {
        // The only acceptable outcomes are Ok or Err.
        let _ = parse(&bytes);
    }

    #[test]
    fn truncations_of_a_valid_file_never_panic(bytes in prop::collection::vec(any::<u8>(), 0..=256)) {
        // A valid header followed by arbitrary bytes must not panic.
        let mut full = b"GGUF".to_vec();
        full.extend_from_slice(&3_u32.to_le_bytes());
        full.extend_from_slice(&0_u64.to_le_bytes());
        full.extend_from_slice(&0_u64.to_le_bytes());
        full.extend_from_slice(&bytes);
        let _ = parse(&full);
    }
}
