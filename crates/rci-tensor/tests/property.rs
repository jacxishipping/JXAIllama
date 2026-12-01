//! Property tests for `rci-tensor`: overflow, strides and bounds.
//!
//! These are the Day 3 acceptance tests for checked arithmetic.

use proptest::prelude::*;
use rci_tensor::{DType, TensorDesc, TensorShape};

/// Small shapes: rank 0..=4, each dim 0..=8.
fn small_shape() -> impl Strategy<Value = Vec<usize>> {
    prop::collection::vec(0..=8_usize, 0..=4)
}

proptest! {
    #[test]
    fn num_elements_matches_u128_product(dims in small_shape()) {
        let shape = TensorShape::new(dims.clone()).unwrap();
        let product: u128 = dims.iter().fold(1_u128, |a, &d| a * d as u128);
        prop_assert_eq!(shape.num_elements(), Some(product as usize));
    }

    #[test]
    fn contiguous_strides_are_consistent(dims in small_shape()) {
        let shape = TensorShape::new(dims.clone()).unwrap();
        let strides = shape.contiguous_strides().unwrap();
        prop_assert_eq!(strides.len(), dims.len());
        // Last stride is 1 (unless rank 0); each earlier stride is
        // the next stride times the next dimension.
        for i in 0..dims.len().saturating_sub(1) {
            prop_assert_eq!(strides[i], strides[i + 1] * dims[i + 1]);
        }
        if !dims.is_empty() {
            prop_assert_eq!(strides[dims.len() - 1], 1);
        }
        // Contiguous byte length is elements * 4 for F32.
        let desc = TensorDesc::contiguous(DType::F32, shape.clone(), 1).unwrap();
        let elements: usize = dims.iter().product();
        prop_assert_eq!(desc.byte_length(), Some(elements * 4));
        prop_assert!(desc.is_contiguous());
    }

    #[test]
    fn offset_for_is_in_bounds_or_none(
        dims in small_shape(),
        indices in prop::collection::vec(0..=9_usize, 0..=4),
    ) {
        let shape = TensorShape::new(dims.clone()).unwrap();
        let desc = TensorDesc::contiguous(DType::F32, shape, 1).unwrap();
        if indices.len() != dims.len() {
            prop_assert_eq!(desc.offset_for(&indices), None);
            return Ok(());
        }
        let in_bounds = indices.iter().zip(&dims).all(|(i, d)| i < d);
        if in_bounds {
            prop_assert!(desc.offset_for(&indices).is_some());
            // Offset is below the element count.
            let elements: usize = dims.iter().product();
            if elements > 0 {
                prop_assert!(desc.offset_for(&indices).unwrap() < elements);
            }
        } else {
            prop_assert_eq!(desc.offset_for(&indices), None);
        }
    }

    #[test]
    fn strided_byte_length_covers_max_offset(
        dims in prop::collection::vec(1..=4_usize, 1..=3),
        strides in prop::collection::vec(0..=5_usize, 1..=3),
    ) {
        // Only test when ranks match; mismatched ranks are rejected.
        if dims.len() != strides.len() {
            return Ok(());
        }
        let shape = TensorShape::new(dims.clone()).unwrap();
        let desc = TensorDesc::strided(DType::F32, shape, strides.clone(), 1).unwrap();
        let max_offset: usize = dims
            .iter()
            .zip(&strides)
            .map(|(d, s)| (d - 1) * s)
            .sum();
        prop_assert_eq!(desc.byte_length(), Some((max_offset + 1) * 4));
        // Every in-bounds index lands inside the storage.
        for (i, d) in dims.iter().enumerate() {
            let mut idx = vec![0_usize; dims.len()];
            idx[i] = d - 1;
            let off = desc.offset_for(&idx).unwrap();
            prop_assert!(off <= max_offset);
        }
    }
}

#[test]
fn huge_shape_overflows_cleanly() {
    // usize::MAX * 2 overflows; num_elements must be None, and
    // the descriptor constructor must reject it.
    let shape = TensorShape::new(vec![usize::MAX, 2]).unwrap();
    assert_eq!(shape.num_elements(), None);
    assert_eq!(shape.contiguous_strides(), None);
    assert!(TensorDesc::contiguous(DType::F32, shape, 1).is_err());
}
