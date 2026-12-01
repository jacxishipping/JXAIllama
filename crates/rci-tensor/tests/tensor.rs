use rci_tensor::{DType, Tensor, TensorDesc, TensorError, TensorShape, TensorView, TensorViewMut};

fn shape(dims: &[usize]) -> TensorShape {
    TensorShape::new(dims.to_vec()).unwrap()
}

fn f32_desc(dims: &[usize]) -> TensorDesc {
    TensorDesc::contiguous(DType::F32, shape(dims), 1).unwrap()
}

#[test]
fn scalar_shape_has_one_element() {
    let s = shape(&[]);
    assert_eq!(s.num_elements(), Some(1));
    assert_eq!(s.contiguous_strides(), Some(vec![]));
}

#[test]
fn zero_sized_dimension() {
    let desc = f32_desc(&[2, 0, 3]);
    assert_eq!(desc.num_elements(), Some(0));
    assert_eq!(desc.byte_length(), Some(0));
    let tensor = Tensor::zeros(desc).unwrap();
    assert!(tensor.data().is_empty());
}

#[test]
fn shape_overflow_is_rejected() {
    let huge = TensorShape::new(vec![usize::MAX, 2]).unwrap();
    assert_eq!(huge.num_elements(), None);
    assert!(TensorDesc::contiguous(DType::F32, huge, 1).is_err());
}

#[test]
fn rank_too_large_is_rejected() {
    assert!(matches!(
        TensorShape::new(vec![1; 9]),
        Err(TensorError::RankTooLarge { rank: 9 })
    ));
}

#[test]
fn contiguous_strides_are_row_major() {
    let s = shape(&[2, 3, 4]);
    assert_eq!(s.contiguous_strides(), Some(vec![12, 4, 1]));
}

#[test]
fn byte_length_f32() {
    assert_eq!(f32_desc(&[2, 3]).byte_length(), Some(24));
}

#[test]
fn invalid_alignment_is_rejected() {
    assert!(matches!(
        TensorDesc::contiguous(DType::F32, shape(&[2]), 3),
        Err(TensorError::InvalidAlignment(3))
    ));
    assert!(matches!(
        TensorDesc::contiguous(DType::F32, shape(&[2]), 8192),
        Err(TensorError::InvalidAlignment(8192))
    ));
}

#[test]
fn strided_desc_byte_length_uses_max_offset() {
    // Shape [2, 3], strides [10, 1]: max offset (1*10 + 2*1) = 12,
    // so 13 elements of storage are required.
    let desc = TensorDesc::strided(DType::F32, shape(&[2, 3]), vec![10, 1], 1).unwrap();
    assert_eq!(desc.byte_length(), Some(13 * 4));
    assert_eq!(desc.offset_for(&[1, 2]), Some(12));
    assert_eq!(desc.offset_for(&[2, 0]), None);
    assert_eq!(desc.offset_for(&[0]), None);
}

#[test]
fn view_rejects_truncated_bytes() {
    let desc = f32_desc(&[2, 3]);
    let bytes = vec![0_u8; 10];
    assert!(matches!(
        TensorView::new(desc, &bytes),
        Err(TensorError::ByteLengthMismatch { .. })
    ));
}

#[test]
fn view_rejects_misaligned_data() {
    // Alignment 64: pick a slice offset that is not 64-aligned.
    let desc = TensorDesc::contiguous(DType::F32, shape(&[4]), 64).unwrap();
    let backing = vec![0_u8; 256];
    let base = backing.as_ptr() as usize;
    let offset = (1..64)
        .find(|o| !(base + o).is_multiple_of(64))
        .expect("some offset in 1..64 is misaligned");
    let bytes = &backing[offset..offset + 16];
    assert_ne!(bytes.as_ptr() as usize % 64, 0);
    assert!(TensorView::new(desc, bytes).is_err());
}

#[test]
fn owned_tensor_is_aligned_and_zeroed() {
    let desc = TensorDesc::contiguous(DType::F32, shape(&[2, 3]), 64).unwrap();
    let tensor = Tensor::zeros(desc).unwrap();
    assert_eq!(tensor.data().as_ptr() as usize % 64, 0);
    assert!(tensor.data().iter().all(|&b| b == 0));
    assert_eq!(tensor.view().as_f32_slice().unwrap(), &[0.0; 6]);
}

#[test]
fn view_mut_set_and_get() {
    let desc = f32_desc(&[2, 2]);
    let mut tensor = Tensor::zeros(desc).unwrap();
    let mut view = tensor.view_mut();
    assert!(view.set_f32(&[1, 1], 3.5));
    assert!(!view.set_f32(&[2, 0], 1.0));
    assert!(!view.set_f32(&[0, 0, 0], 1.0));
    assert_eq!(view.as_view().get_f32(&[1, 1]), Some(3.5));
    assert_eq!(view.as_view().get_f32(&[0, 0]), Some(0.0));
}

#[test]
fn strided_view_has_no_plain_slice() {
    let desc = TensorDesc::strided(DType::F32, shape(&[2, 3]), vec![10, 1], 1).unwrap();
    let tensor = Tensor::zeros(desc).unwrap();
    assert!(tensor.view().as_f32_slice().is_none());
}

#[test]
fn quantized_metadata_and_validation() {
    assert_eq!(DType::Q4_0.quant_block().unwrap().bytes_per_block, 18);
    assert_eq!(DType::Q8_0.quant_block().unwrap().bytes_per_block, 34);
    assert!(DType::F32.quant_block().is_none());
    // 32 elements: exactly one block.
    let desc = TensorDesc::contiguous(DType::Q4_0, shape(&[32]), 1).unwrap();
    assert_eq!(desc.byte_length(), Some(18));
    // 33 elements: not a whole number of blocks.
    assert!(matches!(
        TensorDesc::contiguous(DType::Q4_0, shape(&[33]), 1),
        Err(TensorError::QuantizedShapeMismatch { .. })
    ));
    // Strided quantized is rejected.
    assert!(matches!(
        TensorDesc::strided(DType::Q8_0, shape(&[32]), vec![1], 1),
        Err(TensorError::QuantizedMustBeContiguous(_))
    ));
}

#[test]
fn quantized_blocks_are_not_element_slices() {
    let desc = TensorDesc::contiguous(DType::Q8_0, shape(&[64]), 1).unwrap();
    let tensor = Tensor::zeros(desc).unwrap();
    let view = tensor.view();
    assert_eq!(view.quant_block_bytes(0).unwrap().len(), 34);
    assert_eq!(view.quant_block_bytes(1).unwrap().len(), 34);
    assert!(view.quant_block_bytes(2).is_none());
    assert!(view.element_bytes(&[0]).is_none());
}

#[test]
fn from_bytes_requires_exact_length() {
    let desc = f32_desc(&[2]);
    assert!(Tensor::from_bytes(desc.clone(), vec![0_u8; 7]).is_err());
    let tensor = Tensor::from_bytes(desc, vec![1_u8, 0, 0, 0, 2, 0, 0, 0]).unwrap();
    assert_eq!(tensor.view().as_f32_slice().unwrap().len(), 2);
}

#[test]
fn view_mut_rejects_truncated_bytes() {
    let desc = f32_desc(&[4]);
    let mut bytes = vec![0_u8; 4];
    assert!(TensorViewMut::new(desc, &mut bytes).is_err());
}

#[test]
fn cloned_tensor_stays_aligned() {
    // Regression: a derived Clone copied the buffer and its
    // offset verbatim, but the offset only aligns the original
    // allocation's base address, so a clone could fail view
    // validation with Misaligned.
    for _ in 0..32 {
        let desc = f32_desc(&[3]);
        let tensor = Tensor::zeros(desc).unwrap();
        let mut cloned = tensor.clone();
        assert_eq!(cloned.view().as_f32_slice().unwrap().len(), 3);
        assert_eq!(cloned.view_mut().as_f32_mut_slice().unwrap().len(), 3);
    }
}
