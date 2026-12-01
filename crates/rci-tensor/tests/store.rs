use rci_tensor::{DType, Tensor, TensorDesc, TensorShape, TensorStore, TensorStoreError};

fn f32_tensor(shape: &[usize], values: &[f32]) -> Tensor {
    let desc =
        TensorDesc::contiguous(DType::F32, TensorShape::new(shape.to_vec()).unwrap(), 64).unwrap();
    let mut bytes = Vec::with_capacity(values.len() * 4);
    for v in values {
        bytes.extend_from_slice(&v.to_ne_bytes());
    }
    Tensor::from_bytes(desc, bytes).unwrap()
}

#[test]
fn insert_get_contains_names_len() {
    let mut store = TensorStore::new();
    assert!(store.is_empty());
    assert_eq!(store.len(), 0);
    assert!(!store.contains("a"));
    assert!(store.get("a").is_none());

    store
        .insert("b", f32_tensor(&[3], &[1.0, 2.0, 3.0]))
        .unwrap();
    store.insert("a", f32_tensor(&[2], &[4.0, 5.0])).unwrap();
    assert_eq!(store.len(), 2);
    assert!(!store.is_empty());
    assert!(store.contains("a"));
    assert!(store.contains("b"));
    // Names come back in sorted order.
    assert_eq!(store.names(), vec!["a".to_string(), "b".to_string()]);

    let a = store.get("a").unwrap();
    assert_eq!(a.desc().shape.dims(), &[2]);
    assert_eq!(a.view().as_f32_slice().unwrap(), &[4.0, 5.0]);
}

#[test]
fn duplicate_insert_is_an_error_and_keeps_the_original() {
    let mut store = TensorStore::new();
    store.insert("a", f32_tensor(&[2], &[1.0, 2.0])).unwrap();
    let err = store
        .insert("a", f32_tensor(&[2], &[9.0, 9.0]))
        .unwrap_err();
    assert!(matches!(err, TensorStoreError::Duplicate { .. }));
    assert!(err.to_string().contains('a'));
    // The original tensor is untouched.
    assert_eq!(
        store.get("a").unwrap().view().as_f32_slice().unwrap(),
        &[1.0, 2.0]
    );
    assert_eq!(store.len(), 1);
}

#[test]
fn empty_name_is_rejected() {
    let mut store = TensorStore::new();
    let err = store.insert("", f32_tensor(&[1], &[1.0])).unwrap_err();
    assert!(matches!(err, TensorStoreError::EmptyName));
    assert!(store.is_empty());
}

#[test]
fn remove_returns_the_tensor_and_forgets_the_name() {
    let mut store = TensorStore::new();
    store.insert("a", f32_tensor(&[2], &[1.0, 2.0])).unwrap();
    assert!(store.remove("missing").is_none());
    let removed = store.remove("a").unwrap();
    assert_eq!(removed.view().as_f32_slice().unwrap(), &[1.0, 2.0]);
    assert!(store.get("a").is_none());
    assert!(!store.contains("a"));
    assert!(store.is_empty());
    // The name is free again after removal.
    store.insert("a", f32_tensor(&[1], &[7.0])).unwrap();
    assert_eq!(store.len(), 1);
}

#[test]
fn get_mut_writes_and_view_reads_back() {
    let mut store = TensorStore::new();
    store
        .insert("a", f32_tensor(&[3], &[1.0, 2.0, 3.0]))
        .unwrap();
    // Writes go through get_mut only: the immutable view cannot
    // be used to write, and the borrow checker keeps a live
    // view from coexisting with a mutable borrow.
    let tensor = store.get_mut("a").unwrap();
    tensor.view_mut().as_f32_mut_slice().unwrap()[1] = 20.0;
    assert_eq!(
        store.get("a").unwrap().view().as_f32_slice().unwrap(),
        &[1.0, 20.0, 3.0]
    );
    assert!(store.get_mut("missing").is_none());
}

#[test]
fn view_is_validated_against_the_stored_descriptor() {
    let mut store = TensorStore::new();
    store
        .insert("w", f32_tensor(&[2, 2], &[1.0, 2.0, 3.0, 4.0]))
        .unwrap();
    let view = store.get("w").unwrap().view();
    assert_eq!(view.desc().shape.dims(), &[2, 2]);
    assert_eq!(view.as_f32_slice().unwrap().len(), 4);
    // A view of the wrong dtype fails validation.
    assert!(view.as_f32_slice().is_some());
    assert!(view.as_i32_slice().is_none());
}
