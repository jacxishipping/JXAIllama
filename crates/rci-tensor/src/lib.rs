//! `rci-tensor`: tensor metadata, shapes, strides, views.
//!
//! Sprint 01, Day 3. Metadata and validated access only — no
//! compute kernels yet. Every shape product, stride and byte
//! offset uses checked arithmetic; invalid shapes, byte lengths
//! and misaligned data are rejected with [`TensorError`].
//!
//! # Example
//!
//! ```
//! use rci_tensor::{DType, Tensor, TensorDesc, TensorShape};
//!
//! let desc = TensorDesc::contiguous(
//!     DType::F32,
//!     TensorShape::new(vec![2, 3]).unwrap(),
//!     64,
//! )
//! .unwrap();
//! let mut tensor = Tensor::zeros(desc).unwrap();
//! assert_eq!(tensor.view().as_f32_slice().unwrap().len(), 6);
//! ```

pub mod desc;
pub mod dtype;
pub mod error;
pub mod shape;
pub mod store;
pub mod tensor;
pub mod view;

pub use desc::TensorDesc;
pub use dtype::{DType, QuantBlock};
pub use error::TensorError;
pub use shape::{MAX_RANK, TensorLayout, TensorShape};
pub use store::{TensorStore, TensorStoreError};
pub use tensor::Tensor;
pub use view::{TensorView, TensorViewMut};
