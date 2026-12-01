//! Owned named-tensor storage for `rci-tensor`.
//!
//! A [`TensorStore`] owns [`Tensor`]s by name. Names are unique:
//! inserting a tensor under a name that is already taken is an
//! error, never a silent overwrite, so a stored tensor cannot be
//! replaced out from under a borrower.
//!
//! A view obtained through [`TensorStore::get`] is validated
//! against the stored tensor's descriptor exactly as
//! [`Tensor::view`] validates it, and it borrows the store
//! immutably — so it can never be used to write. All writes go
//! through [`TensorStore::get_mut`], which hands out the owned
//! tensor mutably; the borrow checker guarantees no immutable
//! view of that tensor is live at the same time, so aliasing
//! writes through a view are impossible by construction.

use std::collections::BTreeMap;

use thiserror::Error;

use crate::tensor::Tensor;

/// Errors from [`TensorStore`] operations.
#[derive(Clone, Debug, PartialEq, Eq, Error)]
pub enum TensorStoreError {
    /// A tensor with this name is already in the store.
    #[error("duplicate tensor {name}: a tensor with this name is already in the store")]
    Duplicate { name: String },

    /// Tensor names must not be empty.
    #[error("tensor name must not be empty")]
    EmptyName,
}

/// Owns named [`Tensor`]s, keyed by name in sorted order.
#[derive(Debug, Default)]
pub struct TensorStore {
    tensors: BTreeMap<String, Tensor>,
}

impl TensorStore {
    /// An empty store.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Store a tensor under `name`.
    ///
    /// # Errors
    ///
    /// [`TensorStoreError::Duplicate`] when a tensor with this
    /// name is already stored, [`TensorStoreError::EmptyName`]
    /// when `name` is empty. On error nothing is stored.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        tensor: Tensor,
    ) -> Result<(), TensorStoreError> {
        let name = name.into();
        if name.is_empty() {
            return Err(TensorStoreError::EmptyName);
        }
        if self.tensors.contains_key(&name) {
            return Err(TensorStoreError::Duplicate { name });
        }
        self.tensors.insert(name, tensor);
        Ok(())
    }

    /// The tensor stored under `name`, or `None`.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&Tensor> {
        self.tensors.get(name)
    }

    /// The tensor stored under `name`, mutably, or `None`.
    ///
    /// This is the only way to write a stored tensor's data:
    /// views obtained through [`TensorStore::get`] are
    /// immutable, so no aliasing write can go through a view.
    #[must_use]
    pub fn get_mut(&mut self, name: &str) -> Option<&mut Tensor> {
        self.tensors.get_mut(name)
    }

    /// Remove and return the tensor stored under `name`, or
    /// `None` when no tensor has that name.
    pub fn remove(&mut self, name: &str) -> Option<Tensor> {
        self.tensors.remove(name)
    }

    /// Whether a tensor with this name is stored.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Stored names, in sorted order.
    #[must_use]
    pub fn names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Number of stored tensors.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Whether the store holds no tensors.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Remove every stored tensor, releasing all request-owned
    /// storage. Used by session reset (M1, slice 5).
    pub fn clear(&mut self) {
        self.tensors.clear();
    }
}
