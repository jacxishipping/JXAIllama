//! Read-only memory-mapped files for `rci-memory`.
//!
//! A [`MappedFile`] maps a file read-only and exposes its bytes
//! without copying them. The mapping is released on drop.
//! Preloading is a hint (`MADV_WILLNEED` via memmap2), not a
//! guarantee that pages are resident.

use std::ops::Range;
use std::path::{Path, PathBuf};

use memmap2::{Advice, Mmap, MmapOptions};

use crate::error::MemoryError;

/// A read-only memory-mapped file.
#[derive(Debug)]
pub struct MappedFile {
    path: PathBuf,
    map: Option<Mmap>,
    len: usize,
}

impl MappedFile {
    /// Map `path` read-only. An empty file maps to an empty
    /// slice (mmap of a zero-length file is not valid).
    ///
    /// # Errors
    ///
    /// [`MemoryError::Io`] when the file cannot be opened or
    /// mapped.
    pub fn open(path: &Path) -> Result<Self, MemoryError> {
        Self::open_with_preload(path, false)
    }

    /// Map `path` read-only, and if `preload` is set, advise
    /// the OS that the whole mapping will be needed soon.
    ///
    /// # Errors
    ///
    /// [`MemoryError::Io`] when the file cannot be opened,
    /// mapped, or preloaded.
    pub fn open_with_preload(path: &Path, preload: bool) -> Result<Self, MemoryError> {
        let file = std::fs::File::open(path).map_err(|e| MemoryError::Io(e.to_string()))?;
        let len = file
            .metadata()
            .map_err(|e| MemoryError::Io(e.to_string()))?
            .len() as usize;
        let map = if len == 0 {
            None
        } else {
            Some(
                unsafe { MmapOptions::new().map(&file) }
                    .map_err(|e| MemoryError::Io(e.to_string()))?,
            )
        };
        let mapped = Self {
            path: path.to_path_buf(),
            map,
            len,
        };
        if preload {
            mapped.preload()?;
        }
        Ok(mapped)
    }

    /// Path that was mapped.
    #[must_use]
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// Length of the file in bytes.
    #[must_use]
    pub fn len(&self) -> usize {
        self.len
    }

    /// Whether the file is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The whole file as a byte slice. Reads match the file
    /// bytes exactly; the OS pages them in on demand.
    #[must_use]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.map {
            Some(map) => map.as_ref(),
            None => &[],
        }
    }

    /// A sub-range of the file, bounds-checked.
    ///
    /// # Errors
    ///
    /// [`MemoryError::OutOfBounds`] when the range is outside
    /// the file.
    pub fn slice(&self, range: Range<usize>) -> Result<&[u8], MemoryError> {
        if range.start > range.end || range.end > self.len {
            return Err(MemoryError::OutOfBounds {
                start: range.start,
                end: range.end,
                len: self.len,
            });
        }
        Ok(&self.as_bytes()[range])
    }

    /// Advise the OS that the whole mapping will be needed
    /// soon (`MADV_WILLNEED`). A hint only.
    ///
    /// # Errors
    ///
    /// [`MemoryError::Io`] if the advise call fails.
    pub fn preload(&self) -> Result<(), MemoryError> {
        if let Some(map) = &self.map {
            map.advise(Advice::WillNeed)
                .map_err(|e| MemoryError::Io(e.to_string()))?;
        }
        Ok(())
    }
}
