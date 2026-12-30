//! The memory a process spends on assembled chunks of mapped images.
//!
//! A mapped image ([`TurboQuantIndex::load_mapped`](crate::TurboQuantIndex::load_mapped))
//! has to turn the bytes of its file into the layout the kernel reads
//! before it can score them. That work costs many times the scoring
//! itself, so a scan is fast only over the rows whose assembled form is
//! still in memory. A [`ChunkCache`] is the budget for keeping it, shared
//! by any number of images: a server that maps many files gives all of
//! them one cache, and the limit then holds for the files together.
//!
//! What is kept stays kept until its image is dropped. A scan reads an
//! image from front to back, so evicting the least recently used chunk
//! throws away exactly the one the next scan starts with: an image a
//! little larger than the budget would never find anything it had kept.
//! Here the chunks that fit keep being served from memory, and only the
//! rows past the budget are assembled again by every scan.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// A memory budget for assembled chunks, shared by every mapped image
/// opened with it. See the module documentation for what is kept.
#[derive(Debug)]
pub struct ChunkCache {
    limit: usize,
    used: AtomicUsize,
    needed: AtomicUsize,
    kept_assemblies: AtomicU64,
    unkept_assemblies: AtomicU64,
}

/// What a [`ChunkCache`] holds and how often it could not help.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct ChunkCacheStats {
    /// The budget in bytes; `None` is no limit.
    pub limit_bytes: Option<usize>,
    /// Bytes of assembled chunks held now.
    pub used_bytes: usize,
    /// Bytes every open image together would take, fully assembled. Past
    /// the limit, each scan assembles the difference again.
    pub needed_bytes: usize,
    /// Chunks assembled and kept.
    pub kept_assemblies: u64,
    /// Chunks assembled for one scan and dropped, because the budget had
    /// no room for them.
    pub unkept_assemblies: u64,
}

impl ChunkCache {
    /// A cache that keeps every chunk its images assemble.
    pub fn unlimited() -> Arc<Self> {
        Self::with_limit(usize::MAX)
    }

    /// A cache that keeps at most `bytes` of assembled chunks. Zero keeps
    /// nothing: every scan assembles what it reads.
    pub fn with_limit(bytes: usize) -> Arc<Self> {
        Arc::new(Self {
            limit: bytes,
            used: AtomicUsize::new(0),
            needed: AtomicUsize::new(0),
            kept_assemblies: AtomicU64::new(0),
            unkept_assemblies: AtomicU64::new(0),
        })
    }

    /// The cache's budget, contents and counters now. The fields are read
    /// one after the other, so a concurrent scan may show in some of them
    /// and not yet in others.
    pub fn stats(&self) -> ChunkCacheStats {
        ChunkCacheStats {
            limit_bytes: (self.limit != usize::MAX).then_some(self.limit),
            used_bytes: self.used.load(Ordering::Relaxed),
            needed_bytes: self.needed.load(Ordering::Relaxed),
            kept_assemblies: self.kept_assemblies.load(Ordering::Relaxed),
            unkept_assemblies: self.unkept_assemblies.load(Ordering::Relaxed),
        }
    }

    /// Take `bytes` of the budget, or `None` when they do not fit.
    pub(crate) fn reserve(&self, bytes: usize) -> Option<Reservation<'_>> {
        self.used
            .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |used| {
                used.checked_add(bytes).filter(|total| *total <= self.limit)
            })
            .ok()?;
        Some(Reservation { cache: self, bytes })
    }

    pub(crate) fn count_unkept(&self) {
        self.unkept_assemblies.fetch_add(1, Ordering::Relaxed);
    }

    /// An image that takes `needed` bytes assembled was opened.
    pub(crate) fn image_opened(&self, needed: usize) {
        self.needed.fetch_add(needed, Ordering::Relaxed);
    }

    /// That image is gone, and with it the `kept` bytes it held.
    pub(crate) fn image_dropped(&self, needed: usize, kept: usize) {
        self.needed.fetch_sub(needed, Ordering::Relaxed);
        self.used.fetch_sub(kept, Ordering::Relaxed);
    }
}

/// Budget taken for a chunk that is being assembled. Dropping it, when the
/// assembly fails or panics, gives the bytes back.
pub(crate) struct Reservation<'a> {
    cache: &'a ChunkCache,
    bytes: usize,
}

impl Reservation<'_> {
    /// The chunk is assembled and stays: its image now owns the bytes.
    pub(crate) fn keep(self) {
        self.cache.kept_assemblies.fetch_add(1, Ordering::Relaxed);
        std::mem::forget(self);
    }
}

impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        self.cache.used.fetch_sub(self.bytes, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_reservation_fits_exactly_and_a_dropped_one_gives_its_bytes_back() {
        let cache = ChunkCache::with_limit(100);
        let first = cache.reserve(60).unwrap();
        assert!(cache.reserve(41).is_none());
        let second = cache.reserve(40).unwrap();
        assert_eq!(cache.stats().used_bytes, 100);
        drop(first);
        assert_eq!(cache.stats().used_bytes, 40);
        second.keep();
        let stats = cache.stats();
        assert_eq!((stats.used_bytes, stats.kept_assemblies), (40, 1));
    }

    #[test]
    fn an_unlimited_cache_reports_no_limit_and_never_wraps() {
        let cache = ChunkCache::unlimited();
        assert_eq!(cache.stats().limit_bytes, None);
        cache.reserve(usize::MAX - 1).unwrap().keep();
        assert!(cache.reserve(2).is_none());
        assert_eq!(ChunkCache::with_limit(0).stats().limit_bytes, Some(0));
    }
}
