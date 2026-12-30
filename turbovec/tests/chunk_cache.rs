//! The memory budget mapped images share for assembled chunks
//! ([`ChunkCache`]).
//!
//! The contract: the budget never changes an answer; it holds for all the
//! images of a cache together; what fits is assembled once, however many
//! scans want it and whatever chunk size they use; only the rest is
//! assembled again; and a dropped image gives its share back. The tests
//! count assemblies, so none of them depends on timing.

use std::path::{Path, PathBuf};
use std::sync::{Arc, Barrier};

use turbovec::{ChunkCache, SearchOptions, SearchResults, StreamControl, TurboQuantIndex};

const DIM: usize = 64;
/// Rows of one kept unit.
const UNIT: usize = 8192;
/// Assembled bytes of one full unit: 4-bit codes and a scale per row.
const UNIT_BYTES: usize = UNIT * (DIM / 2 + 4);

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("turbovec-chunks-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn image(&self, name: &str, n: usize, seed: u64) -> PathBuf {
        let path = self.0.join(name);
        let rows = vectors(n, seed);
        let mut index = TurboQuantIndex::new(DIM, 4).unwrap();
        index.calibrate(&rows[..2048 * DIM]).unwrap();
        index.add(&rows);
        index.write(&path).unwrap();
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn vectors(n: usize, seed: u64) -> Vec<f32> {
    let mut s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    (0..n * DIM)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 33) as f64 / (1u64 << 31) as f64 - 0.5) as f32
        })
        .collect()
}

fn open(path: &Path, cache: &Arc<ChunkCache>) -> TurboQuantIndex {
    // SAFETY: each test owns its images and leaves them unchanged until
    // the indexes opened from them are dropped.
    unsafe { TurboQuantIndex::load_mapped_shared(path, cache) }.unwrap()
}

fn bits(results: &SearchResults) -> Vec<(u32, i64)> {
    let scores = results.scores.iter().map(|s| s.to_bits());
    scores.zip(results.indices.iter().copied()).collect()
}

/// Every row at or above `floor`, streamed in chunks of `chunk_rows`.
fn streamed(index: &TurboQuantIndex, query: &[f32], floor: f32, chunk_rows: usize) -> Vec<(i64, u32)> {
    let mut rows = Vec::new();
    let options = SearchOptions::new().with_initial_threshold(floor);
    let summary = index
        .try_search_streaming_chunked(query, options, chunk_rows, |batch| {
            let scores = batch.scores.iter().map(|s| s.to_bits());
            rows.extend(batch.slots.iter().copied().zip(scores));
            StreamControl::Continue
        })
        .unwrap();
    assert!(summary.completed);
    rows
}

#[test]
fn every_budget_gives_the_loaded_index_answers() {
    let dir = Dir::new("answers");
    let n = 3 * UNIT + 1000 + 17;
    let path = dir.image("a.tv", n, 1);
    let loaded = TurboQuantIndex::load(&path).unwrap();
    let queries = vectors(2, 9);
    let floor = 0.5;
    for cache in [
        ChunkCache::unlimited(),
        ChunkCache::with_limit(2 * UNIT_BYTES),
        ChunkCache::with_limit(UNIT_BYTES - 1),
        ChunkCache::with_limit(0),
    ] {
        let mapped = open(&path, &cache);
        // Twice: once while units are being kept, once from what was.
        for _ in 0..2 {
            for k in [1, 100, n] {
                let options = SearchOptions::new;
                assert_eq!(
                    bits(&loaded.search_with_options(&queries, k, options())),
                    bits(&mapped.search_with_options(&queries, k, options())),
                    "k={k}, {:?}",
                    cache.stats()
                );
            }
            // Smaller than a unit, a unit, and over several units.
            for chunk_rows in [64, 2048, UNIT, 3 * UNIT / 2 + 64, 4 * UNIT] {
                let query = &queries[..DIM];
                let expected = streamed(&loaded, query, floor, chunk_rows);
                assert!(!expected.is_empty());
                assert_eq!(
                    expected,
                    streamed(&mapped, query, floor, chunk_rows),
                    "chunk_rows={chunk_rows}, {:?}",
                    cache.stats()
                );
            }
        }
        let stats = cache.stats();
        assert!(stats.used_bytes <= stats.limit_bytes.unwrap_or(usize::MAX));
    }
}

#[test]
fn with_room_each_row_is_assembled_once_whatever_the_scan() {
    let dir = Dir::new("once");
    let path = dir.image("a.tv", 3 * UNIT + 40, 2);
    let cache = ChunkCache::unlimited();
    let mapped = open(&path, &cache);
    let query = vectors(1, 3);
    let needed = 3 * UNIT_BYTES + 64 * DIM / 2 + 40 * 4;
    let before = cache.stats();
    assert_eq!((before.used_bytes, before.needed_bytes), (0, needed));
    for _ in 0..3 {
        mapped.search(&query, 10);
        streamed(&mapped, &query, 0.5, 2048);
        streamed(&mapped, &query, 0.5, 4 * UNIT);
    }
    let stats = cache.stats();
    assert_eq!((stats.kept_assemblies, stats.unkept_assemblies), (4, 0));
    assert_eq!((stats.used_bytes, stats.needed_bytes), (needed, needed));
}

#[test]
fn past_the_budget_only_the_rest_is_assembled_again() {
    let dir = Dir::new("rest");
    let path = dir.image("a.tv", 4 * UNIT, 4);
    // One byte short of the whole image: three units of four are kept.
    let cache = ChunkCache::with_limit(4 * UNIT_BYTES - 1);
    let mapped = open(&path, &cache);
    let query = vectors(1, 5);
    for scan in 1..=5 {
        mapped.search(&query, 10);
        let stats = cache.stats();
        assert_eq!((stats.kept_assemblies, stats.unkept_assemblies), (3, scan));
        assert_eq!(stats.used_bytes, 3 * UNIT_BYTES);
    }
    // A smaller chunk assembles its own rows and not the unit around them.
    streamed(&mapped, &query, 0.5, 2048);
    assert_eq!(cache.stats().unkept_assemblies, 5 + 4);
}

#[test]
fn a_zero_budget_keeps_nothing() {
    let dir = Dir::new("zero");
    let path = dir.image("a.tv", 2 * UNIT, 6);
    let cache = ChunkCache::with_limit(0);
    let mapped = open(&path, &cache);
    for _ in 0..2 {
        mapped.search(&vectors(1, 7), 10);
    }
    let stats = cache.stats();
    assert_eq!((stats.kept_assemblies, stats.unkept_assemblies), (0, 4));
    assert_eq!((stats.used_bytes, stats.needed_bytes), (0, 2 * UNIT_BYTES));
}

#[test]
fn images_share_one_budget_and_a_dropped_one_gives_its_share_back() {
    let dir = Dir::new("shared");
    let paths = [dir.image("a.tv", 2 * UNIT, 8), dir.image("b.tv", 2 * UNIT, 9)];
    let cache = ChunkCache::with_limit(3 * UNIT_BYTES);
    let [a, b] = paths.each_ref().map(|path| open(path, &cache));
    let query = vectors(1, 10);
    a.search(&query, 10);
    b.search(&query, 10);
    let stats = cache.stats();
    assert_eq!(stats.used_bytes, 3 * UNIT_BYTES);
    assert_eq!(stats.needed_bytes, 4 * UNIT_BYTES);
    assert_eq!((stats.kept_assemblies, stats.unkept_assemblies), (3, 1));

    drop(a);
    let stats = cache.stats();
    assert_eq!((stats.used_bytes, stats.needed_bytes), (UNIT_BYTES, 2 * UNIT_BYTES));

    // The room goes to the image that is still there.
    b.search(&query, 10);
    b.search(&query, 10);
    let stats = cache.stats();
    assert_eq!((stats.kept_assemblies, stats.unkept_assemblies), (4, 1));
    drop(b);
    let stats = cache.stats();
    assert_eq!((stats.used_bytes, stats.needed_bytes), (0, 0));
}

#[test]
fn searches_that_arrive_together_on_a_cold_image_assemble_it_once() {
    const SEARCHES: usize = 8;
    let dir = Dir::new("together");
    let path = dir.image("a.tv", 4 * UNIT, 11);
    let query = vectors(1, 12);
    // At this size a loaded index searches in stages unless told not to.
    let exhaustive = SearchOptions::new().with_exhaustive(true);
    let loaded = TurboQuantIndex::load(&path).unwrap();
    let expected = bits(&loaded.search_with_options(&query, 50, exhaustive));
    let cache = ChunkCache::unlimited();
    let mapped = open(&path, &cache);
    let start = Barrier::new(SEARCHES);
    std::thread::scope(|scope| {
        for _ in 0..SEARCHES {
            scope.spawn(|| {
                start.wait();
                assert!(bits(&mapped.search(&query, 50)) == expected);
            });
        }
    });
    let stats = cache.stats();
    assert_eq!((stats.kept_assemblies, stats.unkept_assemblies), (4, 0));
    assert_eq!(stats.used_bytes, 4 * UNIT_BYTES);
}

#[test]
fn copying_a_mapped_index_out_leaves_the_budget_alone() {
    let dir = Dir::new("copy");
    let path = dir.image("a.tv", UNIT + 64, 13);
    let cache = ChunkCache::unlimited();
    let mapped = open(&path, &cache);
    mapped.write(dir.0.join("copy.tv")).unwrap();
    assert_eq!(
        std::fs::read(&path).unwrap(),
        std::fs::read(dir.0.join("copy.tv")).unwrap()
    );
    assert_eq!(cache.stats().used_bytes, 0);
}
