//! A v7 or v8 image served straight from its file through a memory map.
//!
//! [`TurboQuantIndex::load`](crate::TurboQuantIndex::load) reads the whole
//! image into memory and turns it into the search cache; for an index
//! that only serves reads — a sealed shard, a segment — that copy is
//! the file's size in heap, paid at open, for bytes the page cache
//! already holds. A [`MappedImage`] maps the file instead and produces
//! the search cache one chunk at a time, on demand, from the mapped
//! pages: no bytes move at open beyond the superblock and the two
//! commit headers, and a scan touches the file through the page cache.
//!
//! Nothing about the scoring changes. A v7 block unit stores its 32
//! rows' codes in the sequential-blocked layout and its 32 scales right
//! behind them (a v8 bit-plane unit stores the same codes as canonical
//! planes, converted back to sequential-blocked bytes on assembly); a
//! chunk gathers the code bytes of its blocks, applies
//! the redo ops the loaded commit header carries (exactly as
//! [`crate::io_v7::load_image`] does), and runs the same
//! stored-to-native transform the loader runs, so the kernel reads the
//! same bytes it would read from a loaded index and produces the same
//! scores bit for bit. Assembled chunks are kept while the image's
//! [`ChunkCache`] has room for them; the rows past its budget are
//! assembled again by each scan, so resident memory stays at the budget
//! plus whatever the page cache keeps.
//!
//! A mapped index is read-only. The file and its backing storage must not
//! change while it is mapped: the caller owns that safety guarantee (an
//! image that is being synced is not a candidate). The v7 format does not
//! carry a checksum for every block unit, so validation cannot substitute
//! for that immutability requirement.

use std::io;
use std::ops::Range;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use crate::chunk_cache::ChunkCache;
use crate::io_v7::{parse_image, Geo, ParsedImage};
use crate::pack;
use crate::BLOCK;

/// Budget of the private [`ChunkCache`] an image gets when its opener does
/// not name one.
pub const DEFAULT_CHUNK_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Rows in one kept unit. Scans may ask for chunks of any size; keeping
/// one fixed size means a row is held once, whoever asked for it first.
const UNIT_ROWS: usize = 8192;

/// One assembled chunk: whole blocks from `base`, in the kernel's
/// native layout, with their scales.
pub(crate) struct Chunk {
    /// `chunk_blocks * block_bytes` bytes, native layout.
    pub codes: Vec<u8>,
    /// `live` scales.
    pub scales: Vec<f32>,
}

/// The rows a scan asked for: a window of a kept unit, or a chunk that
/// lives as long as the scan holds it.
pub(crate) enum ChunkRows<'a> {
    Kept {
        codes: &'a [u8],
        scales: &'a [f32],
    },
    Assembled(Chunk),
}

impl ChunkRows<'_> {
    /// Native-layout code bytes of the whole blocks that hold the rows.
    pub(crate) fn codes(&self) -> &[u8] {
        match self {
            Self::Kept { codes, .. } => codes,
            Self::Assembled(chunk) => &chunk.codes,
        }
    }

    pub(crate) fn scales(&self) -> &[f32] {
        match self {
            Self::Kept { scales, .. } => scales,
            Self::Assembled(chunk) => &chunk.scales,
        }
    }
}

/// [`UNIT_ROWS`] rows of the image, assembled once and then kept.
#[derive(Default)]
struct Unit {
    kept: OnceLock<Chunk>,
    /// Held by the one scan that assembles the unit while the others that
    /// reached it wait for the result.
    assembling: Mutex<()>,
}

pub(crate) struct MappedImage {
    map: memmap2::Mmap,
    geo: Geo,
    dim: usize,
    bit_width: usize,
    n_vectors: usize,
    /// Committed whole blocks: units in the file.
    n_full_blocks: usize,
    /// The `n % 32` rows the commit header carries, as
    /// `(codes[row_bytes], scale f32 le, ids)` records.
    tail: Vec<u8>,
    tail_row: usize,
    /// Redo ops the loaded header carries, per block: absolute writes of
    /// `(slot, payload)`, applied over the unit's bytes.
    ops: Vec<(usize, Vec<(usize, Vec<u8>)>)>,
    tqplus_shift: Vec<f32>,
    tqplus_scale: Vec<f32>,
    generation: u64,
    src: String,
    cache: Arc<ChunkCache>,
    units: Box<[Unit]>,
}

impl Drop for MappedImage {
    fn drop(&mut self) {
        let kept = (0..self.units.len())
            .filter(|&u| self.units[u].kept.get().is_some())
            .map(|u| self.assembled_bytes(self.unit_rows(u).len()))
            .sum();
        self.cache
            .image_dropped(self.assembled_bytes(self.n_vectors), kept);
    }
}

impl std::fmt::Debug for MappedImage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MappedImage")
            .field("src", &self.src)
            .field("dim", &self.dim)
            .field("bit_width", &self.bit_width)
            .field("n_vectors", &self.n_vectors)
            .field("generation", &self.generation)
            .finish()
    }
}

impl MappedImage {
    /// Map `path` and parse its superblock and commit headers; the block
    /// units stay on their pages until a scan needs them.
    /// # Safety
    ///
    /// `path` and its backing storage must remain unchanged and untruncated
    /// for the lifetime of the returned mapping and all of its clones.
    pub(crate) unsafe fn open(path: &Path, cache: Arc<ChunkCache>) -> io::Result<Self> {
        if !crate::io_v7::is_v7(path) {
            return Err(crate::io::legacy_format_error(path));
        }
        let file = std::fs::File::open(path)?;
        // SAFETY: the caller guarantees that the file and its backing storage
        // remain unchanged and untruncated for the mapping's lifetime.
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let src = path.display().to_string();
        let parsed: ParsedImage = parse_image(&map[..], 0, &src)?;
        if parsed.kind != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "mapped serving covers positional images (kind 0) only",
            ));
        }
        // v8 stores a planes-gated index's units as bit planes in their
        // canonical (host-independent) form; `assemble` turns each such
        // unit back into sequential-blocked bytes before the shared
        // stored-to-native transform, so either layout serves.
        if parsed.geo.layout == crate::io_v7::LAYOUT_PLANES
            && !pack::planes_geom_ok(parsed.bit_width, parsed.geo.row_bytes())
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bit-plane units with a geometry that has no planes layout",
            ));
        }
        let units = parsed.n_vectors.div_ceil(UNIT_ROWS);
        let image = MappedImage {
            map,
            geo: parsed.geo,
            dim: parsed.dim,
            bit_width: parsed.bit_width,
            n_vectors: parsed.n_vectors,
            n_full_blocks: parsed.n_blocks,
            tail: parsed.tail,
            tail_row: parsed.tail_row,
            ops: parsed.ops,
            tqplus_shift: parsed.tqplus_shift,
            tqplus_scale: parsed.tqplus_scale,
            generation: parsed.gen,
            src,
            cache,
            units: std::iter::repeat_with(Unit::default).take(units).collect(),
        };
        image
            .cache
            .image_opened(image.assembled_bytes(image.n_vectors));
        Ok(image)
    }

    pub(crate) fn dim(&self) -> usize {
        self.dim
    }

    pub(crate) fn bit_width(&self) -> usize {
        self.bit_width
    }

    pub(crate) fn n_vectors(&self) -> usize {
        self.n_vectors
    }

    pub(crate) fn calibration(&self) -> (Vec<f32>, Vec<f32>) {
        (self.tqplus_shift.clone(), self.tqplus_scale.clone())
    }

    fn bad(&self, message: impl std::fmt::Display) -> io::Error {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{}: {message}", self.src),
        )
    }

    /// Bytes `rows` rows take once assembled, from a block boundary.
    fn assembled_bytes(&self, rows: usize) -> usize {
        rows.div_ceil(BLOCK) * BLOCK * self.geo.row_bytes() + rows * size_of::<f32>()
    }

    /// The rows of unit `u`.
    fn unit_rows(&self, u: usize) -> Range<usize> {
        u * UNIT_ROWS..((u + 1) * UNIT_ROWS).min(self.n_vectors)
    }

    /// The chunk of `live` rows from `base` (`base` on a block boundary):
    /// from the kept units, or assembled from the mapped pages.
    pub(crate) fn chunk(&self, base: usize, live: usize) -> io::Result<ChunkRows<'_>> {
        debug_assert_eq!(base % BLOCK, 0);
        let end = base + live;
        if live > 0 && base / UNIT_ROWS == (end - 1) / UNIT_ROWS {
            return self.rows_in_unit(base..end);
        }
        // A chunk over several units: gather each unit's part.
        let mut out = Chunk {
            codes: Vec::with_capacity(live.div_ceil(BLOCK) * BLOCK * self.geo.row_bytes()),
            scales: Vec::with_capacity(live),
        };
        let mut at = base;
        while at < end {
            let stop = ((at / UNIT_ROWS + 1) * UNIT_ROWS).min(end);
            let part = self.rows_in_unit(at..stop)?;
            out.codes.extend_from_slice(part.codes());
            out.scales.extend_from_slice(part.scales());
            at = stop;
        }
        Ok(ChunkRows::Assembled(out))
    }

    /// Rows of one unit. Only a unit the budget has no room for is
    /// assembled for this scan alone, and then only the rows asked for.
    fn rows_in_unit(&self, rows: Range<usize>) -> io::Result<ChunkRows<'_>> {
        let u = rows.start / UNIT_ROWS;
        let Some(unit) = self.kept_unit(u)? else {
            self.cache.count_unkept();
            return self
                .assemble(rows.start, rows.len())
                .map(ChunkRows::Assembled);
        };
        let first = rows.start - u * UNIT_ROWS;
        let last = first + rows.len();
        let block_bytes = BLOCK * self.geo.row_bytes();
        Ok(ChunkRows::Kept {
            codes: &unit.codes[first / BLOCK * block_bytes..last.div_ceil(BLOCK) * block_bytes],
            scales: &unit.scales[first..last],
        })
    }

    /// Unit `u` assembled, or `None` when the budget has no room for it.
    /// Scans that reach an unassembled unit together assemble it once: the
    /// first does the work and the others wait for it.
    fn kept_unit(&self, u: usize) -> io::Result<Option<&Chunk>> {
        let unit = &self.units[u];
        if let Some(chunk) = unit.kept.get() {
            return Ok(Some(chunk));
        }
        let rows = self.unit_rows(u);
        // The lock guards no data, so a scan that panicked while it held
        // the lock left nothing half-written.
        let _assembling = unit
            .assembling
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(chunk) = unit.kept.get() {
            return Ok(Some(chunk));
        }
        let Some(reserved) = self.cache.reserve(self.assembled_bytes(rows.len())) else {
            return Ok(None);
        };
        // Serial while the lock is held: a pool thread that waited for its
        // own parallel work could pick up another scan that wants this lock.
        let mut chunk = self.gather(rows.start, rows.len())?;
        if let Some(to_native) = pack::native_transform(self.bit_width, self.geo.row_bytes()) {
            to_native(&mut chunk.codes);
        }
        let chunk = unit.kept.get_or_init(|| chunk);
        reserved.keep();
        Ok(Some(chunk))
    }

    /// `live` rows from `base` in the kernel's native layout, kept nowhere.
    pub(crate) fn assemble(&self, base: usize, live: usize) -> io::Result<Chunk> {
        let mut chunk = self.gather(base, live)?;
        pack::apply_native_transform(&mut chunk.codes, self.bit_width, self.geo.row_bytes());
        Ok(chunk)
    }

    /// Gather the blocks' code bytes and scales from their units (and
    /// the header tail for the last, partial block), apply the pending
    /// redo ops: the chunk in the sequential-blocked layout.
    fn gather(&self, base: usize, live: usize) -> io::Result<Chunk> {
        let row_bytes = self.geo.row_bytes();
        let block_bytes = BLOCK * row_bytes;
        let first_block = base / BLOCK;
        let chunk_blocks = live.div_ceil(BLOCK);
        let mut codes = vec![0u8; chunk_blocks * block_bytes];
        let mut scales = Vec::with_capacity(live);
        for i in 0..chunk_blocks {
            let b = first_block + i;
            let out = &mut codes[i * block_bytes..(i + 1) * block_bytes];
            if b < self.n_full_blocks {
                let at = self.geo.unit_at(b);
                let unit = self
                    .map
                    .get(at..at + self.geo.unit_len())
                    .ok_or_else(|| self.bad(format!("truncated block unit {b}")))?;
                if self.geo.layout == crate::io_v7::LAYOUT_PLANES {
                    // Canonical sign bytes then the block's low rows ->
                    // the sequential-blocked bytes a v7 unit would hold
                    // (the converter's route, `convert::read_v7`).
                    let (nsg, _) = pack::planes_geom(self.bit_width, row_bytes);
                    let sb = nsg * BLOCK;
                    let packed = pack::planes_canonical_to_packed(
                        &unit[..sb],
                        &unit[sb..block_bytes],
                        self.bit_width,
                        row_bytes,
                        BLOCK,
                    );
                    out.copy_from_slice(&pack::repack_seq(&packed, BLOCK, self.bit_width, self.dim));
                } else {
                    out.copy_from_slice(&unit[..block_bytes]);
                }
                for lane in 0..BLOCK {
                    let so = block_bytes + lane * 4;
                    let v = f32::from_le_bytes(unit[so..so + 4].try_into().expect("4 bytes"));
                    if !v.is_finite() || !(0.0..=crate::io::MAX_VECTOR_SCALE).contains(&v) {
                        return Err(self.bad(format!("invalid per-vector scale in block {b}")));
                    }
                    scales.push(v);
                }
                if let Some((_, ops)) = self.ops.iter().find(|(block, _)| *block == b) {
                    for (slot, payload) in ops {
                        let lane = slot % BLOCK;
                        for g in 0..row_bytes {
                            out[g * BLOCK + lane] = payload[g];
                        }
                        let v = f32::from_le_bytes(
                            payload[row_bytes..row_bytes + 4]
                                .try_into()
                                .expect("4 bytes"),
                        );
                        if !v.is_finite() || !(0.0..=crate::io::MAX_VECTOR_SCALE).contains(&v) {
                            return Err(self.bad("invalid per-vector scale in a pending op"));
                        }
                        scales[i * BLOCK + lane] = v;
                    }
                }
            } else {
                // The partial last block: its rows ride the commit header.
                let n_tail = self.n_vectors % BLOCK;
                for k in 0..n_tail {
                    let row = self
                        .tail
                        .get(k * self.tail_row..(k + 1) * self.tail_row)
                        .ok_or_else(|| self.bad("truncated commit tail"))?;
                    for g in 0..row_bytes {
                        out[g * BLOCK + k] = row[g];
                    }
                    let v = f32::from_le_bytes(
                        row[row_bytes..row_bytes + 4].try_into().expect("4 bytes"),
                    );
                    if !v.is_finite() || !(0.0..=crate::io::MAX_VECTOR_SCALE).contains(&v) {
                        return Err(self.bad("invalid per-vector scale in the commit tail"));
                    }
                    scales.push(v);
                }
            }
        }
        scales.truncate(live);
        if scales.len() != live {
            return Err(self.bad(format!(
                "chunk at {base} holds {} scales for {live} rows",
                scales.len()
            )));
        }
        Ok(Chunk { codes, scales })
    }
}
