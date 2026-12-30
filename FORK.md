# About this fork

This is ai-pipestream's patch fork of
[RyanCodrai/turbovec](https://github.com/RyanCodrai/turbovec). The
patches open up the ability to shard one index across many machines and
have those shards collaborate on a query — the pieces turbovec needs to
scale horizontally without changing what it computes. The patches exist
for that collaboration; they do not alter single-index behavior when unused.
The `main` branch (and `turbovec-pipestream-s25`) carries them rebased onto
upstream `main` (`scripts/sync-upstream.sh`), and
[protomolt-search](https://github.com/ai-pipestream/protomolt-search) is
the distributed engine built on top.

## The patches

**Shared calibration is now upstream.** A quantized score is only
comparable across separately built indexes if every index encodes
vectors identically. The fork used to carry `new_with_calibration` for
this — constructing an index from externally supplied TQ+ parameters
instead of letting it fit its own from the first batch. Upstream #474
("TQ+ becomes an explicit, user-supplied calibration") removed the
automatic fit entirely and made calibration a caller-supplied act:
`calibrate(sample)` commits a pair fitted deterministically from the
caller's sample, and `from_parts` reconstructs an index under an
explicit pair. Fit once, apply the same pair (or the same sample) to
every shard, and the same vector produces byte-identical codes
everywhere — the property the patch existed for, now stock. The fork
therefore no longer patches calibration at all.

**Seedable search floor.** `SearchOptions::initial_threshold` lets a
caller start a top-k scan with a score floor already in place, rather
than pruning only after the local heap fills. On its own an index gains
little from this — the value appears when shards search together: one
shard's current k-th-best score is a valid floor for every other shard
(the global k-th best can only be higher), so a late-starting or
slow-scanning shard can skip work another shard has already ruled out.
The floor is exact, never heuristic: seeding it can only skip vectors
that provably cannot reach the top k, so results are bitwise identical
to an unseeded scan.

**Streaming collector.** `search_streaming` emits every candidate at
or above a live per-query floor to a caller-supplied sink, chunk by
chunk, with no shard-local top-k and no heap: the sink may raise the
floor between chunks (`RaiseFloor`, floors only rise) or abandon the
scan (`Stop`), and a completed scan is the exactness certificate that
nothing at or above the floor was withheld. Each chunk goes through
the same kernel as a top-k search with the floor seeded, so emitted
scores are bitwise identical to a top-k of the same query batch. This
is the collector for a coordinator that owns k itself and relays the
merged k-th best back as the floor while several shards scan in
tandem. `try_search_streaming_controlled` additionally polls a control
callback before every scan chunk so cancellation and floor raises take
effect even when the active floor suppresses every candidate in a chunk.

**Mapped serving of v7 and v8 images.** `TurboQuantIndex::load_mapped` serves
a v7 or v8 image (either unit layout) from its file through a memory map (`turbovec/src/mapped.rs`):
the superblock and the two commit headers are parsed at open, the block
units stay on their pages, and each search assembles the chunks it scans
— codes and scales gathered from the units, the commit header's pending
redo ops applied, the stored-to-native layout transform run — keeping them
in a `ChunkCache`. Top-k over a mapped image is the
streaming scan's chunk loop with a global heap per query and the
batch's current k-th best seeded as the next chunk's floor, so scores
and slots are bit for bit those of a loaded index; the `.tv` encoding
is untouched. A mapped index is read-only (`add`, `swap_remove`,
`calibrate`, `sync` refuse by name; `write` and `to_bytes` materialize
the layout on request), and a v5/v6 file is refused with the same
conversion advice `load` gives. Upstream's v8 container can also store a
planes-gated index's units as bit planes (any index at or past
`PLANES_MIN_VECTORS` whose geometry and host kernels qualify takes the
planes layout by default). The assembler turns such a unit's canonical,
host-independent planes back into sequential-blocked bytes (the
converter's `planes_canonical_to_packed` then `repack_seq` route) before
the shared transform, so a planes file serves mapped too; its scan runs
the classic kernels, so mapped scores and slots equal a classic-layout
load of the same file
(`planes_fork_tests.rs::a_{2,4}bit_planes_*_serves_mapped` pin this at
both widths, with a tail block and pending redo ops, under the test
override and under the stock threshold). The patch exists for a distributed
engine whose sealed shards and segments never change after they are
written: their images can then be served from the page cache instead
of a heap copy the size of the file, on every node. Because a file-backed
mapping is only sound while its storage remains unchanged, the mapped
constructors are `unsafe` and state that caller obligation explicitly;
sealed generations are the intended owner. `tests/mapped_image.rs` pins
the equality, oversized-k clamping, the read-only contract, the
resident-memory gate, and the legacy refusal.

Mapped top-k merges each chunk's already ordered candidates into the
already ordered global window in linear time, reusing one scratch buffer.
It does not re-sort an expanding candidate list per chunk; result windows
of 10,000 or more are an ordinary serving shape for the product.

Assembling a chunk costs many times what scoring it does, so a mapped scan
is as fast as a loaded one only over chunks that are still in memory. A
`ChunkCache` is the budget for keeping them, and
`TurboQuantIndex::load_mapped_shared` gives many images one budget, so a
server can bound all of its files together. Chunks are kept in fixed
8,192-row units whatever chunk size a scan asks for, assembled once when
several scans reach a cold one together, and never evicted while their image
is open: a scan reads front to back, so a least-recently-used cache one
chunk too small for an image would find nothing it kept. Past the budget
only the rows that did not fit are assembled again. `ChunkCache::stats`
reports the bytes used, the bytes every open image needs, and both kinds of
assembly. `tests/chunk_cache.rs` pins equal answers under every budget and
counts the assemblies.

**Bounded row-encoding reads.** `TurboQuantIndex::stored_rows` copies a row
range's bit-plane packed codes and per-vector scales out one 32-row block at
a time from whichever layout the index already holds — packed rows, the
classic or planes blocked cache, or mapped pages assembled outside the search
chunk cache — without materializing `packed_codes` or evicting active search
chunks. Callers verifying or compacting sealed segments read row transcripts
in bounded slices regardless of index size.

**One query alone answers as in a batch on aarch64.** Upstream's staged
2- and 4-bit search (#549, H102) quantised a lone query's sign tables to
32 steps on aarch64, so that its kernel could add eight lookups in a u8, and
kept 128 steps for batches. The shortlist and the 4-bit ranking then differed:
on 40,000 random rows the same query returned other ids alone than in a batch
from k = 10, and alone it missed more of the exact top k (1.18% against 0.83%
at 4 bits, k = 1,000). The patch builds the 128-step tables for both
(`build_sign_lut`) and makes `score_sign_block_neon` exact with them: byte
groups whose largest sums fit a u8 together are read as pairs
(`PairedSignLut`), and a block whose sums cannot reach the collector's floor
is given up before its last groups are read. On one thread a query now returns
its batch rows, ids and scores, bit for bit.
`src/planes_fork_tests.rs::staged_*_top_k_is_deterministic` and
`paired_sign_kernel` pin it; they only mean something on aarch64, where they
also run under `qemu-aarch64`. x86-64 is unchanged: it never had the coarse
tables.

**The 2- and 4-bit planes layout.** Upstream 1.1 searches a planes-gated
2- or 4-bit index in stages by default, scanning a sign plane for a
shortlist (`TURBOVEC_2BIT_PLANES=0` and `TURBOVEC_4BIT_PLANES=0` opt out)
and rescoring the best rows exactly. The floor cannot gate the sign scan,
whose scores are estimates, so on that path it applies to the exact
rescored rows: sub-floor entries become the usual `(NEG_INFINITY, -1)`
padding. Streaming over a planes cache slices sign and low regions via
`pack::planes_geom` and asks each chunk for every row, so the shortlist
covers the chunk and every emitted score is the exact rescore. Stored rows
read a planes cache through `planes_to_seq`. Mapped images are always
assembled in the classic layout. On the classic path the floor rides
upstream's own per-query starting thresholds (`seed`).
`src/planes_fork_tests.rs` pins 2- and 4-bit behavior against the classic
layout on hosts whose kernels read the layout (aarch64, or x86 with AVX-512
VBMI + VNNI).

**Exhaustive top-k over the planes layout.** Upstream 1.1 searches an
index whose cache is in the bit-plane layout in stages (sign-plane
shortlist, lower-plane ranking, exact rescore of the best): scores are
exact for the ids returned, the id set is approximate, and a single query
builds its shortlist differently on one thread than on a pool, so a serial
and a parallel caller can disagree at k >= 100. `SearchOptions::exhaustive`
(`with_exhaustive(true)`) runs such a search through the mapped top-k's
chunk loop instead, every row of each chunk exactly rescored (as the
streaming collector does) and merged into a global window, so ids and
scores equal the whole-index scan's bit for bit on any thread count. It is
a no-op on the classic layout and on mapped images, which are exhaustive
already. `src/planes_fork_tests.rs` pins the equality at 2 and 4 bits
(masks, seeded floors, k = 1 to past n) and pins what the staged default
does and does not keep stable across thread counts.

**The centre term survives an add.** A calibrated bit-plane index keeps
one number per row that the staged search's first pass needs. Upstream
drops all of them on every `add`, so the next search works them out over
the whole index again: with one-row adds beside searches, most of a
search's time. A row's number depends only on its own sign bits and on
weights an add does not change, so `add` now keeps them and computes the
new rows' alone. They are bit for bit what a rebuild gives, and results
are unchanged. A removal still drops them.

**CI toolchain install.** The fork's CI runs on Forgejo, whose
`ubuntu-latest` runner image has no Rust toolchain, unlike the
GitHub-hosted image upstream's workflows were written against. Every job
in `ci.yml`, `supply-chain.yml` and `mutants.yml` that runs cargo or
rustup therefore installs its toolchain with `dtolnay/rust-toolchain`
first: stable for the test and build jobs, the pinned clippy version for
Clippy, the declared `rust-version` for MSRV. The patch changes only
workflow files and their scripts. The `macos-14` and `windows-latest` jobs keep their
matrix entries; no fork runner serves those labels, so they wait for one.
That runner's job containers run as root, where two tests that need a
refusing directory cannot pass, so on Linux `.github/scripts/run_test.sh`
starts every test program, and pytest, as an unprivileged user. Forgejo does
not serve `upload-artifact` v4 and later, so the encode fingerprint is
uploaded and compared on GitHub only. The abi3 floor job takes Python 3.9
from uv, because `setup-python` has none for the runner's Ubuntu 26.04.

**aarch64 tests in CI.** With no arm64 runner on Forgejo, the `rust-aarch64`
job in `ci.yml` runs the suite under `qemu-aarch64`, so that the NEON kernels
are tested on every pull request and after every upstream sync.

## How they are used together

A coordinator fans a query out to N shard indexes, all calibrated
under one shared pair (upstream's explicit `calibrate`). In top-k
mode, each shard reports its k-th-best score upstream as its heap
fills; the coordinator tracks the maximum across shards and pushes it
back down, and every shard seeds its scan with that floor via
`initial_threshold`. In streaming mode, the coordinator owns k
outright: shards run `search_streaming` and emit above the relayed
floor, and per-shard top-k disappears entirely. Either way shards
prune against the best global knowledge available mid-query instead of
only their own progress, and the merged result — same calibration,
same score space — equals what one monolithic index would have
returned, exactly.

The same two primitives also make shards reorganizable offline: because
calibration is explicit and portable, a shard set can be split, merged,
or redistributed and rebuilt with the identical encoding, and the
results remain byte-for-byte consistent with the original.

## Repository map

| Repository | Role | Depends on |
|---|---|---|
| [RyanCodrai/turbovec](https://github.com/RyanCodrai/turbovec) | Upstream vector index library: 4-bit TurboQuant encoding, SIMD top-k search | — |
| [ai-pipestream/turbovec](https://github.com/ai-pipestream/turbovec), branch `main` (this repo) | Patch fork carrying the patches above, published on crates.io as [`pipestream-turbovec`](https://crates.io/crates/pipestream-turbovec) (library name `turbovec`; see AGENTS.md) | upstream `main` |
| [ai-pipestream/turbovec-grpc](https://github.com/ai-pipestream/turbovec-grpc) | Standalone single-node gRPC server for the upstream index, with client examples in Go, Java, Python, TypeScript, and Rust | fork branch `main` |
| [ai-pipestream/protomolt-search](https://github.com/ai-pipestream/protomolt-search) | Distributed hybrid search: sharded vector + BM25 nodes, coordinator with floor sharing, write-ahead log, offline resharding | fork branch `main` |
| [ai-pipestream/grpc-opennlp-analysis](https://github.com/ai-pipestream/grpc-opennlp-analysis) | Text-analysis sidecar: sentence/token spans, term vectors, static embeddings, served over gRPC | — |
