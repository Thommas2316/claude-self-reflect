pub mod code_rank;
pub mod cross_project;
pub mod decay;
pub mod rerank;

use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::hash::{Hash, Hasher};
use std::os::unix::fs::{FileExt as _, MetadataExt as _};
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use anyhow::{Context, Result};
use fs2::FileExt;
use memmap2::{Mmap, MmapOptions};
use serde::{Deserialize, Serialize};

/// A search result with score and ID.
#[derive(Debug, Clone)]
pub struct SearchResult {
    pub id: String,
    pub score: f32,
}

// ─── Flat int8 index ───
//
// Each index is two append-only files in the index directory:
//
//   <name>.q8v1.vec   N x 384 bytes   one int8-quantized, unit-scaled vector per record
//   <name>.q8v1.ids   N x 96 bytes    [len u8][id bytes, <= 91][1/|q| as f32 LE]
//
// The vector file is memory-mapped, so it lives in the page cache: it is shared by
// every csr-engine process on the host and the kernel can evict it under pressure.
// A search is an exact scan over the quantized vectors. At ~1M x 384 that is tens of
// milliseconds warm, and costs no heap.
//
// Records are only ever appended (under index.lock) or tombstoned in place by
// zeroing the id length byte. Files are never truncated or rewritten, so a mapping
// held by another process stays valid. A record counts once both files hold it;
// the vector is written first, so a crash leaves at worst an unreferenced tail that
// the next writer overwrites.
//
// Readers notice appends from other processes by comparing file lengths before a
// search, and extend their view.

const DIM: usize = 384;
const SLOT: usize = 96;
const MAX_ID: usize = SLOT - 1 - 4;
const VEC_EXT: &str = "q8v1.vec";
const IDS_EXT: &str = "q8v1.ids";
const MANIFEST_NAME: &str = "q8.manifest.json";
const MANIFEST_VERSION: u32 = 2;
/// Below this many records a scan stays on the calling thread.
const PARALLEL_THRESHOLD: usize = 50_000;

/// 128-bit key for an id. Process-local (never persisted); 0 is reserved for tombstones.
fn id_key(id: &str) -> u128 {
    let mut a = std::collections::hash_map::DefaultHasher::new();
    id.hash(&mut a);
    let mut b = std::collections::hash_map::DefaultHasher::new();
    0x9E37_79B9_7F4A_7C15u64.hash(&mut b);
    id.hash(&mut b);
    let k = ((a.finish() as u128) << 64) | b.finish() as u128;
    if k == 0 {
        1
    } else {
        k
    }
}

/// Quantize to int8 with a per-vector scale. Returns the vector and 1/|q|
/// (0.0 for a zero or non-finite vector, which then never scores above 0).
fn quantize(v: &[f32]) -> ([i8; DIM], f32) {
    let mut out = [0i8; DIM];
    let n = v.len().min(DIM);
    let max_abs = v[..n].iter().fold(0f32, |m, x| m.max(x.abs()));
    if !(max_abs.is_finite() && max_abs > 0.0) {
        return (out, 0.0);
    }
    let scale = 127.0 / max_abs;
    let mut sq = 0i64;
    for i in 0..n {
        let q = (v[i] * scale).round().clamp(-127.0, 127.0) as i8;
        out[i] = q;
        sq += (q as i64) * (q as i64);
    }
    if sq == 0 {
        return (out, 0.0);
    }
    (out, 1.0 / (sq as f32).sqrt())
}

#[inline(always)]
fn dot_i8(a: &[i8; DIM], b: &[i8; DIM]) -> i32 {
    let mut s = 0i32;
    for i in 0..DIM {
        s += (a[i] as i32) * (b[i] as i32);
    }
    s
}

/// Bounded top-k collector (keeps the k highest scores).
struct TopK {
    k: usize,
    floor: f32,
    items: Vec<(f32, usize)>,
}

impl TopK {
    fn new(k: usize, min_score: f32) -> Self {
        Self {
            k: k.max(1),
            floor: min_score,
            items: Vec::new(),
        }
    }

    #[inline(always)]
    fn push(&mut self, score: f32, pos: usize) {
        if score < self.floor {
            return;
        }
        self.items.push((score, pos));
        if self.items.len() >= self.k * 2 + 16 {
            self.shrink();
        }
    }

    fn shrink(&mut self) {
        if self.items.len() > self.k {
            let k = self.k;
            self.items
                .select_nth_unstable_by(k - 1, |a, b| b.0.total_cmp(&a.0));
            self.items.truncate(k);
            // Everything kept scores at least this; later pushes must beat it.
            let lowest = self.items.iter().fold(f32::INFINITY, |m, x| m.min(x.0));
            if lowest > self.floor {
                self.floor = lowest;
            }
        }
    }

    fn finish(mut self) -> Vec<(f32, usize)> {
        self.shrink();
        self.items
    }
}

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn scan_range_impl(
    vecs: &[i8],
    keys: &[u128],
    inv_norms: &[f32],
    offset: usize,
    query: &[i8; DIM],
    query_inv: f32,
    allowed: Option<&HashSet<u128>>,
    top: &mut TopK,
) {
    for (i, rec) in vecs.as_chunks::<DIM>().0.iter().enumerate() {
        let key = keys[i];
        if key == 0 {
            continue;
        }
        if let Some(a) = allowed {
            if !a.contains(&key) {
                continue;
            }
        }
        let score = dot_i8(rec, query) as f32 * inv_norms[i] * query_inv;
        top.push(score, offset + i);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[allow(clippy::too_many_arguments)]
unsafe fn scan_range_avx2(
    vecs: &[i8],
    keys: &[u128],
    inv_norms: &[f32],
    offset: usize,
    query: &[i8; DIM],
    query_inv: f32,
    allowed: Option<&HashSet<u128>>,
    top: &mut TopK,
) {
    scan_range_impl(
        vecs, keys, inv_norms, offset, query, query_inv, allowed, top,
    )
}

#[allow(clippy::too_many_arguments)]
fn scan_range(
    vecs: &[i8],
    keys: &[u128],
    inv_norms: &[f32],
    offset: usize,
    query: &[i8; DIM],
    query_inv: f32,
    allowed: Option<&HashSet<u128>>,
    top: &mut TopK,
) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: the CPU supports AVX2 (checked above).
            unsafe {
                scan_range_avx2(
                    vecs, keys, inv_norms, offset, query, query_inv, allowed, top,
                )
            };
            return;
        }
    }
    scan_range_impl(
        vecs, keys, inv_norms, offset, query, query_inv, allowed, top,
    )
}

/// The on-disk half of an index.
struct Disk {
    vec_path: PathBuf,
    vec_file: File,
    ids_file: File,
    map: Option<Mmap>,
    ino: u64,
}

impl Disk {
    fn open(dir: &Path, name: &str) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let vec_path = dir.join(format!("{name}.{VEC_EXT}"));
        let ids_path = dir.join(format!("{name}.{IDS_EXT}"));
        let open = |p: &Path| {
            OpenOptions::new()
                .read(true)
                .write(true)
                .create(true)
                .truncate(false)
                .open(p)
                .with_context(|| format!("open {}", p.display()))
        };
        let vec_file = open(&vec_path)?;
        let ids_file = open(&ids_path)?;
        let ino = vec_file.metadata()?.ino();
        Ok(Self {
            vec_path,
            vec_file,
            ids_file,
            map: None,
            ino,
        })
    }

    /// Number of complete records both files hold.
    fn committed(&self) -> usize {
        let v = self.vec_file.metadata().map(|m| m.len()).unwrap_or(0) as usize / DIM;
        let i = self.ids_file.metadata().map(|m| m.len()).unwrap_or(0) as usize / SLOT;
        v.min(i)
    }

    /// True when the path now names a different file than the one we hold open.
    fn replaced(&self) -> bool {
        match std::fs::metadata(&self.vec_path) {
            Ok(m) => m.ino() != self.ino,
            Err(_) => false,
        }
    }

    fn remap(&mut self, n: usize) -> Result<()> {
        self.map = if n == 0 {
            None
        } else {
            // SAFETY: the file is append-only and never truncated; we map only
            // committed records, which are immutable.
            Some(unsafe { MmapOptions::new().len(n * DIM).map(&self.vec_file)? })
        };
        Ok(())
    }

    fn vecs(&self) -> &[i8] {
        match &self.map {
            // SAFETY: u8 and i8 have the same size and alignment.
            Some(m) => unsafe { std::slice::from_raw_parts(m.as_ptr() as *const i8, m.len()) },
            None => &[],
        }
    }

    fn read_id(&self, pos: usize) -> Option<String> {
        let mut slot = [0u8; SLOT];
        self.ids_file
            .read_exact_at(&mut slot, (pos * SLOT) as u64)
            .ok()?;
        let len = slot[0] as usize;
        if len == 0 || len > MAX_ID {
            return None;
        }
        String::from_utf8(slot[1..1 + len].to_vec()).ok()
    }
}

fn encode_slot(id: &str, inv_norm: f32) -> [u8; SLOT] {
    let mut slot = [0u8; SLOT];
    let bytes = id.as_bytes();
    slot[0] = bytes.len() as u8;
    slot[1..1 + bytes.len()].copy_from_slice(bytes);
    slot[SLOT - 4..].copy_from_slice(&inv_norm.to_le_bytes());
    slot
}

#[derive(Default)]
struct Inner {
    disk: Option<Disk>,
    // Committed records (positions 0..base_keys.len()).
    base_keys: Vec<u128>,
    base_inv: Vec<f32>,
    // Records inserted by this process and not yet flushed.
    delta_vecs: Vec<i8>,
    delta_keys: Vec<u128>,
    delta_inv: Vec<f32>,
    delta_ids: Vec<String>,
    /// Base positions tombstoned in memory but not yet on disk.
    pending_tombstones: Vec<usize>,
    /// Keys of live records (base + delta).
    live: HashSet<u128>,
}

impl Inner {
    fn is_stale(&self) -> bool {
        match &self.disk {
            Some(d) => d.committed() != self.base_keys.len() || d.replaced(),
            None => false,
        }
    }

    /// Pick up records other processes appended since we last looked.
    fn refresh(&mut self) -> Result<()> {
        let Some(disk) = self.disk.as_mut() else {
            return Ok(());
        };
        if disk.replaced() {
            // The files were swapped for new ones: start the base over.
            let dir = disk
                .vec_path
                .parent()
                .unwrap_or(Path::new("."))
                .to_path_buf();
            let name = disk
                .vec_path
                .file_name()
                .and_then(|n| n.to_str())
                .and_then(|n| n.strip_suffix(&format!(".{VEC_EXT}")))
                .unwrap_or("index")
                .to_string();
            for k in self.base_keys.drain(..) {
                self.live.remove(&k);
            }
            self.base_inv.clear();
            self.pending_tombstones.clear();
            *disk = Disk::open(&dir, &name)?;
            for k in &self.delta_keys {
                if *k != 0 {
                    self.live.insert(*k);
                }
            }
        }
        let have = self.base_keys.len();
        let n = disk.committed();
        if n < have {
            anyhow::bail!(
                "index shrank on disk ({} -> {}); refusing to use it",
                have,
                n
            );
        }
        if n > have {
            let mut buf = vec![0u8; (n - have).min(8192) * SLOT];
            let mut pos = have;
            let mut appeared: HashSet<u128> = HashSet::new();
            let in_delta: HashSet<u128> = self
                .delta_keys
                .iter()
                .copied()
                .filter(|k| *k != 0)
                .collect();
            while pos < n {
                let take = (n - pos).min(8192);
                let bytes = &mut buf[..take * SLOT];
                disk.ids_file.read_exact_at(bytes, (pos * SLOT) as u64)?;
                for slot in bytes.as_chunks::<SLOT>().0 {
                    let len = slot[0] as usize;
                    let inv = f32::from_le_bytes([
                        slot[SLOT - 4],
                        slot[SLOT - 3],
                        slot[SLOT - 2],
                        slot[SLOT - 1],
                    ]);
                    let key = if len == 0 || len > MAX_ID {
                        0
                    } else {
                        match std::str::from_utf8(&slot[1..1 + len]) {
                            Ok(id) => id_key(id),
                            Err(_) => 0,
                        }
                    };
                    // The first record for an id is the one that counts; a repeat
                    // (in this batch, or of a record already in the base) is ignored.
                    let repeat = key != 0
                        && (!appeared.insert(key)
                            || (self.live.contains(&key) && !in_delta.contains(&key)));
                    let key = if repeat { 0 } else { key };
                    self.base_keys.push(key);
                    self.base_inv.push(inv);
                }
                pos += take;
            }
            // Drop delta records another process has already committed.
            if !self.delta_keys.is_empty() {
                let mut keep_vecs = Vec::with_capacity(self.delta_vecs.len());
                let mut keep_keys = Vec::new();
                let mut keep_inv = Vec::new();
                let mut keep_ids = Vec::new();
                for (i, k) in self.delta_keys.iter().enumerate() {
                    if !appeared.contains(k) {
                        keep_vecs.extend_from_slice(&self.delta_vecs[i * DIM..(i + 1) * DIM]);
                        keep_keys.push(*k);
                        keep_inv.push(self.delta_inv[i]);
                        keep_ids.push(std::mem::take(&mut self.delta_ids[i]));
                    }
                }
                self.delta_vecs = keep_vecs;
                self.delta_keys = keep_keys;
                self.delta_inv = keep_inv;
                self.delta_ids = keep_ids;
            }
            for k in &self.base_keys[have..] {
                if *k != 0 {
                    self.live.insert(*k);
                }
            }
            disk.remap(n)?;
        } else if disk.map.is_none() && n > 0 {
            disk.remap(n)?;
        }
        Ok(())
    }

    fn insert(&mut self, id: &str, embedding: &[f32]) -> bool {
        if id.is_empty() || id.len() > MAX_ID {
            tracing::warn!(
                id,
                "id cannot be indexed (empty or longer than {} bytes)",
                MAX_ID
            );
            return false;
        }
        let key = id_key(id);
        if !self.live.insert(key) {
            return false;
        }
        let (q, inv) = quantize(embedding);
        self.delta_vecs.extend_from_slice(&q);
        self.delta_keys.push(key);
        self.delta_inv.push(inv);
        self.delta_ids.push(id.to_string());
        true
    }

    fn remove(&mut self, id: &str) -> bool {
        let key = id_key(id);
        if !self.live.remove(&key) {
            return false;
        }
        if let Some(i) = self.delta_keys.iter().position(|k| *k == key) {
            self.delta_keys[i] = 0;
        }
        for (pos, k) in self.base_keys.iter_mut().enumerate() {
            if *k == key {
                *k = 0;
                self.pending_tombstones.push(pos);
            }
        }
        true
    }

    /// Tombstone every live record whose key is not in keep. Returns how many.
    fn retain(&mut self, keep: &HashSet<u128>) -> usize {
        let mut gone = 0;
        for (pos, k) in self.base_keys.iter_mut().enumerate() {
            if *k != 0 && !keep.contains(k) {
                self.live.remove(k);
                *k = 0;
                self.pending_tombstones.push(pos);
                gone += 1;
            }
        }
        for k in self.delta_keys.iter_mut() {
            if *k != 0 && !keep.contains(k) {
                self.live.remove(k);
                *k = 0;
                gone += 1;
            }
        }
        gone
    }

    fn is_dirty(&self) -> bool {
        self.delta_keys.iter().any(|k| *k != 0) || !self.pending_tombstones.is_empty()
    }

    /// Append the delta and write pending tombstones. Caller holds index.lock.
    fn flush(&mut self, dir: &Path, name: &str) -> Result<()> {
        let attached_here = match &self.disk {
            Some(d) => d.vec_path.parent() == Some(dir),
            None => false,
        };
        if !attached_here {
            if self.disk.is_some() {
                anyhow::bail!("index is attached to a different directory");
            }
            self.disk = Some(Disk::open(dir, name)?);
        }
        self.refresh()?;

        let n = self.base_keys.len();
        let live_delta: Vec<usize> = (0..self.delta_keys.len())
            .filter(|i| self.delta_keys[*i] != 0)
            .collect();
        let disk = self.disk.as_mut().expect("attached above");
        if !live_delta.is_empty() {
            let mut vec_bytes: Vec<u8> = Vec::with_capacity(live_delta.len() * DIM);
            let mut id_bytes: Vec<u8> = Vec::with_capacity(live_delta.len() * SLOT);
            for &i in &live_delta {
                vec_bytes.extend(
                    self.delta_vecs[i * DIM..(i + 1) * DIM]
                        .iter()
                        .map(|b| *b as u8),
                );
                id_bytes.extend_from_slice(&encode_slot(&self.delta_ids[i], self.delta_inv[i]));
            }
            // Vectors first: a record exists only once its id slot does.
            disk.vec_file.write_all_at(&vec_bytes, (n * DIM) as u64)?;
            disk.vec_file.sync_data()?;
            disk.ids_file.write_all_at(&id_bytes, (n * SLOT) as u64)?;
            disk.ids_file.sync_data()?;
            for &i in &live_delta {
                self.base_keys.push(self.delta_keys[i]);
                self.base_inv.push(self.delta_inv[i]);
            }
            disk.remap(n + live_delta.len())?;
        }
        self.delta_vecs = Vec::new();
        self.delta_keys = Vec::new();
        self.delta_inv = Vec::new();
        self.delta_ids = Vec::new();

        if !self.pending_tombstones.is_empty() {
            for pos in self.pending_tombstones.drain(..) {
                disk.ids_file.write_all_at(&[0u8], (pos * SLOT) as u64)?;
            }
            disk.ids_file.sync_data()?;
        }
        Ok(())
    }

    fn search(
        &self,
        query_vec: &[f32],
        limit: usize,
        min_score: f32,
        allowed: Option<&HashSet<u128>>,
    ) -> Vec<SearchResult> {
        if limit == 0 || self.live.is_empty() {
            return Vec::new();
        }
        let (query, query_inv) = quantize(query_vec);
        if query_inv == 0.0 {
            return Vec::new();
        }
        let n = self.base_keys.len();
        let base_vecs = self.disk.as_ref().map(|d| d.vecs()).unwrap_or(&[]);
        let n = n.min(base_vecs.len() / DIM);
        let limit = limit.min(self.live.len());

        let mut found: Vec<(f32, usize)> = Vec::new();
        let threads = if n >= PARALLEL_THRESHOLD {
            std::thread::available_parallelism()
                .map(|p| p.get())
                .unwrap_or(1)
                .min(8)
        } else {
            1
        };
        if n > 0 && threads > 1 {
            let per = n.div_ceil(threads);
            let keys = &self.base_keys;
            let inv = &self.base_inv;
            let query = &query;
            std::thread::scope(|s| {
                let handles: Vec<_> = (0..threads)
                    .filter_map(|t| {
                        let start = t * per;
                        if start >= n {
                            return None;
                        }
                        let end = (start + per).min(n);
                        Some(s.spawn(move || {
                            let mut top = TopK::new(limit, min_score);
                            scan_range(
                                &base_vecs[start * DIM..end * DIM],
                                &keys[start..end],
                                &inv[start..end],
                                start,
                                query,
                                query_inv,
                                allowed,
                                &mut top,
                            );
                            top.finish()
                        }))
                    })
                    .collect();
                for h in handles {
                    if let Ok(part) = h.join() {
                        found.extend(part);
                    }
                }
            });
        } else if n > 0 {
            let mut top = TopK::new(limit, min_score);
            scan_range(
                &base_vecs[..n * DIM],
                &self.base_keys[..n],
                &self.base_inv[..n],
                0,
                &query,
                query_inv,
                allowed,
                &mut top,
            );
            found.extend(top.finish());
        }
        if !self.delta_keys.is_empty() {
            let mut top = TopK::new(limit, min_score);
            scan_range(
                &self.delta_vecs,
                &self.delta_keys,
                &self.delta_inv,
                self.base_keys.len(),
                &query,
                query_inv,
                allowed,
                &mut top,
            );
            found.extend(top.finish());
        }

        found.sort_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        let base_len = self.base_keys.len();
        let mut seen: HashSet<u128> = HashSet::new();
        let mut results = Vec::with_capacity(limit.min(found.len()));
        for (score, pos) in found {
            if results.len() >= limit {
                break;
            }
            let (key, id) = if pos < base_len {
                (
                    self.base_keys[pos],
                    self.disk.as_ref().and_then(|d| d.read_id(pos)),
                )
            } else {
                let i = pos - base_len;
                (self.delta_keys[i], Some(self.delta_ids[i].clone()))
            };
            if let Some(id) = id {
                if seen.insert(key) {
                    results.push(SearchResult {
                        id,
                        score: score.min(1.0),
                    });
                }
            }
        }
        results
    }
}

/// One flat index (chunks or reflections).
struct FlatIndex {
    name: &'static str,
    inner: RwLock<Inner>,
}

impl FlatIndex {
    fn new(name: &'static str) -> Self {
        Self {
            name,
            inner: RwLock::new(Inner::default()),
        }
    }

    fn open(dir: &Path, name: &'static str) -> Result<Self> {
        let mut inner = Inner {
            disk: Some(Disk::open(dir, name)?),
            ..Inner::default()
        };
        inner.refresh()?;
        Ok(Self {
            name,
            inner: RwLock::new(inner),
        })
    }

    fn get_mut(&mut self) -> &mut Inner {
        self.inner.get_mut().unwrap_or_else(|e| e.into_inner())
    }

    fn read(&self) -> std::sync::RwLockReadGuard<'_, Inner> {
        self.inner.read().unwrap_or_else(|e| e.into_inner())
    }

    fn search(
        &self,
        query_vec: &[f32],
        limit: usize,
        min_score: f32,
        allowed: Option<&HashSet<u128>>,
    ) -> Vec<SearchResult> {
        let stale = self.read().is_stale();
        if stale {
            let mut w = self.inner.write().unwrap_or_else(|e| e.into_inner());
            if let Err(e) = w.refresh() {
                tracing::warn!(index = self.name, error = %e, "failed to refresh index view");
            }
        }
        self.read().search(query_vec, limit, min_score, allowed)
    }

    fn len(&self) -> usize {
        self.read().live.len()
    }

    fn contains(&self, id: &str) -> bool {
        self.read().live.contains(&id_key(id))
    }
}

/// Small sidecar recording the DB row counts at the last flush.
#[derive(Debug, Serialize, Deserialize)]
struct IndexManifest {
    version: u32,
    created_at: String,
    chunk_embeddings_expected: usize,
    reflection_embeddings_expected: usize,
}

/// Disk-backed vector search for chunks and reflections.
///
/// Vectors are int8-quantized and scanned exactly from a memory-mapped file
/// (see the notes on the flat index above). Scores are cosine similarity of
/// the quantized vectors, within about 0.01 of the f32 value.
pub struct SearchEngine {
    chunks: FlatIndex,
    reflections: FlatIndex,
}

impl SearchEngine {
    /// An in-memory engine. It becomes disk-backed on the first dump_to_disk.
    pub fn new(_estimated_size: usize) -> Self {
        Self {
            chunks: FlatIndex::new("chunks"),
            reflections: FlatIndex::new("reflections"),
        }
    }

    /// Open (or create) the index in dir. Costs one sequential read of the id
    /// files; the vectors are mapped, not read.
    pub fn open(dir: &Path) -> Result<Self> {
        std::fs::create_dir_all(dir)?;
        let _lock = shared_lock(dir);
        Ok(Self {
            chunks: FlatIndex::open(dir, "chunks")?,
            reflections: FlatIndex::open(dir, "reflections")?,
        })
    }

    pub fn insert_chunk(&mut self, id: String, embedding: Vec<f32>) {
        self.chunks.get_mut().insert(&id, &embedding);
    }

    pub fn insert_reflection(&mut self, id: String, embedding: Vec<f32>) {
        self.reflections.get_mut().insert(&id, &embedding);
    }

    /// Remove a reflection from search results (tombstoned; persisted on the next dump).
    pub fn remove_reflection(&mut self, id: &str) {
        self.reflections.get_mut().remove(id);
    }

    /// Check if a reflection ID exists in the index.
    pub fn has_reflection(&self, id: &str) -> bool {
        self.reflections.contains(id)
    }

    /// Check if a chunk ID is already present in the index.
    pub fn has_chunk(&self, id: &str) -> bool {
        self.chunks.contains(id)
    }

    /// Tombstone reflections that are not present in the given DB ID set.
    /// Returns the number removed.
    pub fn blank_orphan_reflections(&mut self, db_ids: &HashSet<&str>) -> usize {
        let keep: HashSet<u128> = db_ids.iter().map(|id| id_key(id)).collect();
        self.reflections.get_mut().retain(&keep)
    }

    /// Tombstone chunks that are not among the given DB IDs. Returns the number removed.
    pub fn blank_orphan_chunks<'a>(&mut self, db_ids: impl Iterator<Item = &'a str>) -> usize {
        let keep: HashSet<u128> = db_ids.map(id_key).collect();
        self.chunks.get_mut().retain(&keep)
    }

    /// Search chunk index. Returns results sorted by descending score.
    pub fn search_chunks(
        &self,
        query_vec: &[f32],
        limit: usize,
        min_score: f32,
    ) -> Vec<SearchResult> {
        self.chunks.search(query_vec, limit, min_score, None)
    }

    /// Search reflection index. Returns results sorted by descending score.
    pub fn search_reflections(
        &self,
        query_vec: &[f32],
        limit: usize,
        min_score: f32,
    ) -> Vec<SearchResult> {
        self.reflections.search(query_vec, limit, min_score, None)
    }

    /// Search chunk index but only return results whose IDs are in allowed_ids.
    /// The filter is applied during the scan, so the result is exact.
    pub fn search_chunks_filtered(
        &self,
        query_vec: &[f32],
        limit: usize,
        min_score: f32,
        allowed_ids: &HashSet<String>,
    ) -> Vec<SearchResult> {
        if allowed_ids.is_empty() {
            return Vec::new();
        }
        let allowed: HashSet<u128> = allowed_ids.iter().map(|id| id_key(id)).collect();
        self.chunks
            .search(query_vec, limit, min_score, Some(&allowed))
    }

    pub fn chunk_count(&self) -> usize {
        self.chunks.len()
    }

    pub fn reflection_count(&self) -> usize {
        self.reflections.len()
    }

    /// Whether the index has changes that are not on disk yet.
    pub fn is_dirty(&self) -> bool {
        self.chunks.read().is_dirty() || self.reflections.read().is_dirty()
    }

    // ─── Persistence ───

    /// Append unflushed records to the index files in dir and persist tombstones.
    /// Cost is proportional to what changed, not to the index size. An advisory
    /// lock (index.lock) serializes writers across processes.
    ///
    /// The DB row counts are recorded in a small manifest for load_from_disk.
    pub fn dump_to_disk(
        &mut self,
        dir: &Path,
        db_chunk_count: usize,
        db_reflection_count: usize,
    ) -> Result<()> {
        std::fs::create_dir_all(dir)?;
        let lock_file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(dir.join("index.lock"))?;
        lock_file
            .lock_exclusive()
            .map_err(|e| anyhow::anyhow!("failed to acquire index lock for dump: {}", e))?;

        let chunks_name = self.chunks.name;
        self.chunks
            .get_mut()
            .flush(dir, chunks_name)
            .context("chunk index flush failed")?;
        let reflections_name = self.reflections.name;
        self.reflections
            .get_mut()
            .flush(dir, reflections_name)
            .context("reflection index flush failed")?;

        let manifest = IndexManifest {
            version: MANIFEST_VERSION,
            created_at: chrono::Utc::now().to_rfc3339(),
            chunk_embeddings_expected: db_chunk_count,
            reflection_embeddings_expected: db_reflection_count,
        };
        let tmp_path = dir.join(format!("{MANIFEST_NAME}.{}.tmp", std::process::id()));
        std::fs::write(&tmp_path, serde_json::to_string(&manifest)?)?;
        std::fs::rename(&tmp_path, dir.join(MANIFEST_NAME))?;
        Ok(())
    }

    /// Load the index from dir. Returns None when there is no index there, or
    /// when the DB now holds fewer rows than at the last dump (rows were deleted,
    /// so the caller must reconcile). A DB that grew is fine: the caller inserts
    /// the missing rows.
    pub fn load_from_disk(
        dir: &Path,
        expected_chunks: usize,
        expected_reflections: usize,
    ) -> Option<Self> {
        let manifest_data = std::fs::read_to_string(dir.join(MANIFEST_NAME)).ok()?;
        let manifest: IndexManifest = serde_json::from_str(&manifest_data).ok()?;
        if manifest.version != MANIFEST_VERSION {
            tracing::info!(
                expected = MANIFEST_VERSION,
                found = manifest.version,
                "index cache version mismatch"
            );
            return None;
        }
        if expected_chunks < manifest.chunk_embeddings_expected
            || expected_reflections < manifest.reflection_embeddings_expected
        {
            tracing::info!("index cache holds rows the DB no longer has");
            return None;
        }
        match Self::open(dir) {
            Ok(engine) => Some(engine),
            Err(e) => {
                tracing::warn!(error = %e, "failed to open index");
                None
            }
        }
    }
}

/// Hold a shared advisory lock on index.lock while reading the id files.
fn shared_lock(dir: &Path) -> Option<File> {
    OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(dir.join("index.lock"))
        .ok()
        .and_then(|f| f.lock_shared().ok().map(|_| f))
}

/// Remove numbered HNSW files left behind by earlier releases
/// (e.g. chunks-7905.hnsw.data). The canonical chunks.hnsw.* files of a
/// pre-flat-index install are left alone so an older binary can still start.
pub fn cleanup_stale_index_files(dir: &Path) {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    let mut removed = 0usize;
    for entry in entries.flatten() {
        let name = entry.file_name().to_string_lossy().to_string();
        if (name.starts_with("chunks-") || name.starts_with("reflections-"))
            && (name.ends_with(".hnsw.data") || name.ends_with(".hnsw.graph"))
        {
            let _ = std::fs::remove_file(entry.path());
            removed += 1;
        }
    }
    if removed > 0 {
        tracing::info!(removed, "cleaned stale numbered HNSW files");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vec_for(seed: usize) -> Vec<f32> {
        (0..DIM)
            .map(|j| (((seed * 7919 + j * 31) as f32) * 0.013).sin())
            .collect()
    }

    fn cosine(a: &[f32], b: &[f32]) -> f32 {
        let dot: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
        let na: f32 = a.iter().map(|x| x * x).sum::<f32>().sqrt();
        let nb: f32 = b.iter().map(|x| x * x).sum::<f32>().sqrt();
        dot / (na * nb)
    }

    #[test]
    fn tiny_index_search_never_empty() {
        for i in 0..50 {
            let mut engine = SearchEngine::new(100);
            let v = vec_for(i);
            engine.insert_reflection(format!("r{i}"), v.clone());
            assert!(!engine.search_reflections(&v, 5, 0.1).is_empty());
            let mut engine2 = SearchEngine::new(100);
            engine2.insert_chunk(format!("c{i}"), v.clone());
            assert!(!engine2.search_chunks(&v, 5, 0.1).is_empty());
        }
    }

    #[test]
    fn removed_reflection_never_surfaces_and_threshold_holds() {
        let mut engine = SearchEngine::new(100);
        let a = vec_for(1);
        let b = vec_for(2);
        engine.insert_reflection("keep".into(), a.clone());
        engine.insert_reflection("gone".into(), b.clone());
        engine.remove_reflection("gone");
        let results = engine.search_reflections(&a, 5, 0.1);
        assert!(results.iter().any(|r| r.id == "keep"));
        assert!(!results.iter().any(|r| r.id == "gone"));
        assert!(engine.search_reflections(&a, 5, 1.01).is_empty());
        assert_eq!(engine.reflection_count(), 1);
    }

    #[test]
    fn quantized_scores_track_exact_cosine() {
        let mut engine = SearchEngine::new(100);
        let vecs: Vec<Vec<f32>> = (0..300).map(vec_for).collect();
        for (i, v) in vecs.iter().enumerate() {
            engine.insert_chunk(format!("c{i}"), v.clone());
        }
        let q = vec_for(1234);
        let results = engine.search_chunks(&q, 300, -1.0);
        assert_eq!(results.len(), 300);
        for r in &results {
            let i: usize = r.id[1..].parse().unwrap();
            let exact = cosine(&q, &vecs[i]);
            assert!(
                (r.score - exact).abs() < 0.02,
                "{}: quantized {} vs exact {}",
                r.id,
                r.score,
                exact
            );
        }
        // Top hit agrees with the exact ranking.
        let best = (0..300)
            .max_by(|a, b| cosine(&q, &vecs[*a]).total_cmp(&cosine(&q, &vecs[*b])))
            .unwrap();
        let top5: Vec<&str> = results.iter().take(5).map(|r| r.id.as_str()).collect();
        assert!(top5.contains(&format!("c{best}").as_str()));
    }

    #[test]
    fn filtered_search_is_exact() {
        let mut engine = SearchEngine::new(100);
        for i in 0..500 {
            engine.insert_chunk(format!("c{i}"), vec_for(i));
        }
        // Only one allowed id, far from the query: it must still be found.
        let allowed: HashSet<String> = ["c417".to_string()].into_iter().collect();
        let results = engine.search_chunks_filtered(&vec_for(3), 10, -1.0, &allowed);
        assert_eq!(results.len(), 1);
        assert_eq!(results[0].id, "c417");
    }

    #[test]
    fn dump_appends_and_reopen_sees_everything() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        let mut engine = SearchEngine::new(100);
        for i in 0..10 {
            engine.insert_chunk(format!("c{i}"), vec_for(i));
        }
        engine.dump_to_disk(dir, 10, 0).unwrap();
        let size_after_first = std::fs::metadata(dir.join("chunks.q8v1.vec"))
            .unwrap()
            .len();
        assert_eq!(size_after_first, 10 * DIM as u64);

        for i in 10..15 {
            engine.insert_chunk(format!("c{i}"), vec_for(i));
        }
        assert!(engine.is_dirty());
        engine.dump_to_disk(dir, 15, 0).unwrap();
        assert!(!engine.is_dirty());
        assert_eq!(
            std::fs::metadata(dir.join("chunks.q8v1.vec"))
                .unwrap()
                .len(),
            15 * DIM as u64
        );

        let loaded = SearchEngine::open(dir).unwrap();
        assert_eq!(loaded.chunk_count(), 15);
        let r = loaded.search_chunks(&vec_for(12), 1, 0.5);
        assert_eq!(r[0].id, "c12");
        assert!(loaded.has_chunk("c0") && !loaded.has_chunk("c99"));
    }

    #[test]
    fn reader_sees_records_another_engine_appended() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        let mut writer = SearchEngine::open(dir).unwrap();
        writer.insert_chunk("a".into(), vec_for(1));
        writer.dump_to_disk(dir, 1, 0).unwrap();

        let reader = SearchEngine::open(dir).unwrap();
        assert_eq!(reader.chunk_count(), 1);

        writer.insert_chunk("b".into(), vec_for(2));
        writer.dump_to_disk(dir, 2, 0).unwrap();

        // No reload: the next search picks the new record up.
        let r = reader.search_chunks(&vec_for(2), 1, 0.5);
        assert_eq!(r[0].id, "b");
        assert_eq!(reader.chunk_count(), 2);
    }

    #[test]
    fn two_writers_do_not_duplicate_or_lose_records() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        let mut one = SearchEngine::open(dir).unwrap();
        let mut two = SearchEngine::open(dir).unwrap();
        one.insert_chunk("shared".into(), vec_for(1));
        one.insert_chunk("only-one".into(), vec_for(2));
        two.insert_chunk("shared".into(), vec_for(1));
        two.insert_chunk("only-two".into(), vec_for(3));
        one.dump_to_disk(dir, 2, 0).unwrap();
        two.dump_to_disk(dir, 3, 0).unwrap();

        let fresh = SearchEngine::open(dir).unwrap();
        assert_eq!(fresh.chunk_count(), 3);
        assert_eq!(
            std::fs::metadata(dir.join("chunks.q8v1.vec"))
                .unwrap()
                .len(),
            3 * DIM as u64
        );
        let r = fresh.search_chunks(&vec_for(1), 10, 0.9);
        assert_eq!(r.iter().filter(|x| x.id == "shared").count(), 1);
    }

    #[test]
    fn orphan_chunks_are_tombstoned_and_stay_gone_after_reopen() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        let mut engine = SearchEngine::open(dir).unwrap();
        for i in 0..5 {
            engine.insert_chunk(format!("c{i}"), vec_for(i));
        }
        engine.dump_to_disk(dir, 5, 0).unwrap();
        let gone = engine.blank_orphan_chunks(["c0", "c1", "c3"].into_iter());
        assert_eq!(gone, 2);
        assert!(engine.is_dirty());
        engine.dump_to_disk(dir, 3, 0).unwrap();

        let fresh = SearchEngine::open(dir).unwrap();
        assert_eq!(fresh.chunk_count(), 3);
        assert!(!fresh.has_chunk("c2"));
        assert!(fresh
            .search_chunks(&vec_for(2), 5, -1.0)
            .iter()
            .all(|r| r.id != "c2"));
    }

    #[test]
    fn torn_tail_is_ignored_and_overwritten() {
        use std::io::Write;
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        let mut engine = SearchEngine::open(dir).unwrap();
        engine.insert_chunk("a".into(), vec_for(1));
        engine.dump_to_disk(dir, 1, 0).unwrap();
        drop(engine);
        // A writer died after appending a vector but before its id slot.
        let mut f = OpenOptions::new()
            .append(true)
            .open(dir.join("chunks.q8v1.vec"))
            .unwrap();
        f.write_all(&[7u8; DIM]).unwrap();
        drop(f);

        let mut engine = SearchEngine::open(dir).unwrap();
        assert_eq!(engine.chunk_count(), 1);
        engine.insert_chunk("b".into(), vec_for(2));
        engine.dump_to_disk(dir, 2, 0).unwrap();
        let fresh = SearchEngine::open(dir).unwrap();
        assert_eq!(fresh.chunk_count(), 2);
        assert_eq!(fresh.search_chunks(&vec_for(2), 1, 0.9)[0].id, "b");
    }

    #[test]
    fn load_allows_additive_drift_rejects_deletion() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        let mut engine = SearchEngine::new(100);
        for i in 0..5 {
            engine.insert_chunk(format!("c{i}"), vec_for(i));
        }
        engine.insert_reflection("r0".into(), vec_for(100));
        engine.dump_to_disk(dir, 5, 1).unwrap();
        assert!(SearchEngine::load_from_disk(dir, 5, 1).is_some());
        assert!(SearchEngine::load_from_disk(dir, 8, 3).is_some());
        assert!(SearchEngine::load_from_disk(dir, 4, 1).is_none());
        assert!(SearchEngine::load_from_disk(dir, 5, 0).is_none());
    }

    #[test]
    fn large_scan_uses_parallel_path_and_finds_exact_match() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        let mut engine = SearchEngine::open(dir).unwrap();
        let n = PARALLEL_THRESHOLD + 1234;
        for i in 0..n {
            engine.insert_chunk(format!("c{i}"), vec_for(i));
        }
        engine.dump_to_disk(dir, n, 0).unwrap();
        for probe in [0usize, n / 2, n - 1] {
            let r = engine.search_chunks(&vec_for(probe), 3, 0.5);
            assert_eq!(r[0].id, format!("c{probe}"));
            assert!(r[0].score > 0.99);
        }
    }

    #[test]
    fn cleanup_removes_numbered_keeps_base() {
        let tmp = tempfile::TempDir::new().unwrap();
        let dir = tmp.path();
        std::fs::write(dir.join("chunks-100.hnsw.data"), "old").unwrap();
        std::fs::write(dir.join("reflections-50.hnsw.graph"), "old").unwrap();
        std::fs::write(dir.join("chunks.hnsw.data"), "current").unwrap();
        cleanup_stale_index_files(dir);
        assert!(!dir.join("chunks-100.hnsw.data").exists());
        assert!(!dir.join("reflections-50.hnsw.graph").exists());
        assert!(dir.join("chunks.hnsw.data").exists());
        cleanup_stale_index_files(Path::new("/nonexistent/path"));
    }
}
