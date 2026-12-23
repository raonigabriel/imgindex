//! USearch vector indexes: pHash (`bit[64]`, Hamming) and SigLIP 2
//! semantic (`f32[768]`, cosine) embeddings, one per unique content,
//! keyed by the first 8 bytes of the content hash. Both indexes are
//! stored in ONE file (`image_index.safegraphs`) as a tiny length-
//! prefixed container of two serialized USearch buffers — the file
//! format is ours, the index format inside is USearch's.
//!
//! The semantic index is F16-quantized (measured on a real corpus —
//! 2,875 SigLIP 2 embeddings, 504 queries, exact ground truth:
//! recall@10 0.8696 vs 0.8700 for F32 at the same search effort, i.e.
//! statistically identical, at half the serialized size and lower query
//! latency; I8 measured −8.5pp and was rejected). Queries and adds take
//! f32 vectors; the engine converts on the fly.
//!
//! Search effort adapts to the index: the HNSW `ef` (expansion_search)
//! is min(max(N, 64), 2048) — on small indexes ef ≥ N visits the whole
//! graph (exact-equivalent within the graph), on huge ones latency stays
//! bounded (~a few ms). Measured at N=2875: default ef=64 recall 0.8696
//! → adaptive ef 0.9159 for ~+1 ms per query.
//!
//! Container versions: `IMGIDXVEC2` adds a semantic-quantization byte so
//! a file always carries its own layout. `IMGIDXVEC1` files (all
//! releases before this change, semantic = F32) are read transparently
//! and keep their F32 index until regenerated; new stores write v2.
//!
//! Self-healing: a missing or corrupt index file yields an empty store,
//! and the enrichment passes re-hash / re-embed every content that has a
//! live file on disk. No bookkeeping tables in SQLite.

use std::path::{Path, PathBuf};

use usearch::{b1x8, Index, IndexOptions, MetricKind, ScalarKind};

const VEC_DIMENSIONS: usize = 64; // bits for B1 quantization
const SEMANTIC_DIMENSIONS: usize = 768; // f32 SigLIP 2 embeddings

/// Quantization of NEW semantic indexes (see module docs for the
/// measurement that picked F16). Queries/adds are always f32 in Rust;
/// the engine converts against the index precision.
const SEMANTIC_QUANT: ScalarKind = ScalarKind::F16;

/// HNSW search effort (expansion_search / "ef") as a function of the
/// index size: exact-equivalent on small indexes, bounded latency on
/// huge ones. Measured: at N=2875 the default ef=64 scores recall@10
/// 0.87 while ef≥2048 scores 0.92 at ~1 ms/query — invisible next to
/// the model load every `--search` already pays.
fn adaptive_ef(n: usize) -> usize {
    n.clamp(64, 2048)
}

/// Container magic + section layout:
/// `IMGIDXVEC1 | u64 phash_len | phash_buf | u64 semantic_len | semantic_buf`
/// (legacy: semantic section is always F32), and
/// `IMGIDXVEC2 | u8 semantic_quant | u64 phash_len | phash_buf | u64 semantic_len | semantic_buf`
const MAGIC_V1: &[u8; 10] = b"IMGIDXVEC1";
const MAGIC_V2: &[u8; 10] = b"IMGIDXVEC2";

/// The one-byte semantic-quantization tags carried by v2 containers.
const QUANT_TAG_F32: u8 = 0;
const QUANT_TAG_F16: u8 = 1;
const QUANT_TAG_I8: u8 = 2;

fn quant_tag(quant: ScalarKind) -> u8 {
    match quant {
        ScalarKind::F32 => QUANT_TAG_F32,
        ScalarKind::F16 => QUANT_TAG_F16,
        ScalarKind::I8 => QUANT_TAG_I8,
        _ => 0xFF, // unreachable in this tool; v2 writers never emit it
    }
}

fn quant_from_tag(tag: u8) -> Option<ScalarKind> {
    match tag {
        QUANT_TAG_F32 => Some(ScalarKind::F32),
        QUANT_TAG_F16 => Some(ScalarKind::F16),
        QUANT_TAG_I8 => Some(ScalarKind::I8),
        _ => None,
    }
}

/// Serialized USearch index, living next to the SQLite database.
/// Both the pHash and the semantic embeddings live in this ONE file
/// (as two sections of our container format).
pub fn index_path(db_path: &Path) -> PathBuf {
    db_path.with_extension("safegraphs")
}

/// pHash index: Hamming over `bit[64]`.
fn new_phash_index() -> Result<Index, String> {
    let options = IndexOptions {
        dimensions: VEC_DIMENSIONS,
        metric: MetricKind::Hamming,
        quantization: ScalarKind::B1,
        ..Default::default()
    };
    let index = Index::new(&options).map_err(|e| format!("usearch init: {e}"))?;
    index.reserve(4096).map_err(|e| format!("usearch reserve: {e}"))?;
    Ok(index)
}

/// Semantic index: cosine over `f32[768]` SigLIP 2 embeddings, at the
/// given on-disk quantization (adds and queries stay f32 in Rust — the
/// engine converts against the index precision).
fn new_semantic_index(quant: ScalarKind) -> Result<Index, String> {
    let options = IndexOptions {
        dimensions: SEMANTIC_DIMENSIONS,
        metric: MetricKind::Cos,
        quantization: quant,
        ..Default::default()
    };
    let index = Index::new(&options).map_err(|e| format!("usearch init: {e}"))?;
    index.reserve(4096).map_err(|e| format!("usearch reserve: {e}"))?;
    Ok(index)
}

/// The USearch key for a content hash: its first 8 bytes (16 hex chars),
/// big-endian. The mapping back is `substr(content_hash, 1, 16) = hex(key)`.
pub fn key_of(content_hash: &str) -> Result<u64, String> {
    u64::from_str_radix(
        content_hash.get(..16).ok_or("content hash too short")?,
        16,
    )
    .map_err(|e| format!("bad content hash: {e}"))
}

fn key_hex(key: u64) -> String {
    format!("{key:016x}")
}

pub fn vector_of(perceptual_hash: i64) -> [b1x8; 8] {
    let bytes = perceptual_hash.to_be_bytes();
    std::array::from_fn(|i| b1x8(bytes[i]))
}

/// Both vector indexes plus their file. `None` = that index has no
/// embeddings yet (never generated, or an empty section was stored).
/// `semantic_quant` records the on-disk semantic quantization: a v2
/// container carries it, a legacy v1 file implies F32 — new indexes are
/// built with [`SEMANTIC_QUANT`], and whatever a file already holds is
/// preserved on reopen (never silently re-quantized).
pub struct VectorStore {
    path: PathBuf,
    pub phash: Option<Index>,
    pub semantic: Option<Index>,
    semantic_quant: ScalarKind,
}

impl VectorStore {
    /// Open the container file, or return an empty store when it doesn't
    /// exist. A corrupt/truncated file is treated as empty: the
    /// enrichment passes regenerate everything from live files.
    pub fn open(path: &Path) -> Result<Self, String> {
        if !path.exists() {
            return Ok(Self {
                path: path.to_path_buf(),
                phash: None,
                semantic: None,
                semantic_quant: SEMANTIC_QUANT,
            });
        }
        let bytes = std::fs::read(path).map_err(|e| format!("read index: {e}"))?;
        let (phash_buf, semantic_buf, semantic_quant) = match parse_container(&bytes) {
            Some(sections) => sections,
            None => {
                return Ok(Self {
                    path: path.to_path_buf(),
                    phash: None,
                    semantic: None,
                    semantic_quant: SEMANTIC_QUANT,
                });
            }
        };

        let phash = if phash_buf.is_empty() {
            None
        } else {
            let index = new_phash_index()?;
            index
                .load_from_buffer(&phash_buf)
                .map_err(|e| format!("usearch load (phash): {e}"))?;
            // A freshly loaded index has no spare capacity: adds of new
            // contents would fail. Grow it for future insertions.
            index.reserve(4096 + index.size()).map_err(|e| format!("usearch reserve: {e}"))?;
            Some(index)
        };
        let semantic = if semantic_buf.is_empty() {
            None
        } else {
            let index = new_semantic_index(semantic_quant)?;
            index
                .load_from_buffer(&semantic_buf)
                .map_err(|e| format!("usearch load (semantic): {e}"))?;
            index.reserve(4096 + index.size()).map_err(|e| format!("usearch reserve: {e}"))?;
            Some(index)
        };
        Ok(Self {
            path: path.to_path_buf(),
            phash,
            semantic,
            semantic_quant,
        })
    }

    /// Write both indexes back to the container file (atomically: temp
    /// file + rename). Absent indexes serialize as empty sections. The
    /// container is always v2: the semantic quantization byte reflects
    /// the index actually stored (a reopened legacy F32 file stays F32
    /// until regenerated — never silently re-quantized).
    pub fn save(&mut self) -> Result<(), String> {
        let mut out = Vec::with_capacity(64 * 1024);
        out.extend_from_slice(MAGIC_V2);
        out.push(quant_tag(self.semantic_quant));
        write_section(&mut out, &mut self.phash)?;
        write_section(&mut out, &mut self.semantic)?;
        let tmp = self.path.with_extension("safegraphs.tmp");
        std::fs::write(&tmp, &out).map_err(|e| format!("write index: {e}"))?;
        std::fs::rename(&tmp, &self.path).map_err(|e| format!("rename index: {e}"))?;
        Ok(())
    }

    fn ensure_phash(&mut self) -> &mut Index {
        if self.phash.is_none() {
            self.phash = Some(new_phash_index().expect("usearch init"));
        }
        self.phash.as_mut().expect("just created")
    }

    fn ensure_semantic(&mut self) -> &mut Index {
        if self.semantic.is_none() {
            self.semantic_quant = SEMANTIC_QUANT;
            self.semantic = Some(new_semantic_index(SEMANTIC_QUANT).expect("usearch init"));
        }
        self.semantic.as_mut().expect("just created")
    }

    pub fn phash_size(&self) -> usize {
        self.phash.as_ref().map_or(0, |i| i.size())
    }

    pub fn semantic_size(&self) -> usize {
        self.semantic.as_ref().map_or(0, |i| i.size())
    }

    /// The on-disk semantic quantization this store holds (F32 for
    /// legacy v1 files, [`SEMANTIC_QUANT`] for new stores). Test-only
    /// observation helper: the binary never needs to read it.
    #[cfg(test)]
    pub fn semantic_quant(&self) -> ScalarKind {
        self.semantic_quant
    }

    /// Legacy-F32 migration (feat/vector-recall): rebuild the semantic
    /// index as F16 in memory, preserving every (key, vector) pair found
    /// for `keys`. The vectors are already in RAM — this re-ENCODES them
    /// (f32→f16), it does not re-run any inference. No-op when the store
    /// is already [`SEMANTIC_QUANT`]. Returns how many vectors were
    /// migrated.
    pub fn quantize_semantic_f16(&mut self, keys: &[u64]) -> Result<usize, String> {
        if self.semantic_quant == SEMANTIC_QUANT {
            return Ok(0);
        }
        let Some(old) = &self.semantic else {
            self.semantic_quant = SEMANTIC_QUANT;
            return Ok(0);
        };
        let d = old.dimensions();
        let fresh = new_semantic_index(SEMANTIC_QUANT)?;
        fresh.reserve(old.size()).map_err(|e| format!("usearch reserve: {e}"))?;
        let mut migrated = 0usize;
        let mut buf = vec![0f32; d];
        for key in keys {
            let got = old.get(*key, &mut buf).unwrap_or(0);
            if got > 0 {
                fresh.add(*key, &buf).map_err(|e| format!("usearch add: {e}"))?;
                migrated += 1;
            }
        }
        self.semantic = Some(fresh);
        self.semantic_quant = SEMANTIC_QUANT;
        Ok(migrated)
    }

    /// O(1) key lookup via USearch. NOTE the wrapper asymmetry for B1
    /// vectors: `add` validates the buffer in bytes (8) while `get`
    /// validates it against `dimensions()` in bits (64) — hence the
    /// 64-byte probe buffer.
    pub fn phash_has(&self, content_hash: &str) -> bool {
        let Some(index) = &self.phash else { return false };
        let Ok(key) = key_of(content_hash) else { return false };
        let mut buf = vec![b1x8(0); VEC_DIMENSIONS];
        index.get(key, &mut buf).unwrap_or(0) > 0
    }

    pub fn phash_add(&mut self, content_hash: &str, perceptual_hash: i64) -> Result<(), String> {
        let key = key_of(content_hash)?;
        self.ensure_phash()
            .add(key, &vector_of(perceptual_hash))
            .map_err(|e| format!("usearch add: {e}"))
    }

    /// KNN over the semantic index, nearest first. Returns (key_hex, distance).
    /// The search effort adapts to the current index size (see
    /// [`adaptive_ef`]): applied here so it is always right, whatever
    /// the index lived through (loaded, appended, fresh).
    pub fn semantic_search(&self, embedding: &[f32], top: usize) -> Vec<(String, f32)> {
        let Some(index) = &self.semantic else { return Vec::new() };
        let ef = adaptive_ef(index.size());
        if index.expansion_search() != ef {
            index.change_expansion_search(ef);
        }
        let matches = match index.search(embedding, top) {
            Ok(m) => m,
            Err(_) => return Vec::new(),
        };
        matches
            .keys
            .iter()
            .zip(&matches.distances)
            .map(|(key, dist)| (key_hex(*key), *dist))
            .collect()
    }

    pub fn semantic_has(&self, content_hash: &str) -> bool {
        let Some(index) = &self.semantic else { return false };
        let Ok(key) = key_of(content_hash) else { return false };
        let mut buf = vec![0f32; SEMANTIC_DIMENSIONS];
        index.get(key, &mut buf).unwrap_or(0) > 0
    }

    pub fn semantic_add(&mut self, content_hash: &str, embedding: &[f32]) -> Result<(), String> {
        let key = key_of(content_hash)?;
        self.ensure_semantic()
            .add(key, embedding)
            .map_err(|e| format!("usearch add: {e}"))
    }

}

fn write_section(out: &mut Vec<u8>, index: &mut Option<Index>) -> Result<(), String> {
    let bytes = match index {
        Some(index) => {
            let tmp = std::env::temp_dir().join(format!(
                "imgindex_serialize_{}_{}",
                std::process::id(),
                std::time::SystemTime::now()
                    .duration_since(std::time::UNIX_EPOCH)
                    .unwrap_or_default()
                    .as_nanos()
            ));
            index
                .save(tmp.to_str().ok_or("non-utf8 temp path")?)
                .map_err(|e| format!("usearch save: {e}"))?;
            let bytes = std::fs::read(&tmp).map_err(|e| format!("read serialized index: {e}"))?;
            std::fs::remove_file(&tmp).ok();
            bytes
        }
        None => Vec::new(),
    };
    out.extend_from_slice(&(bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&bytes);
    Ok(())
}

/// Parse a container: legacy v1 (semantic = F32) or v2 (quant byte).
/// Returns (phash_buf, semantic_buf, semantic_quant).
fn parse_container(bytes: &[u8]) -> Option<(Vec<u8>, Vec<u8>, ScalarKind)> {
    let (magic_len, semantic_quant) = if bytes.starts_with(MAGIC_V1) {
        (MAGIC_V1.len(), ScalarKind::F32)
    } else if bytes.starts_with(MAGIC_V2) {
        let tag = *bytes.get(MAGIC_V2.len())?;
        (MAGIC_V2.len() + 1, quant_from_tag(tag)?)
    } else {
        return None;
    };
    if bytes.len() < magic_len + 16 {
        return None;
    }
    let mut pos = magic_len;
    let read_u64 = |at: usize| -> Option<u64> {
        Some(u64::from_le_bytes(
            bytes.get(at..at + 8)?.try_into().ok()?,
        ))
    };
    let phash_len = read_u64(pos)? as usize;
    pos += 8;
    let phash_end = pos.checked_add(phash_len)?;
    if phash_end > bytes.len() {
        return None;
    }
    let phash = bytes[pos..phash_end].to_vec();
    pos = phash_end;
    let semantic_len = read_u64(pos)? as usize;
    pos += 8;
    let semantic_end = pos.checked_add(semantic_len)?;
    if semantic_end > bytes.len() {
        return None;
    }
    let semantic = bytes[pos..semantic_end].to_vec();
    Some((phash, semantic, semantic_quant))
}

/// Recall-validation harness (run explicitly, never in normal test runs):
///   IMGINDEX_RECALL_CORPUS=/path/to/image_index.safegraphs \
///   cargo test --release recall_quantization_grid -- --ignored --nocapture
///
/// Loads a real corpus of SigLIP 2 embeddings (the corpus's sibling
/// image_index.db supplies the keys), embeds ~100 real text queries with
/// the SigLIP 2 text encoder, samples 400 image vectors as additional
/// queries, computes exact top-10 ground truth per query, then measures
/// recall@10 + mean query latency + serialized size for
/// {F32, F16, I8} × {default ef, 64, 128, 256, 512}. The table decides
/// the production quantization and search-expansion policy by number,
/// not by folklore.
#[cfg(test)]
mod recall_bench {
    use super::*;
    use crate::embed::{ensure_file, TextEmbedder, TEXT_FILE, TOKENIZER_FILE};
    use std::time::Instant;

    /// Deterministic xorshift64 — reproducible sampling, no rand dep.
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
    }

    /// ~100 realistic photo-search phrases, EN-majority (SigLIP 2's
    /// strongest language) with some PT — the real query distribution
    /// of `imgindex --search`.
    const TEXT_QUERIES: &[&str] = &[
        "a person smiling at the camera",
        "a group of friends",
        "a selfie in the mirror",
        "a child playing",
        "an elderly person",
        "a couple kissing",
        "a wedding photo",
        "a baby",
        "a dog",
        "a cat sleeping",
        "a bird on a branch",
        "a flower close up",
        "a mountain landscape",
        "a beach at sunset",
        "a snowy street",
        "a rainy day",
        "a night city skyline",
        "a plate of food",
        "pizza",
        "a cup of coffee",
        "a birthday cake",
        "a glass of wine",
        "a car parked",
        "a motorcycle",
        "a bicycle",
        "a bus",
        "an airplane wing from the window",
        "a train station",
        "a living room",
        "a bedroom",
        "a kitchen counter",
        "an office desk with a laptop",
        "a computer screen with code",
        "a chat conversation on a phone",
        "a screenshot of a social media app",
        "a meme with text",
        "a chart or graph",
        "a handwritten note",
        "a printed document page",
        "a map or navigation",
        "a qr code",
        "a receipt or invoice",
        "a concert crowd",
        "a soccer field",
        "people playing sports",
        "a swimming pool",
        "a forest trail",
        "a field of grass",
        "a blue sky with clouds",
        "city buildings",
        "a graffiti wall",
        "a store shelf",
        "a shopping bag",
        "hands holding a phone",
        "someone reading a book",
        "a painting on a wall",
        "a tattoo",
        "a person with sunglasses",
        "a person wearing a red shirt",
        "a man with a beard",
        "a woman with long hair",
        "two people hugging",
        "people at a restaurant table",
        "a bar counter",
        "food on a grill",
        "sushi",
        "fruits and vegetables",
        "a dessert",
        "a bottle of soda",
        "a sunrise over water",
        "a river",
        "a waterfall",
        "a desert",
        "clouds seen from an airplane",
        "the moon in the sky",
        "fireworks",
        "a christmas tree",
        "birthday candles",
        "a balloon",
        "a gift box",
        "a clock on a wall",
        "shoes on the floor",
        "a whiteboard with writing",
        "a stack of books",
        "a movie poster",
        "a video game screen",
        "a keyboard and mouse",
        "headphones",
        "a microphone",
        "uma pessoa sorrindo",
        "uma praia",
        "comida no prato",
        "um cachorro",
        "uma cidade de noite",
        "grupo de amigos",
        "selfie",
        "crianca brincando",
        "mulher de vestido",
        "homem de terno",
        "uma flor",
        "comida caseira",
        "uma foto de casamento",
        "print de conversa",
        "print da tela do celular",
    ];

    /// Exact top-k by cosine over the f32 corpus matrix. Returns the
    /// top-k rows, the k-th best similarity (the acceptance boundary for
    /// "loose recall") and every row's true similarity (to grade
    /// returned rows without rescanning).
    fn truth_top_k(
        matrix: &[f32],
        q: &[f32],
        n: usize,
        d: usize,
        k: usize,
        skip: Option<usize>,
    ) -> (Vec<usize>, f32, Vec<f32>) {
        let mut sims = vec![0f32; n];
        let mut scores: Vec<(f32, usize)> = (0..n)
            .filter(|i| Some(*i) != skip)
            .map(|i| {
                let row = &matrix[i * d..(i + 1) * d];
                let mut s = 0f32;
                for j in 0..d {
                    s += row[j] * q[j];
                }
                sims[i] = s;
                (s, i)
            })
            .collect();
        scores.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let top: Vec<usize> = scores.iter().take(k).map(|(_, i)| *i).collect();
        let kth = scores.get(k.saturating_sub(1)).map_or(f32::MIN, |(s, _)| *s);
        (top, kth, sims)
    }

    fn build_index(quant: ScalarKind, matrix: &[f32], n: usize, d: usize) -> Index {
        let options = IndexOptions {
            dimensions: d,
            metric: MetricKind::Cos,
            quantization: quant,
            ..Default::default()
        };
        let index = Index::new(&options).expect("usearch init");
        index.reserve(n).expect("usearch reserve");
        for i in 0..n {
            index
                .add(i as u64, &matrix[i * d..(i + 1) * d])
                .expect("usearch add");
        }
        index
    }

    /// Serialized size of an index (temp file + stat), like save() does.
    fn serialized_size(index: &mut Index) -> u64 {
        let tmp = std::env::temp_dir().join(format!(
            "imgindex_recall_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        index.save(tmp.to_str().expect("utf8 tmp")).expect("usearch save");
        let size = std::fs::metadata(&tmp).expect("stat").len();
        std::fs::remove_file(&tmp).ok();
        size
    }

    #[test]
    #[ignore = "explicit recall validation against a real corpus"]
    fn recall_quantization_grid() {
        let Some(corpus_path) = std::env::var("IMGINDEX_RECALL_CORPUS").ok() else {
            eprintln!("skipped: set IMGINDEX_RECALL_CORPUS to a *.safegraphs file (with its image_index.db sibling)");
            return;
        };
        let corpus_path = std::path::PathBuf::from(corpus_path);
        let started = Instant::now();

        // Corpus: semantic index + keys (from the sibling db's content
        // hashes — the same keys embed time derived via key_of).
        let store = VectorStore::open(&corpus_path).expect("open corpus");
        let index = store
            .semantic
            .as_ref()
            .expect("corpus has no semantic section");
        let d = index.dimensions();
        let conn = rusqlite::Connection::open_with_flags(
            corpus_path.with_extension("db"),
            rusqlite::OpenFlags::SQLITE_OPEN_READ_ONLY,
        )
        .expect("open sibling db");
        let keys: Vec<u64> = {
            let mut stmt = conn
                .prepare("SELECT DISTINCT substr(content_hash, 1, 16) FROM images")
                .expect("sql");
            let rows = stmt
                .query_map([], |r| r.get::<_, String>(0))
                .expect("sql")
                .filter_map(Result::ok);
            rows.map(|hex| u64::from_str_radix(&hex, 16).expect("hex key"))
                .collect()
        };
        let n = keys.len();
        assert!(n >= 100, "corpus too small for a meaningful grid: {n}");
        let mut matrix = vec![0f32; n * d];
        for (i, key) in keys.iter().enumerate() {
            let mut buf = vec![0f32; d];
            let got = index.get(*key, &mut buf).expect("usearch get");
            assert_eq!(got, 1, "key {key} missing from the semantic index");
            matrix[i * d..(i + 1) * d].copy_from_slice(&buf);
        }
        eprintln!(
            "corpus: {n} x {d} f32 ({:.1} MB raw) — loaded in {:?}",
            (n * d * 4) as f64 / 1e6,
            started.elapsed()
        );

        // Queries: ~100 real text embeddings + 400 sampled image vectors
        // (self-excluded from both truth and results — a self-match is
        // not retrieval).
        let text = ensure_file(TEXT_FILE).expect("text model");
        let tokenizer = ensure_file(TOKENIZER_FILE).expect("tokenizer");
        let mut embedder =
            TextEmbedder::new(&text.path, &tokenizer.path).expect("text embedder");
        let mut queries: Vec<(Vec<f32>, Option<usize>)> = Vec::new();
        let text_started = Instant::now();
        for q in TEXT_QUERIES {
            let v = embedder.embed_text(q).expect("embed text");
            assert_eq!(v.len(), d, "text embedding dimension mismatch");
            queries.push((v, None));
        }
        eprintln!(
            "text queries: {} embedded in {:?}",
            TEXT_QUERIES.len(),
            text_started.elapsed()
        );

        let mut rng = Rng(0x5EED_FA11 ^ 0xA5A5_5A5A);
        let mut image_qi: Vec<usize> = Vec::new();
        // sampling with contains() is O(q*n) but 400 items is trivial;
        // never demand more distinct indices than the corpus has
        let image_samples = 400.min(n);
        while image_qi.len() < image_samples {
            let i = (rng.next() % n as u64) as usize;
            if !image_qi.contains(&i) {
                image_qi.push(i);
            }
        }
        for &i in &image_qi {
            queries.push((matrix[i * d..(i + 1) * d].to_vec(), Some(i)));
        }
        let n_queries = queries.len();
        let truths: Vec<(Vec<usize>, f32, Vec<f32>)> = queries
            .iter()
            .map(|(q, skip)| truth_top_k(&matrix, q, n, d, 10, *skip))
            .collect();
        eprintln!(
            "queries: {n_queries} ({} text + {} image) — ground truth computed in {:?}",
            TEXT_QUERIES.len(),
            image_qi.len(),
            started.elapsed()
        );

        // Grid: quantization × search expansion. strict = exact top-10
        // membership; loose = returned row at least as similar as the
        // true 10th — both matter: strict counts rank-boundary swaps
        // among near-duplicate clusters as misses, loose does not.
        eprintln!(
            "\n{:6} {:>7} {:>10} {:>10} {:>10} {:>10} {:>7}",
            "quant", "ef", "recall10", "loose10", "ms/query", "serial MB", "vs f32"
        );
        let mut f32_baseline_size = 0u64;
        for (quant, label) in [
            (ScalarKind::F32, "f32"),
            (ScalarKind::F16, "f16"),
            (ScalarKind::I8, "i8"),
        ] {
            let build_started = Instant::now();
            let mut idx = build_index(quant, &matrix, n, d);
            let size = serialized_size(&mut idx);
            if quant == ScalarKind::F32 {
                f32_baseline_size = size;
            }
            eprintln!("{:6} built in {:?}", label, build_started.elapsed());
            for ef in [0usize, 64, 128, 256, 512, 1024, 2048, n] {
                if ef > 0 {
                    idx.change_expansion_search(ef);
                }
                let mut hits = 0usize;
                let mut loose = 0usize;
                let mut total = 0usize;
                let mut elapsed = std::time::Duration::ZERO;
                for (qi, (q, skip)) in queries.iter().enumerate() {
                    let t = Instant::now();
                    // Image queries are corpus rows: self (distance 0)
                    // always comes back, so over-fetch one neighbor and
                    // score the first ten NON-self results — the same
                    // pool the ground truth was built on. Text queries
                    // are not in the index: plain top-10.
                    let k = if skip.is_some() { 11 } else { 10 };
                    let matches = idx.search(q, k).expect("usearch search");
                    elapsed += t.elapsed();
                    let skip_key = skip.map(|i| i as u64);
                    let (truth, kth_sim, sims) = &truths[qi];
                    let truth_set: std::collections::HashSet<u64> =
                        truth.iter().map(|i| *i as u64).collect();
                    for key in
                        matches.keys.iter().filter(|key| Some(**key) != skip_key).take(10)
                    {
                        if truth_set.contains(key) {
                            hits += 1;
                        }
                        let row = *key as usize;
                        if sims[row] >= *kth_sim {
                            loose += 1;
                        }
                    }
                    total += truth.len();
                }
                let recall = hits as f64 / total.max(1) as f64;
                let loose_recall = loose as f64 / total.max(1) as f64;
                let ms = elapsed.as_secs_f64() * 1000.0 / n_queries as f64;
                let shown_ef = if ef == 0 {
                    format!("d={}", idx.expansion_search())
                } else {
                    format!("{ef}")
                };
                eprintln!(
                    "{:6} {:>7} {:>10.4} {:>10.4} {:>10.3} {:>10.2} {:>6.1}%",
                    label,
                    shown_ef,
                    recall,
                    loose_recall,
                    ms,
                    size as f64 / 1e6,
                    (size as f64 / f32_baseline_size as f64) * 100.0
                );
            }
        }
        eprintln!("\ntotal: {:?}", started.elapsed());
    }

    /// Latency probe at target scale. Synthetic data — latency scaling
    /// transfers, recall does not (real corpora are clustered). Builds
    /// an f16 index over N random 768-d vectors and measures ANN query
    /// time under the production policy (ef = min(max(N, 64), 2048))
    /// plus the engine's exact_search for reference.
    ///   IMGINDEX_RECALL_SYNTH_N=1000000 \
    ///   cargo test --release latency_at_scale -- --ignored --nocapture
    #[test]
    #[ignore = "explicit scale probe"]
    fn latency_at_scale() {
        let n: usize = std::env::var("IMGINDEX_RECALL_SYNTH_N")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1_000_000);
        let d = 768usize;
        let started = Instant::now();
        let mut rng = Rng(0x5CA1E);
        let options = IndexOptions {
            dimensions: d,
            metric: MetricKind::Cos,
            quantization: ScalarKind::F16,
            ..Default::default()
        };
        let index = Index::new(&options).expect("init");
        index.reserve(n).expect("reserve");
        // feed in 100k-row chunks so the generator never holds the whole
        // matrix in RAM
        let chunk = 100_000.min(n);
        let mut vec: Vec<f32> = Vec::with_capacity(chunk * d);
        let mut added = 0usize;
        let mut refill = |vec: &mut Vec<f32>| {
            vec.clear();
            vec.extend((0..chunk * d).map(|_| (rng.next() % 2000) as f32 / 1000.0 - 1.0));
        };
        refill(&mut vec);
        while added < n {
            let rows = chunk.min(n - added);
            for i in 0..rows {
                index
                    .add((added + i) as u64, &vec[i * d..(i + 1) * d])
                    .expect("add");
            }
            added += rows;
            refill(&mut vec);
        }
        eprintln!("built f16 index over {n} x {d} in {:?}", started.elapsed());

        let ef = n.clamp(64, 2048);
        index.change_expansion_search(ef);
        let mut rng = Rng(0xBEEF);
        let query: Vec<f32> = (0..d).map(|_| (rng.next() % 2000) as f32 / 1000.0 - 1.0).collect();
        index.search(&query, 10).expect("warmup search");
        let reps = 20;
        let t = Instant::now();
        for _ in 0..reps {
            index.search(&query, 10).expect("search");
        }
        let ann_ms = t.elapsed().as_secs_f64() * 1000.0 / reps as f64;
        eprintln!("N={n} ef={ef} — ANN query: {ann_ms:.2} ms (mean of {reps})");

        let t = Instant::now();
        index.exact_search(&query, 10).expect("exact search");
        let exact_ms = t.elapsed().as_secs_f64() * 1000.0;
        eprintln!("N={n} — engine exact_search (1 query, reference): {exact_ms:.1} ms");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn embedding(dominant: usize) -> Vec<f32> {
        let mut e = vec![0f32; SEMANTIC_DIMENSIONS];
        e[dominant] = 1.0;
        e
    }

    #[test]
    fn adaptive_ef_bounds() {
        // tiny indexes get ef ≥ N (whole-graph visits), huge ones get
        // the bounded cap
        assert_eq!(adaptive_ef(0), 64);
        assert_eq!(adaptive_ef(10), 64);
        assert_eq!(adaptive_ef(100), 100);
        assert_eq!(adaptive_ef(2048), 2048);
        assert_eq!(adaptive_ef(2875), 2048);
        assert_eq!(adaptive_ef(1_000_000), 2048);
    }

    #[test]
    fn f16_store_roundtrip_and_exact_nearest() {
        let dir = std::env::temp_dir().join(format!(
            "imgindex_vecsearch_test_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("image_index.safegraphs");

        let mut store = VectorStore::open(&path).unwrap();
        assert_eq!(store.semantic_size(), 0);
        // new stores carry the measured default quantization
        assert_eq!(store.semantic_quant(), SEMANTIC_QUANT);

        store.semantic_add("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1", &embedding(0)).unwrap();
        store.semantic_add("b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2", &embedding(1)).unwrap();
        store.save().unwrap();

        // the file is a v2 container tagged with the store's quantization
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(MAGIC_V2), "container must be IMGIDXVEC2");
        assert_eq!(bytes[10], quant_tag(SEMANTIC_QUANT));

        // reopen: everything survives, exact nearest first
        let store = VectorStore::open(&path).unwrap();
        assert_eq!(store.semantic_size(), 2);
        assert_eq!(store.semantic_quant(), SEMANTIC_QUANT);
        assert!(store.semantic_has("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1"));
        let hits = store.semantic_search(&embedding(0), 2);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, key_hex(key_of("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1").unwrap()));
        assert!(hits[0].1.abs() < 1e-3, "identical vector ~distance 0, got {}", hits[0].1);
        assert!(hits[1].1 > 0.9, "orthogonal vector ~distance 1, got {}", hits[1].1);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// Legacy v1 store migrates to F16 on quantize + save: same keys,
    /// same nearest-neighbor order, envelope leaves as v2 with tag F16.
    #[test]
    fn legacy_f32_migrates_to_f16_on_save() {
        let dir = std::env::temp_dir().join(format!(
            "imgindex_vecsearch_mig_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("image_index.safegraphs");

        // synthesize a legacy v1 (F32) store with two embeddings
        let legacy = new_semantic_index(ScalarKind::F32).unwrap();
        legacy.reserve(16).unwrap();
        let key_a = key_of("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1").unwrap();
        let key_b = key_of("b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2b2").unwrap();
        legacy.add(key_a, &embedding(0)).unwrap();
        legacy.add(key_b, &embedding(1)).unwrap();
        let tmp = dir.join("legacy_tmp.usearch");
        legacy.save(tmp.to_str().unwrap()).unwrap();
        let semantic = std::fs::read(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();

        let mut out: Vec<u8> = MAGIC_V1.to_vec();
        out.extend_from_slice(&0u64.to_le_bytes());
        out.extend_from_slice(&(semantic.len() as u64).to_le_bytes());
        out.extend_from_slice(&semantic);
        std::fs::write(&path, &out).unwrap();

        // open legacy (F32), migrate, save
        let mut store = VectorStore::open(&path).unwrap();
        assert_eq!(store.semantic_quant(), ScalarKind::F32);
        let migrated = store
            .quantize_semantic_f16(&[key_a, key_b])
            .unwrap();
        assert_eq!(migrated, 2);
        store.save().unwrap();

        // the file is now v2 with the F16 tag and HALF the size
        let bytes = std::fs::read(&path).unwrap();
        assert!(bytes.starts_with(MAGIC_V2));
        assert_eq!(bytes[10], quant_tag(SEMANTIC_QUANT));
        assert!(
            bytes.len() < out.len(),
            "f16 file should be smaller than f32: f16={} f32={}",
            bytes.len(),
            out.len()
        );
        let ratio = bytes.len() as f64 / out.len() as f64;
        assert!(
            ratio < 0.75,
            "f16/f32 ratio should be < 0.75: {ratio}"
        );

        // semantics survive: exact nearest first, keys preserved
        let store = VectorStore::open(&path).unwrap();
        assert_eq!(store.semantic_quant(), ScalarKind::F16);
        assert_eq!(store.semantic_size(), 2);
        assert!(store.semantic_has("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1"));
        let hits = store.semantic_search(&embedding(0), 2);
        assert_eq!(hits[0].0, key_hex(key_a));
        assert!(hits[0].1.abs() < 1e-2, "near-identical: {}", hits[0].1);

        std::fs::remove_dir_all(&dir).ok();
    }

    /// A legacy v1 container (all releases before quantization) opens
    /// transparently and keeps its F32 semantic index.
    #[test]
    fn legacy_v1_container_still_opens() {
        let dir = std::env::temp_dir().join(format!(
            "imgindex_vecsearch_v1_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap_or_default()
                .as_nanos()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("image_index.safegraphs");

        // synthesize a v1 file: MAGIC + phash section (empty) + semantic
        // section (F32 index, old releases' quantization)
        let legacy = new_semantic_index(ScalarKind::F32).unwrap();
        legacy.reserve(16).unwrap();
        legacy.add(key_of("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1").unwrap(), &embedding(0)).unwrap();
        let tmp = dir.join("legacy_tmp.usearch");
        legacy.save(tmp.to_str().unwrap()).unwrap();
        let semantic = std::fs::read(&tmp).unwrap();
        std::fs::remove_file(&tmp).ok();

        let mut out: Vec<u8> = MAGIC_V1.to_vec();
        out.extend_from_slice(&0u64.to_le_bytes()); // empty phash section
        out.extend_from_slice(&(semantic.len() as u64).to_le_bytes());
        out.extend_from_slice(&semantic);
        std::fs::write(&path, &out).unwrap();

        let store = VectorStore::open(&path).unwrap();
        assert_eq!(store.semantic_size(), 1);
        assert_eq!(store.semantic_quant(), ScalarKind::F32);
        assert!(store.semantic_has("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1"));
        let hits = store.semantic_search(&embedding(0), 1);
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].0, key_hex(key_of("a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1a1").unwrap()));

        std::fs::remove_dir_all(&dir).ok();
    }
}
