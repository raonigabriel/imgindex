//! SigLIP 2 model management and inference.
//!
//! Model: SigLIP 2 base patch32-256, static W8A8 quantization
//! generated locally on 2026-12-19 (not an upstream export):
//! SmoothQuant alpha=0.7 activation smoothing, then static QDQ
//! (per-channel int8 weights, calibrated int8 activations, MinMax
//! calibration on a COCO 2017 val subset), with MatMul output
//! requantization and attention MatMuls excluded — output
//! requantization was measured to destroy embedding quality, and
//! excluding it is what makes static W8A8 beat the previous q4f16
//! export on recall (COCO text-to-image R@1 62.0 vs 58.8), size
//! (416 vs 535 MB) and CPU speed, with embeddings cross-compatible
//! with the q4f16 index. Dynamic-int8 upstream exports, by contrast,
//! collapse (vision cosine 0.72 vs q4f16). One static graph serves
//! CPU x86_64/ARM64 and CUDA with mixable embeddings; RKNN was
//! measured NO-GO for this model.
//!
//! Three files live in the Hugging Face cache layout under
//! `models--raonigabriel--siglip2-base-patch32-256-static-w8a8`:
//!
//! - `onnx/vision_model_static.onnx` — image encoder
//! - `onnx/text_model_static.onnx`   — text encoder
//! - `tokenizer.json`                — SentencePiece tokenizer
//!
//! The files are hosted on Hugging Face under
//! `raonigabriel/siglip2-base-patch32-256-static-w8a8` (upload by the
//! maintainer; locally generated artifacts, not an upstream export),
//! so `--download-model` fetches them like any HF model. GPU
//! execution requires
//! enabling ort execution-provider cargo features and registering
//! them on the session (silent CPU fallback is ORT's behavior).

use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::sync::OnceLock;
use std::time::Instant;

use hf_hub::progress::{DownloadEvent, FileStatus, ProgressEvent, ProgressHandler};
use ort::environment::Environment;
use ort::session::{builder::GraphOptimizationLevel, Session, SessionOutputs};
use ort::value::Tensor;
use tokenizers::Tokenizer;

/// ort rc.14+: exactly one ORT environment per process; every session
/// builder takes it. Created lazily on the first session.
static ORT_ENV: OnceLock<Environment> = OnceLock::new();

/// What fetching one model file ended up doing — the per-file verdict
/// the CLI prints so headless runs (cron, agents) can tell whether
/// anything left the machine.
pub struct FetchedFile {
    /// Repo-relative path, e.g. `onnx/vision_model_static.onnx`.
    pub repo_file: String,
    /// Resolved snapshot path inside the Hugging Face cache.
    pub path: PathBuf,
    /// `Some((bytes, seconds))` when a download happened, `None` when
    /// the file was already cached.
    pub downloaded: Option<(u64, f32)>,
}

/// Print one line per fetched file plus where the repo lives in the
/// cache. Plain, append-only, no cursor games — safe for logs and pipes.
pub fn report_fetched(files: &[FetchedFile]) {
    for f in files {
        match &f.downloaded {
            Some((bytes, secs)) => println!(
                "  model: {} — downloaded {} in {:.1}s",
                f.repo_file,
                fmt_bytes(*bytes),
                secs
            ),
            None => println!("  model: {} — cached", f.repo_file),
        }
    }
    // The three files share one snapshot dir (…/snapshots/<commit>);
    // surface it once so users know exactly where the bytes landed.
    if let Some(dir) = files.first().and_then(|f| snapshot_dir(&f.path)) {
        println!("  model location: {}", dir.display());
    }
}

/// …/snapshots/<commit> for a file resolved inside the HF cache.
fn snapshot_dir(path: &Path) -> Option<&Path> {
    let mut prev = path;
    for ancestor in path.ancestors().skip(1) {
        if ancestor.file_name().and_then(|n| n.to_str()) == Some("snapshots") {
            return Some(prev);
        }
        prev = ancestor;
    }
    None
}

/// Live feedback for model downloads: hf-hub fires per-file deltas and
/// xet batch totals at ~10 Hz; we condense them to one "downloading"
/// line when real bytes start moving plus one line per 10% milestone.
/// Plain text only — no colors, no cursor rewriting, cron/pipe safe.
/// Cache hits emit only a terminal event with no bytes moved: they
/// print nothing here (the cached/downloaded verdict comes from
/// `ensure_file`'s result).
struct ModelDownloadProgress {
    default_label: String,
    state: Mutex<DownloadState>,
}

#[derive(Default)]
struct DownloadState {
    default_label: String,
    started: Option<Instant>,
    label: String,
    done: u64,
    total: u64,
    moved: bool,
    /// Highest 10%-milestone printed so far (0-9).
    milestone: u8,
}

impl ProgressHandler for ModelDownloadProgress {
    fn on_progress(&self, event: &ProgressEvent) {
        let ProgressEvent::Download(ev) = event else { return };
        let mut st = self.state.lock().expect("download progress poisoned");
        if st.default_label.is_empty() {
            st.default_label = self.default_label.clone();
        }
        match ev {
            DownloadEvent::Start { .. } => {} // per-file lines carry the detail
            DownloadEvent::Progress { files } => {
                // Single-file downloads here: surface whichever file the
                // delta talks about (the one with the largest total wins).
                let Some(f) = files.iter().max_by_key(|f| f.total_bytes) else {
                    return;
                };
                if f.status == FileStatus::Complete && f.total_bytes == 0 {
                    return; // fast-path cache-hit signal, not a transfer
                }
                if st.note(&f.filename, f.bytes_completed, f.total_bytes) {
                    println!(
                        "  model: {} — downloading {} …",
                        st.display_label(),
                        if st.total > 0 {
                            fmt_bytes(st.total)
                        } else {
                            "…".to_string()
                        }
                    );
                }
            }
            DownloadEvent::AggregateProgress {
                bytes_completed,
                total_bytes,
                ..
            } => {
                if st.note("download", *bytes_completed, *total_bytes) {
                    println!(
                        "  model: {} — downloading {} …",
                        st.display_label(),
                        if st.total > 0 {
                            fmt_bytes(st.total)
                        } else {
                            "…".to_string()
                        }
                    );
                }
            }
            DownloadEvent::Complete => {
                // The outcome line ("downloaded"/"cached") is printed by
                // the caller from `FetchedFile`. Do NOT reset the state
                // here: `ensure_file` reads `moved`/totals after send()
                // returns to build that verdict, and each call gets its
                // own handler instance anyway.
            }
        }
        // 10%-milestone lines: deterministic, append-only, at most nine
        // per file (100% is covered by the caller's "downloaded" line).
        if st.total == 0 || st.done == 0 {
            return;
        }
        let decade = (100 * st.done / st.total) as u8 / 10;
        if decade > st.milestone && decade < 10 {
            st.milestone = decade;
            println!(
                "  model: {} — {}% ({}/{})",
                st.display_label(),
                decade * 10,
                fmt_bytes(st.done),
                fmt_bytes(st.total)
            );
        }
    }
}

impl DownloadState {
    /// Records one progress delta; returns true on the first real
    /// transfer event (the "downloading …" announcement).
    fn note(&mut self, label: &str, done: u64, total: u64) -> bool {
        if done == 0 && total == 0 {
            return false; // preflight / chunk-resolution placeholder
        }
        let first = !self.moved;
        self.moved = true;
        self.label = label.to_string();
        self.done = done;
        self.total = total;
        if first {
            self.started = Some(Instant::now());
        }
        first
    }

    /// The file's repo path when known, falling back to whatever the
    /// events called it ("download" for xet aggregates).
    fn display_label(&self) -> &str {
        match self.label.as_str() {
            "" | "download" => &self.default_label,
            other => other,
        }
    }
}

/// Human-readable byte count: MB below 1 GiB, GB from there on.
fn fmt_bytes(bytes: u64) -> String {
    let mb = bytes as f64 / (1024.0 * 1024.0);
    if mb < 1024.0 {
        format!("{mb:.1} MB")
    } else {
        format!("{:.2} GB", mb / 1024.0)
    }
}

fn ort_environment() -> Result<Environment, String> {
    if let Some(env) = ORT_ENV.get() {
        return Ok(env.clone());
    }
    let env = ort::init().build().map_err(|e| format!("ort init: {e}"))?;
    let _ = ORT_ENV.set(env.clone());
    Ok(env)
}

/// Paths inside the local static-model cache entry.
pub const VISION_FILE: &str = "onnx/vision_model_static.onnx";
pub const TEXT_FILE: &str = "onnx/text_model_static.onnx";
pub const TOKENIZER_FILE: &str = "tokenizer.json";

/// The text tower pads/truncates to 64 tokens.
const TEXT_MAX_TOKENS: usize = 64;

/// Repo the model files come from (hosted on Hugging Face since
/// 2026-12-19; the local-cache shortcut in `ensure_file` still
/// resolves manually populated cache entries under this name).
const REPO_ORG: &str = "raonigabriel";
const REPO_NAME: &str = "siglip2-base-patch32-256-static-w8a8";

fn models_dir() -> PathBuf {
    let home = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
    home.join(".cache").join("imgindex").join("models")
}

/// Remove the pre-0.13 model cache (our own `~/.cache/imgindex/models`
/// directory). The model now lives in the official Hugging Face cache,
/// shared with `hf download`, transformers, and every other HF client.
fn cleanup_legacy_model_cache() {
    let dir = models_dir();
    let mut removed = false;
    if let Ok(entries) = std::fs::read_dir(&dir) {
        for entry in entries.filter_map(Result::ok) {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("siglip2-base-patch32-256-vision-")
                && std::fs::remove_file(entry.path()).is_ok()
            {
                removed = true;
            }
        }
        if removed {
            std::fs::remove_dir(&dir).ok(); // only succeeds when empty
        }
    }
    if removed {
        println!(
            "  removed legacy model cache at {} (model moved to the official Hugging Face cache)",
            dir.display()
        );
    }
}

/// Resolve one repo file through the Hugging Face cache: returns the
/// resolved snapshot path plus whether a download was required. The
/// progress handler is shared between the client call and this check,
/// so the cached/downloaded verdict is exact, not inferred from
/// mtimes. Content-addressed, with on-disk locking — concurrent
/// fetches deduplicate. Downloads print "downloading …" +
/// 10%-milestone lines (see `ModelDownloadProgress`); cache hits are
/// silent here.
pub fn ensure_file(repo_file: &str) -> Result<FetchedFile, String> {
    // Local static model: resolve straight from the HF-cache layout
    // without contacting the Hub when already cached.
    if let Some(home) = std::env::var_os("HOME") {
        let base = PathBuf::from(home)
            .join(".cache/huggingface/hub")
            .join(format!("models--{REPO_ORG}--{REPO_NAME}"));
        if let Ok(sha) = std::fs::read_to_string(base.join("refs/main")) {
            let path = base.join("snapshots").join(sha.trim()).join(repo_file);
            if path.exists() {
                return Ok(FetchedFile {
                    repo_file: repo_file.to_string(),
                    path,
                    downloaded: None,
                });
            }
        }
    }
    let client = hf_hub::HFClientSync::new().map_err(|e| format!("hf client: {e}"))?;
    let progress = Arc::new(ModelDownloadProgress {
        default_label: repo_file.to_string(),
        state: Mutex::new(DownloadState::default()),
    });
    let path = client
        .model(REPO_ORG, REPO_NAME)
        .download_file()
        .filename(repo_file)
        .progress(Arc::clone(&progress))
        .send()
        .map_err(|e| format!("hf download ({repo_file}): {e}"))?;
    let downloaded = {
        let st = progress.state.lock().expect("download progress poisoned");
        if st.moved {
            Some((
                st.total.max(st.done),
                st.started
                    .map(|s| s.elapsed().as_secs_f32())
                    .unwrap_or(0.0),
            ))
        } else {
            None
        }
    };
    Ok(FetchedFile {
        repo_file: repo_file.to_string(),
        path,
        downloaded,
    })
}

/// Make sure all three model files are present in the HF cache. Runs the
/// legacy-cache cleanup; repeated calls are cache hits. Returns the
/// per-file outcomes for the CLI to report.
pub fn ensure_models() -> Result<Vec<FetchedFile>, String> {
    cleanup_legacy_model_cache();
    Ok(vec![
        ensure_file(VISION_FILE)?,
        ensure_file(TEXT_FILE)?,
        ensure_file(TOKENIZER_FILE)?,
    ])
}

fn l2_normalize(v: &mut [f32]) {
    let norm = v.iter().map(|x| *x * *x).sum::<f32>().sqrt();
    if norm > 0.0 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// ORT intra-op thread count, chosen from CPU topology.
///
/// Measured: hyperthreading past physical cores hurts (Xeon
/// 12c/24t: 12 threads fastest, 16/24 slower) and ARM big.LITTLE
/// hurts when little cores join (RK3588 4xA76+4xA55: 4 threads
/// beat 8 by a lot). So: count physical cores from Linux sysfs
/// topology (`core_id`/`package_id` pairs); on heterogeneous ARM,
/// count only cores at the maximum `cpuinfo_max_freq` (the big
/// cluster). Cap at 16 — embedding one image stops scaling well
/// before that. `IMGINDEX_THREADS` overrides everything. The
/// choice and its reason are logged once to stderr.
///
/// Follow-up design (not implemented): autotune on first
/// `--generate-embeddings` by timing a few candidate counts on the
/// first images and caching the winner next to the index. The
/// heuristic below covers the measured cases without that
/// complexity.
fn intra_threads() -> usize {
    use std::sync::OnceLock;
    static CHOICE: OnceLock<usize> = OnceLock::new();
    *CHOICE.get_or_init(|| {
        if let Ok(v) = std::env::var("IMGINDEX_THREADS")
            && let Ok(n) = v.parse::<usize>()
            && n >= 1
        {
            eprintln!("ort threads: {n} (IMGINDEX_THREADS)");
            return n;
        }
        let (n, why) = detect_threads();
        eprintln!("ort threads: {n} ({why})");
        n
    })
}

fn detect_threads() -> (usize, String) {
    let logical = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    // Heterogeneous ARM: cores at max frequency = big cluster.
    let freqs: Vec<u64> = (0..logical)
        .filter_map(|i| {
            std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{i}/cpufreq/cpuinfo_max_freq"
            ))
            .ok()
            .and_then(|t| t.trim().parse::<u64>().ok())
        })
        .collect();
    if freqs.len() == logical
        && let Some(&max) = freqs.iter().max()
    {
        let big = freqs.iter().filter(|&&f| f == max).count();
        if big >= 1 && big < logical {
            return (big, format!("big cluster: {big} of {logical} cores at max freq"));
        }
    }
    // Physical cores from sysfs topology: unique (package, core).
    let mut pairs = std::collections::HashSet::new();
    for i in 0..logical {
        let base = format!("/sys/devices/system/cpu/cpu{i}/topology");
        let core = std::fs::read_to_string(format!("{base}/core_id"));
        let pkg = std::fs::read_to_string(format!("{base}/physical_package_id"));
        if let (Ok(c), Ok(p)) = (core, pkg) {
            pairs.insert((p.trim().to_string(), c.trim().to_string()));
        }
    }
    if !pairs.is_empty() && pairs.len() <= logical {
        let n = pairs.len().min(16);
        return (n, format!("{} physical cores, {logical} logical", pairs.len()));
    }
    let n = logical.min(16);
    (n, format!("{logical} logical cores, topology unavailable"))
}

fn new_session(model_path: &Path) -> Result<Session, String> {
    new_session_with_threads(model_path, intra_threads())
}

/// Same, with an explicit intra-op thread count — the pipeline runs K
/// sessions x 1-2 threads instead of one session x all cores (measured:
/// a single session saturates ~3 cores on batch 1; several small
/// sessions use the machine far better).
fn new_session_with_threads(model_path: &Path, intra: usize) -> Result<Session, String> {
    Session::builder(&ort_environment()?)
        .map_err(|e| format!("ort builder: {e}"))?
        .with_optimization_level(GraphOptimizationLevel::Level3)
        .map_err(|e| format!("ort optimization: {e}"))?
        .with_intra_threads(intra.max(1))
        .map_err(|e| format!("ort threads: {e}"))?
        .commit_from_file(model_path)
        .map_err(|e| format!("ort load ({}): {e}", model_path.display()))
}

/// Pull a 768-dim embedding out of a session output: use the vector
/// as-is when the output is [1, D]; mean-pool over the token axis when
/// it is [1, seq, D]; then L2-normalize.
fn finish_embedding(
    outputs: &SessionOutputs<'_>,
) -> Result<Vec<f32>, String> {
    // The trained projection head wins: SigLIP exports expose
    // pooler_output [1, D] next to the raw last_hidden_state [1, seq, D].
    // Mean-pooling hidden states would give untrained vectors.
    if let Some(v) = outputs.get("pooler_output") {
        let (shape, data) = v
            .try_extract_tensor::<f32>()
            .map_err(|e| format!("ort output: {e}"))?;
        return Ok(finish(shape.to_vec(), data));
    }
    for (name, value) in outputs.iter() {
        if name.contains("embeds") {
            let (shape, data) = value
                .try_extract_tensor::<f32>()
                .map_err(|e| format!("ort output: {e}"))?;
            return Ok(finish(shape.to_vec(), data));
        }
    }
    let (shape, data) = outputs[0]
        .try_extract_tensor::<f32>()
        .map_err(|e| format!("ort output: {e}"))?;
    Ok(finish(shape.to_vec(), data))
}

fn finish(shape: Vec<i64>, data: &[f32]) -> Vec<f32> {
    let mut embedding: Vec<f32> = if shape.len() == 3 {
        let seq = shape[1] as usize;
        let dims = shape[2] as usize;
        let mut pooled = vec![0f32; dims];
        for t in 0..seq {
            for d in 0..dims {
                pooled[d] += data[t * dims + d];
            }
        }
        for x in pooled.iter_mut() {
            *x /= seq as f32;
        }
        pooled
    } else {
        data.to_vec()
    };
    l2_normalize(&mut embedding);
    embedding
}

/// Side length of the SigLIP 2 vision input (shortest edge / crop).
const VISION_INPUT_SIZE: usize = 256;

/// Preprocessed SigLIP 2 vision input, ready for the ORT session: the
/// CHW float tensor produced by the [Preprocessor] and consumed by the
/// [InferSession]. Plain data on purpose — this is the blob that
/// crosses queues in the pipeline (~786 KB); ORT types stay inside the
/// inference stage.
pub type VisionTensor = Vec<f32>;

/// CPU-only preprocessing: raw bytes -> decoded pixels (transient, never
/// leaves this stage) -> resized/cropped -> CHW normalized tensor. No
/// ORT state, so instances cost nothing and N workers scale linearly.
pub struct Preprocessor;

impl Preprocessor {
    pub fn new() -> Result<Self, String> {
        Ok(Self)
    }

    /// SigLIP 2 preprocessing from raw image bytes: decode from memory,
    /// center-crop to a square (crop FIRST: the resize output stays
    /// 256x256 for any aspect ratio — a resize of the full padded frame
    /// could allocate gigabytes on extreme strips), scale to [0,1],
    /// normalize with mean/std 0.5 (the OpenCLIP-style normalization
    /// SigLIP models are trained with). Output is a CHW float tensor.
    /// The decoded pixel buffer (tens of MB for a camera photo) is
    /// transient HERE and never escapes — only the 786 KB tensor
    /// crosses queues.
    pub fn preprocess_bytes(&self, bytes: &[u8]) -> Result<VisionTensor, String> {
        let input_size = VISION_INPUT_SIZE;
        // Anti-decompression-bomb guard: the decoder never allocates more
        // than 192 MB of pixels (a 300 MP claim would otherwise). The
        // SigLIP input is 256x256 — real photos are far below the cap.
        let mut limits = image::Limits::default();
        limits.max_alloc = Some(192 * 1024 * 1024);
        let mut reader = image::ImageReader::new(Cursor::new(bytes));
        reader.limits(limits);
        let img = reader
            .with_guessed_format()
            .map_err(|e| format!("format: {e}"))?
            .decode()
            .map_err(|e| format!("decode: {e}"))?
            .to_rgb8();

        let (w, h) = (img.width(), img.height());
        // Center-crop the square FIRST, then resize. Resizing the full
        // frame to the padded shape would allocate the whole long-edge
        // buffer — a 1x60000 strip demands a 256x15,360,000 RGB8
        // intermediate (~11.8 GB) and imageops::resize enforces no
        // limit; one such file per worker could OOM the run. Crop-first
        // bounds the resize output to 256x256 (~200 KB) for ANY aspect
        // ratio, and the crop window is the same centered square the
        // old path ended up taking (the resampling order differs).
        let side = w.min(h);
        let square = image::imageops::crop_imm(
            &img,
            (w - side) / 2,
            (h - side) / 2,
            side,
            side,
        )
        .to_image();
        let resized = if (w, h) == (input_size as u32, input_size as u32) {
            img
        } else {
            image::imageops::resize(
                &square,
                input_size as u32,
                input_size as u32,
                image::imageops::FilterType::Triangle,
            )
        };

        let n = input_size * input_size;
        let mut tensor = vec![0f32; 3 * n];
        for (i, p) in resized.pixels().enumerate() {
            let [r, g, b] = p.0;
            tensor[i] = (r as f32 / 255.0 - 0.5) / 0.5;
            tensor[n + i] = (g as f32 / 255.0 - 0.5) / 0.5;
            tensor[2 * n + i] = (b as f32 / 255.0 - 0.5) / 0.5;
        }
        Ok(tensor)
    }
}

/// The ORT inference half of the vision encoder: preprocessed tensor ->
/// 768-dim embedding. One instance per inference worker — sessions are
/// the expensive resource the pipeline pools.
pub struct InferSession {
    session: Session,
}

impl InferSession {
    /// The pipeline's shape: K sessions x few threads each.
    pub fn new_with_threads(model_path: &Path, intra: usize) -> Result<Self, String> {
        Ok(Self { session: new_session_with_threads(model_path, intra)? })
    }

    pub fn run(&mut self, tensor: VisionTensor) -> Result<Vec<f32>, String> {
        let input = Tensor::from_array((
            [1i64, 3, VISION_INPUT_SIZE as i64, VISION_INPUT_SIZE as i64],
            tensor,
        ))
        .map_err(|e| format!("ort tensor: {e}"))?;
        let outputs = self
            .session
            .run(ort::inputs!["pixel_values" => input])
            .map_err(|e| format!("ort run: {e}"))?;
        finish_embedding(&outputs)
    }
}

/// Text encoder: query string -> 768-dim SigLIP 2 embedding.
pub struct TextEmbedder {
    session: Session,
    tokenizer: Tokenizer,
    encode_options: tokenizers::EncodeOptions,
    takes_attention_mask: bool,
}

impl TextEmbedder {
    pub fn new(model_path: &Path, tokenizer_path: &Path) -> Result<Self, String> {
        let tokenizer = tokenizers::from_file(tokenizer_path)
            .map_err(|e| format!("tokenizer load: {e}"))?;
        // The exported graph was traced at the model's fixed context
        // length; pad/truncate every query to exactly TEXT_MAX_TOKENS
        // (tokenizers 1.0: per-encode options instead of mutating the
        // tokenizer, which is read-only once loaded).
        let pad_id = tokenizer.token_to_id("<pad>").unwrap_or(0);
        // Params structs are #[non_exhaustive] in tokenizers 1.0:
        // start from Default and assign fields.
        let mut truncation = tokenizers::TruncationParams::default();
        truncation.max_length = TEXT_MAX_TOKENS;
        truncation.stride = 0;
        truncation.strategy = tokenizers::TruncationStrategy::LongestFirst;
        truncation.direction = tokenizers::TruncationDirection::Right;
        let mut padding = tokenizers::PaddingParams::default();
        padding.strategy = tokenizers::PaddingStrategy::Fixed(TEXT_MAX_TOKENS);
        padding.direction = tokenizers::PaddingDirection::Right;
        padding.pad_to_multiple_of = None;
        padding.pad_id = pad_id;
        padding.pad_type_id = 0;
        padding.pad_token = "<pad>".into();
        let mut encode_options = tokenizers::EncodeOptions::default();
        encode_options.truncation = tokenizers::Override::With(truncation);
        encode_options.padding = tokenizers::Override::With(padding);

        let session = new_session(model_path)?;
        let takes_attention_mask =
            session.inputs().iter().any(|i| i.name() == "attention_mask");
        Ok(Self { session, tokenizer, encode_options, takes_attention_mask })
    }

    pub fn embed_text(&mut self, text: &str) -> Result<Vec<f32>, String> {
        let encodings = self
            .tokenizer
            .encode(text, &self.encode_options)
            .wait()
            .map_err(|e| format!("tokenize: {e}"))?;
        let encoding = &encodings[0];
        let ids: Vec<i64> = encoding.ids().iter().map(|&v| v as i64).collect();
        let mask: Vec<i64> = encoding
            .attention_mask()
            .map(|m| m.iter().map(|&v| v as i64).collect())
            .unwrap_or_else(|| vec![1; ids.len()]);

        let ids_tensor = Tensor::from_array(([1i64, TEXT_MAX_TOKENS as i64], ids))
            .map_err(|e| format!("ort tensor: {e}"))?;
        let outputs = if self.takes_attention_mask {
            let mask_tensor = Tensor::from_array(([1i64, TEXT_MAX_TOKENS as i64], mask))
                .map_err(|e| format!("ort tensor: {e}"))?;
            self.session
                .run(ort::inputs![
                    "input_ids" => ids_tensor,
                    "attention_mask" => mask_tensor
                ])
                .map_err(|e| format!("ort run: {e}"))?
        } else {
            self.session
                .run(ort::inputs!["input_ids" => ids_tensor])
                .map_err(|e| format!("ort run: {e}"))?
        };
        finish_embedding(&outputs)
    }
}

#[cfg(test)]
mod preprocess_tests {
    use super::*;
    use flate2::write::ZlibEncoder;
    use flate2::Compression;
    use std::io::Write as _;

    fn crc32(data: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in data {
            crc ^= byte as u32;
            for _ in 0..8 {
                let mask = (crc & 1).wrapping_neg();
                crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
            }
        }
        !crc
    }

    fn png_chunk(ctype: &[u8; 4], body: &[u8]) -> Vec<u8> {
        let mut v = (body.len() as u32).to_be_bytes().to_vec();
        v.extend_from_slice(ctype);
        v.extend_from_slice(body);
        let mut crc_input = Vec::with_capacity(4 + body.len());
        crc_input.extend_from_slice(ctype);
        crc_input.extend_from_slice(body);
        v.extend_from_slice(&crc32(&crc_input).to_be_bytes());
        v
    }

    /// Structurally VALID PNG claiming w x h: real CRCs everywhere and a
    /// real (solid-black, zlib-compressed) IDAT — decodable content up
    /// to the reader limits. w*h RGB bytes must exceed the 192 MB
    /// decoder cap for the bomb test to exercise the limit specifically.
    fn valid_png_with_dims(w: u32, h: u32) -> Vec<u8> {
        let mut v = b"\x89PNG\r\n\x1a\n".to_vec();
        let mut ihdr = Vec::new();
        ihdr.extend_from_slice(&w.to_be_bytes());
        ihdr.extend_from_slice(&h.to_be_bytes());
        ihdr.extend_from_slice(&[8, 2, 0, 0, 0]); // 8-bit, RGB
        v.extend(png_chunk(b"IHDR", &ihdr));
        let row = vec![0u8; 1 + w as usize * 3]; // filter byte 0 + RGB
        let mut zlib = ZlibEncoder::new(Vec::new(), Compression::default());
        for _ in 0..h {
            zlib.write_all(&row).expect("zlib write");
        }
        v.extend(png_chunk(b"IDAT", &zlib.finish().expect("zlib finish")));
        v.extend(png_chunk(b"IEND", &[]));
        v
    }

    /// A synthetic gradient PNG: exercises the byte path (decode →
    /// resize/crop → normalize) without any model. The center pixel of a
    /// horizontal gradient lands mid-range → normalized value ≈ 0.
    #[test]
    fn preprocess_bytes_survives_extreme_aspect_ratio() {
        // Crop-first keeps the resize bounded: a 1x60000 strip (a
        // ~11.8 GB padded resize under resize-then-crop) must
        // preprocess instantly to a 256x256 tensor.
        let pre = Preprocessor::new().unwrap();
        let mut img = image::RgbImage::new(1, 60000);
        for (_, _, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([80, 120, 200]);
        }
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();
        let tensor = pre.preprocess_bytes(&png).expect("extreme strip must preprocess");
        assert_eq!(tensor.len(), 3 * VISION_INPUT_SIZE * VISION_INPUT_SIZE);
        // constant color survives: channel 0 is constant after normalize
        let want = (80f32 / 255.0 - 0.5) / 0.5;
        assert!(tensor[..VISION_INPUT_SIZE]
            .iter()
            .all(|v| (v - want).abs() < 0.02));
    }

    /// The allocation limit, specifically: a structurally valid PNG
    /// claiming 10000x10000 RGB (300 MB > the 192 MB cap) must be
    /// rejected by the reader limits. A malformed fixture would fail
    /// the decode even with the limit removed — this one decodes right
    /// up to the cap, so the error has to be the limit itself.
    #[test]
    fn preprocess_bytes_rejects_decode_bomb_by_limit() {
        let pre = Preprocessor::new().unwrap();
        let bomb = valid_png_with_dims(10000, 10000);
        let err = pre
            .preprocess_bytes(&bomb)
            .expect_err("bomb must be rejected");
        assert!(err.contains("decode:"), "failed at decode: {err}");
        let low = err.to_lowercase();
        assert!(
            low.contains("limit") || low.contains("large"),
            "limit-specific error: {err}"
        );
    }

    #[test]
    fn preprocess_bytes_produces_chw_normalized_tensor() {
        let pre = Preprocessor::new().unwrap();

        // 300x200 RGB: R sweeps 0..255 left→right, G fixed 128, B fixed 60
        let mut img = image::RgbImage::new(300, 200);
        for (x, _y, p) in img.enumerate_pixels_mut() {
            *p = image::Rgb([((x * 255) / 299) as u8, 128, 60]);
        }
        let mut png = Vec::new();
        image::DynamicImage::ImageRgb8(img)
            .write_to(&mut std::io::Cursor::new(&mut png), image::ImageFormat::Png)
            .unwrap();

        let tensor = pre.preprocess_bytes(&png).expect("preprocess");
        let n = VISION_INPUT_SIZE * VISION_INPUT_SIZE;
        assert_eq!(tensor.len(), 3 * n, "CHW: 3 channels x 256x256");

        // everything normalized to [-1, 1]
        assert!(tensor.iter().all(|v| (-1.0..=1.0).contains(v)));

        // center of the 256x256 crop samples x≈150/300 → R≈128 → ≈0.004
        let center = n / 2 + VISION_INPUT_SIZE / 2;
        assert!(tensor[center].abs() < 0.15, "R center: {}", tensor[center]);
        assert!((tensor[n + center] - (128.0 / 255.0 - 0.5) / 0.5).abs() < 0.1,
            "G center: {}", tensor[n + center]);
        assert!((tensor[2 * n + center] - (60.0 / 255.0 - 0.5) / 0.5).abs() < 0.1,
            "B center: {}", tensor[2 * n + center]);
    }
}
