mod db;
mod embed;
mod metadata;
mod phash;
mod pipeline;
mod scan;
mod vecsearch;
mod warmup;

use std::collections::{HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{channel, sync_channel, Receiver, RecvTimeoutError, SyncSender};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use clap::{Parser, ValueEnum};
use rusqlite::Connection;
use sha2::{Digest, Sha256};

/// Build a local image index: an append-only SQLite log of every image
/// found under a folder, plus two USearch vector indexes (perceptual
/// hashes and SigLIP 2 semantic embeddings) for similarity search.
#[derive(Parser, Debug)]
#[command(name = "imgindex", version, about)]
struct Args {
    /// Append a scan of <ROOT> to ./image_index.db (no decoding)
    #[arg(long)]
    create: bool,

    /// Print a Claude/agent-compatible SKILL.md to stdout (content only)
    /// — pipe it into your agent's skills directory, e.g.
    /// imgindex --skill > ~/.claude/skills/imgindex/SKILL.md
    #[arg(long)]
    skill: bool,

    /// Compute pHash embeddings for contents not yet hashed
    #[arg(long)]
    generate_phash: bool,

    /// Compute SigLIP 2 embeddings for contents not yet embedded
    #[arg(long)]
    generate_embeddings: bool,

    /// Search by natural-language description (SigLIP 2 text encoder)
    #[arg(long, value_name = "QUERY")]
    search: Option<String>,

    /// Prefetch the ONNX model into the Hugging Face cache
    #[arg(long)]
    download_model: bool,

    /// How many results --search returns
    #[arg(long, value_name = "N", default_value_t = 20)]
    top: usize,

    /// Root folder to traverse recursively (required by --create)
    root: Option<PathBuf>,

    /// Comma-separated extensions to consider. The default list covers
    /// every format this binary can both sniff by magic and decode:
    /// PNG, JPEG/JFIF, WebP, TIFF, GIF, BMP, ICO, PNM (PBM/PGM/PPM),
    /// QOI, DDS, EXR, Radiance HDR and farbfeld. Formats without a
    /// decoder in the image crate (HEIC/HEIF, AVIF, JPEG 2000, JPEG XL,
    /// SVG) or without a sniffable magic (TGA) are deliberately absent.
    #[arg(
        short,
        long,
        value_delimiter = ',',
        default_value = "png,jpeg,jpg,jfif,webp,tiff,tif,gif,bmp,ico,pnm,pbm,pgm,ppm,qoi,dds,exr,ff,hdr",
        value_name = "LIST"
    )]
    extensions: Vec<String>,

    /// Per-file ignore warnings during --create, printed to stderr while
    /// files are rejected. `severe` shows only files that claimed to be
    /// images but failed to decode, plus open/read errors; `all` also
    /// shows plain non-image content and empty files. End-of-run counts
    /// are printed either way.
    #[arg(long, value_enum, value_name = "severe|all")]
    show_ignored: Option<ShowIgnored>,

    /// SQLCipher encryption key for the database (default: none)
    #[arg(short = 'k', long, value_name = "KEY")]
    key: Option<String>,
}

/// How much per-file detail `--create` prints for ignored files.
#[derive(Clone, Copy, Debug, ValueEnum)]
enum ShowIgnored {
    /// Only severe rejections: image-formatted bytes that failed to
    /// decode, and open/read errors.
    Severe,
    /// Every ignored file, including benign non-image content.
    All,
}

/// Severity classes for ignored files, reported by --show-ignored.
/// BENIGN: the content simply isn't a usable image (unknown or
/// non-image magic, zero bytes). SEVERE: the bytes claimed to be an
/// image but the header can't be parsed, or the file couldn't be read.
const SEV_BENIGN: u8 = 1;
const SEV_SEVERE: u8 = 2;
/// Reporting floor when no --show-ignored level is given: no per-file
/// lines (the end-of-run counts are still printed).
const SEV_NEVER: u8 = 3;


/// One accepted observation flowing through the pipeline: the scan row
/// (ready for the DB) plus the raw bytes when a later stage still needs
/// them (fused mode). The buffer is released the moment its last
/// consumer is done — the row itself never carries it.
struct LightOut {
    row: db::ImageRow,
    content_hash: String,
    source: Option<Arc<Vec<u8>>>,
    budget_bytes: u64,
}

/// Embedding context of a FUSED run (--create --generate-embeddings):
/// the light workers share the buffer with the Preprocess stage instead
/// of releasing it, and a DB producer feeds still-missing contents from
/// older scans into the same stage pool. `claimed` dedups in-flight
/// dispatches between the two producers; `embedded` skips contents that
/// older runs already embedded. `feeders` counts live producers (each
/// scan worker counts 1; the DB producer 1): the Preprocess stage
/// exits only when it hits zero — with its queue drained.
struct FusedEmbed {
    embedded: HashSet<String>,
    claimed: Mutex<HashSet<String>>,
    hashed_tx: SyncSender<pipeline::PreprocTask>,
    heavy_progress: Arc<pipeline::Progress>,
    counters: Arc<Mutex<EnrichCounters>>,
    feeders: Arc<AtomicUsize>,
    heavy_feed_done: Arc<AtomicBool>,
    dispatched: AtomicU64,
    missing: AtomicU64,
}

impl FusedEmbed {
    /// Producer departure: the last one flips the heavy feed-done flag.
    fn release_feeder(&self) {
        // AcqRel: the last decrementer synchronizes with every earlier
        // departure, so it observes all their `discovered` increments.
        if self.feeders.fetch_sub(1, Ordering::AcqRel) == 1 {
            // Release: publishes those increments to the stage worker
            // that Acquire-loads this flag before its exit check.
            self.heavy_feed_done.store(true, Ordering::Release);
        }
    }
}

/// What the walker hands to the workers: the path plus the cheap stat
/// info, so workers only do the expensive part (content IO). A unit
/// the IO budget can't admit waits in the worker's local defer queue
/// (oldest first) while the worker keeps receiving.
struct FileTask {
    path: PathBuf,
    size_bytes: u64,
    created_at: Option<i64>,
    modified_at: Option<i64>,
}

/// Number of bytes read up-front: enough for mime sniffing (magic bytes
/// live in the first few dozen bytes) before any hashing happens.
const HEAD_LEN: usize = 8192;

/// When a scan's batch is more than this fraction of the existing table,
/// drop the secondary indexes and rebuild them after the load: SQLite
/// builds an index by sorting over the whole table, which beats paying a
/// random-order B-tree write per row per index during the insert. Below
/// the threshold, incremental index maintenance wins because its cost
/// scales with the batch, not the table.
const REBUILD_RATIO: f64 = 0.25;

fn main() {
    // Rust ignores SIGPIPE by default; a closed pipe (e.g. `| head`) would
    // panic on write. Restore the default: die quietly like a good CLI.
    #[cfg(unix)]
    unsafe {
        libc::signal(libc::SIGPIPE, libc::SIG_DFL);
    }

    let args = Args::parse();

    if args.skill {
        print!("{}", db::skill_md());
        return;
    }

    // exactly one action at a time — with ONE blessed combination:
    // --create + --generate-embeddings is the fused (casada) run.
    let mut actions = 0;
    if args.create {
        actions += 1;
    }
    if args.generate_phash {
        actions += 1;
    }
    if args.generate_embeddings {
        actions += 1;
    }
    if args.download_model {
        actions += 1;
    }
    if args.search.is_some() {
        actions += 1;
    }
    if args.create && args.generate_embeddings {
        // the fused run counts as ONE action
        actions -= 2;
    }
    if actions > 1 {
        eprintln!("error: --create, --generate-phash, --generate-embeddings, --download-model and --search are mutually exclusive — the only allowed combination is --create + --generate-embeddings (fused run)");
        std::process::exit(1);
    }

    let db_path = match image_index_path() {
        Ok(p) => p,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };

    if args.create && args.generate_embeddings {
        // Fused (casada) run — one process, ONE database connection, and
        // the model warms up on a background thread while the scan runs.
        // (Stage 2 note: the phases here are still sequential; the
        // UnitOfWork pipeline replaces these innards with the streaming
        // design in later commits.)
        let Some(root) = args.root.clone() else {
            eprintln!("error: --create requires a <ROOT> folder");
            std::process::exit(1);
        };
let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let warmup = warmup::spawn_vision_sessions((cores / 3).clamp(1, 8), 1);
        let mut conn = match db::open(&db_path, args.key.as_deref()) {
            Ok(conn) => conn,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        };
        if let Err(e) = run_create(&mut conn, &db_path, &args, root, Some(warmup)) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }

    if args.generate_phash {
        if let Err(e) = run_generate_phash(&db_path, args.key.as_deref()) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.generate_embeddings {
        if !db_path.exists() {
            eprintln!("error: no database at {} — run --create first", db_path.display());
            std::process::exit(1);
        }
        // warm-up starts here too: the model loads while the DB opens
let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let warmup = warmup::spawn_vision_sessions((cores / 3).clamp(1, 8), 1);
        let mut conn = match db::open(&db_path, args.key.as_deref()) {
            Ok(conn) => conn,
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        };
        if let Err(e) = run_generate_embeddings(&mut conn, &db_path, warmup) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if let Some(query) = args.search.clone() {
        if let Err(e) = run_search(&db_path, args.key.as_deref(), &query, args.top) {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
        return;
    }
    if args.download_model {
        match embed::ensure_models() {
            Ok(files) => {
                embed::report_fetched(&files);
                println!("model ready (Hugging Face cache)");
            }
            Err(e) => {
                eprintln!("error: {e}");
                std::process::exit(1);
            }
        }
        return;
    }
    if !args.create {
        // No action requested: show what this tool can do.
        use clap::CommandFactory;
        let _ = Args::command().print_help();
        println!();
        return;
    }
    let Some(root) = args.root.clone() else {
        eprintln!("error: --create requires a <ROOT> folder");
        std::process::exit(1);
    };
    let mut conn = match db::open(&db_path, args.key.as_deref()) {
        Ok(conn) => conn,
        Err(e) => {
            eprintln!("error: {e}");
            std::process::exit(1);
        }
    };
    if let Err(e) = run_create(&mut conn, &db_path, &args, root, None) {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

/// `--generate-phash`: the enrichment pass. Walks every distinct content
/// recorded by --create and makes sure each one has a perceptual-hash
/// embedding in the USearch index: the index itself answers "already
/// hashed?" via an O(1) key lookup — only misses get decoded. Contents
/// whose files are gone or unreadable are skipped and counted; a lost or
/// desynced index file simply regenerates from the live files.
/// Snapshot counters for one enrichment pass: what the loop has done so
/// far, shared with the ticker thread (the loop is the only writer).
#[derive(Clone, Copy)]
struct EnrichCounters {
    done: usize,
    total: usize,
    newly: usize,
    already: usize,
    missing: usize,
    bad: usize,
}

/// Live progress for the enrichment passes — the same idea as --create's
/// hashing reporter: one aggregated line every 5 seconds while contents
/// are processed, and a `finish()` that stops the thread the moment the
/// loop ends so the end-of-run summary is never delayed. Inference runs
/// ~0.5-1 s per content, so a count-based cadence would stay silent for
/// minutes; this is time-based like --create's.
struct EnrichProgress {
    counters: Arc<Mutex<EnrichCounters>>,
    stop_tx: std::sync::mpsc::Sender<()>,
    handle: Mutex<Option<thread::JoinHandle<()>>>,
}

impl EnrichProgress {
    /// Starts the ticker thread. The verbs label the counter groups in
    /// the periodic line: ("hashed", "unhashable") for pHash,
    /// ("embedded", "failed") for SigLIP embeddings. They must be
    /// 'static because the ticker thread outlives this call.
    fn new(total: usize, done_verb: &'static str, bad_verb: &'static str) -> Self {
        let counters = Arc::new(Mutex::new(EnrichCounters {
            done: 0,
            total,
            newly: 0,
            already: 0,
            missing: 0,
            bad: 0,
        }));
        let (stop_tx, stop_rx) = channel::<()>();
        let handle = {
            let counters = Arc::clone(&counters);
            thread::spawn(move || {
                let started = Instant::now();
                let mut last_seen = 0usize;
                loop {
                    match stop_rx.recv_timeout(Duration::from_secs(5)) {
                        Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                        Err(RecvTimeoutError::Timeout) => {}
                    }
                    let c = *counters.lock().expect("enrich progress poisoned");
                    println!(
                        "  … {:.0}s: {}/{} contents — {} newly {done_verb}, {} already, {} missing, {} {bad_verb} (+{} in the last 5s)",
                        started.elapsed().as_secs_f32(),
                        c.done,
                        c.total,
                        c.newly,
                        c.already,
                        c.missing,
                        c.bad,
                        c.done - last_seen,
                        done_verb = done_verb,
                        bad_verb = bad_verb,
                    );
                    last_seen = c.done;
                }
            })
        };
        Self {
            counters,
            stop_tx,
            handle: Mutex::new(Some(handle)),
        }
    }

    /// Mutable snapshot for the pass loop — the only writer.
    fn counters(&self) -> MutexGuard<'_, EnrichCounters> {
        self.counters.lock().expect("enrich progress poisoned")
    }

    /// Shared handle for pipeline workers: they bump newly/failed/done
    /// from any thread; the ticker and finish() see the same counters.
    fn counters_handle(&self) -> Arc<Mutex<EnrichCounters>> {
        Arc::clone(&self.counters)
    }

    /// Stops the ticker (joining it) and returns the final counters for
    /// the end-of-run summary. `Arc` receiver: pipeline workers hold
    /// clones of the same progress.
    fn finish(self: Arc<Self>) -> EnrichCounters {
        let _ = self.stop_tx.send(());
        if let Some(handle) = self.handle.lock().expect("progress poisoned").take() {
            handle.join().expect("progress thread panicked");
        }
        *self.counters.lock().expect("enrich progress poisoned")
    }
}

fn run_generate_phash(db_path: &Path, key: Option<&str>) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    if !db_path.exists() {
        return Err(format!(
            "no database at {} — run --create first",
            db_path.display()
        )
        .into());
    }
    let mut conn = db::open(db_path, key)?;
    db::create_table(&mut conn)?;

    let contents = db::contents_all(&conn)?;

    // Preload all observed paths once: the loop then runs without
    // touching the database connection.
    let all_paths: HashMap<String, Vec<String>> = db::all_paths_by_content(&conn)?;

    let index_path = vecsearch::index_path(db_path);
    let mut store = vecsearch::VectorStore::open(&index_path)?;

    println!(
        "enriching {} content(s) with perceptual hashes → {}",
        contents.len(),
        index_path.display()
    );
    let prog = EnrichProgress::new(contents.len(), "hashed", "unhashable");
    for content_hash in &contents {
        let mut c = prog.counters();
        c.done += 1;
        // The USearch key IS the lookup: an existing hash means the
        // content was hashed in an earlier pass — no decode needed.
        if store.phash_has(content_hash) {
            c.already += 1;
            continue;
        }
        // The content may exist under several paths (duplicates) and any
        // of them may have been deleted since; find one that is alive.
        let paths = all_paths.get(content_hash).cloned().unwrap_or_default();
        let Some(live_path) = paths.iter().find(|p| Path::new(p).exists()) else {
            c.missing += 1;
            continue;
        };
        let Some(fingerprint) = phash::analyze(Path::new(live_path)) else {
            c.bad += 1;
            continue;
        };
        store.phash_add(content_hash, fingerprint)?;
        c.newly += 1;
    }
    let c = Arc::new(prog).finish();

    if c.newly > 0 {
        store.save()?;
    }

    println!(
        "contents: {} total — already hashed: {}, newly hashed: {} ({} file(s) missing, {} unhashable) in {:.1?} — avg {:.1} ms/content ({:.1} content(s)/s)",
        c.total,
        c.already,
        c.newly,
        c.missing,
        c.bad,
        started.elapsed(),
        started.elapsed().as_secs_f64() * 1000.0 / c.done.max(1) as f64,
        c.done.max(1) as f64 / started.elapsed().as_secs_f64().max(0.001),
    );
    println!(
        "vec: {} pHash embeddings → {}",
        store.phash_size(),
        index_path.display()
    );
    Ok(())
}

/// `--generate-embeddings`: the semantic enrichment pass, as a pipeline.
/// The producer walks the DB (DISTINCT contents, newest paths first);
/// Preprocess workers do stat → IO-budget gate → ONE read → decode →
/// resize → tensor; K inference sessions (1-2 threads each) turn tensors
/// into embeddings. Contents already in the store never touch the
/// filesystem; files gone from disk are counted missing.
fn run_generate_embeddings(
    conn: &mut Connection,
    db_path: &Path,
    warmup: warmup::WarmupHandle<Vec<embed::InferSession>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    db::create_table(conn)?;

    // The warm-up thread has been building the K sessions since the CLI
    // parsed — by the time the producer is ready this returns instantly.
    let sessions = warmup.get().map_err(|e| e.to_string())?;
    let k = sessions.len();

    let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
    let d_workers = (cores.saturating_sub(k)).clamp(1, 12);

    let contents = db::contents_all(conn)?;
    let all_paths: HashMap<String, Vec<String>> = db::all_paths_by_content(conn)?;
    let index_path = vecsearch::index_path(db_path);
    let mut store = vecsearch::VectorStore::open(&index_path)?;

    // Classify up front: already (store has it) / missing (no live path)
    // / to-embed (goes through the pipeline).
    let mut already = 0usize;
    let mut missing = 0usize;
    let mut tasks: Vec<pipeline::HeavyTask> = Vec::new();
    for content_hash in &contents {
        if store.semantic_has(content_hash) {
            already += 1;
            continue;
        }
        let live = all_paths.get(content_hash).and_then(|paths| {
            paths
                .iter()
                .find(|p| Path::new(p).exists())
                .cloned()
                .map(PathBuf::from)
        });
        match live {
            Some(path) => tasks.push(pipeline::HeavyTask {
                content_hash: content_hash.clone(),
                path,
            }),
            None => missing += 1,
        }
    }
    let total = contents.len();

    println!(
        "enriching {} content(s) with SigLIP 2 embeddings → {} ({} infer session(s) x 1 thread, {} preprocess worker(s))",
        total,
        index_path.display(),
        k,
        d_workers
    );

    let prog = Arc::new(EnrichProgress::new(total, "embedded", "failed"));
    {
        let mut c = prog.counters();
        c.already = already;
        c.missing = missing;
    }

    let budget = Arc::new(pipeline::IoBudget::new(pipeline::IO_BUDGET_BYTES));
    let progress = Arc::new(pipeline::Progress::new());
    let feed_done = Arc::new(AtomicBool::new(false));
    let (hashed_tx, hashed_rx) = sync_channel::<pipeline::PreprocTask>(256);
    let (tensor_tx, tensor_rx) = sync_channel::<pipeline::TensorUnit>(128);
    let (event_tx, event_rx) = sync_channel::<pipeline::Event>(512);

    // Preprocess workers: stat → cap → budget gate (defer when full)
    // → ONE read → decode → resize → tensor. The raw bytes' budget is
    // released here — they die the moment the resize shrinks them away.
    let pre = Arc::new(embed::Preprocessor::new()?);
    let hashed_rx = Arc::new(std::sync::Mutex::new(hashed_rx));
    let mut preprocess_workers = Vec::with_capacity(d_workers);
    for _ in 0..d_workers {
        let hashed_rx = Arc::clone(&hashed_rx);
        let tensor_tx = tensor_tx.clone();
        let event_tx = event_tx.clone();
        let budget = Arc::clone(&budget);
        let progress = Arc::clone(&progress);
        let feed_done = Arc::clone(&feed_done);
        let counters = prog.counters_handle();
        let pre = Arc::clone(&pre);
        preprocess_workers.push(thread::spawn(move || {
            // Budget-starved files wait HERE (worker-local, oldest
            // first) — not in a try_send spin: a spinning worker stops
            // receiving, and only received work frees budget, so an
            // all-worker spin with a full queue deadlocks the stage.
            // A deferred file cannot strand the exit check either:
            // feed_done() needs done >= discovered and a deferred file
            // is not done yet.
            let mut deferred: VecDeque<(String, PathBuf, u64)> = VecDeque::new();
            // One reserved File unit: read → settle → preprocess →
            // tensor out. False only when the inference pool is gone
            // (the caller returns).
            let run_reserved_file = |content_hash: String,
                                     path: PathBuf,
                                     size: u64|
             -> bool {
                // capped read: the stat passed, but the file may have
                // grown since (live write) — the extra byte rejects it
                // instead of an unbounded slurp
                let bytes = match pipeline::read_capped(&path) {
                    Ok(b) => b,
                    Err(_) => {
                        budget.release(size);
                        counters.lock().expect("counters").bad += 1;
                        counters.lock().expect("counters").done += 1;
                        progress.done.fetch_add(1, Ordering::Relaxed);
                        let _ = event_tx.send(pipeline::Event::EmbedFailed);
                        return true;
                    }
                };
                if bytes.len() as u64 > pipeline::FILE_SIZE_CAP {
                    budget.release(size);
                    counters.lock().expect("counters").bad += 1;
                    counters.lock().expect("counters").done += 1;
                    progress.done.fetch_add(1, Ordering::Relaxed);
                    let _ = event_tx.send(pipeline::Event::EmbedFailed);
                    return true;
                }
                budget.settle(size, bytes.len() as u64);
                let tensor = pre.preprocess_bytes(&bytes);
                budget.release(bytes.len() as u64);
                let tensor = match tensor {
                    Ok(t) => t,
                    Err(_) => {
                        counters.lock().expect("counters").bad += 1;
                        counters.lock().expect("counters").done += 1;
                        progress.done.fetch_add(1, Ordering::Relaxed);
                        let _ = event_tx.send(pipeline::Event::EmbedFailed);
                        return true;
                    }
                };
                if tensor_tx
                    .send(pipeline::TensorUnit { content_hash, tensor })
                    .is_err()
                {
                    return false; // inference pool is gone
                }
                counters.lock().expect("counters").newly += 1;
                counters.lock().expect("counters").done += 1;
                progress.done.fetch_add(1, Ordering::Relaxed);
                true
            };
            loop {
                // Oldest deferral first: it needs budget room, not
                // queue space — and this receive loop is what makes
                // room appear.
                while let Some((hash, path, size)) = deferred.pop_front() {
                    if budget.try_reserve(size) {
                        if !run_reserved_file(hash, path, size) {
                            return; // inference pool is gone
                        }
                    } else {
                        deferred.push_front((hash, path, size));
                        break;
                    }
                }
                let task = {
                    let rx = hashed_rx.lock().expect("hashed channel mutex poisoned");
                    // Acquire: pairs with the producer's Release store — a
                    // true flag guarantees the full `discovered` count is
                    // visible, so the drain check cannot pass on a stale one.
                    if feed_done.load(Ordering::Acquire) && progress.feed_done() {
                        return;
                    }
                    rx.recv_timeout(Duration::from_millis(5))
                };
                let task = match task {
                    Ok(task) => task,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => {
                        return;
                    }
                };
                // materialize the tensor: shared bytes (fused) or one disk
                // read (heavy-standalone); the raw buffer never outlives the
                // resize. The scan row is ALWAYS emitted (even on a failed
                // decode); the tensor only proceeds when the decode hits.
                let (content_hash, tensor): (String, Option<embed::VisionTensor>) =
                    match task {
                        pipeline::PreprocTask::Bytes { content_hash, source, budget_bytes, row } => {
                            budget.release(budget_bytes);
                            let tensor = match pre.preprocess_bytes(&source) {
                                Ok(t) => t,
                                Err(_) => {
                                    counters.lock().expect("counters").bad += 1;
                                    counters.lock().expect("counters").done += 1;
                                    progress.done.fetch_add(1, Ordering::Relaxed);
                                    let _ = event_tx.send(pipeline::Event::EmbedFailed);
                                    if let Some(row) = row {
                                        let _ = event_tx.send(pipeline::Event::Row(row));
                                    }
                                    continue;
                                }
                            };
                            if let Some(row) = row {
                                let _ = event_tx.send(pipeline::Event::Row(row));
                            }
                            (content_hash, Some(tensor))
                        }
                        pipeline::PreprocTask::File { content_hash, path } => {
                            let fail = || {
                                counters.lock().expect("counters").bad += 1;
                                counters.lock().expect("counters").done += 1;
                                progress.done.fetch_add(1, Ordering::Relaxed);
                                let _ = event_tx.send(pipeline::Event::EmbedFailed);
                            };
                            let size = match std::fs::metadata(&path) {
                                Ok(m) => m.len(),
                                Err(_) => {
                                    fail(); // stat failed
                                    continue;
                                }
                            };
                            if size > pipeline::FILE_SIZE_CAP {
                                fail(); // oversize
                                continue;
                            }
                            if !budget.try_reserve(size) {
                                // Budget full: defer worker-locally and
                                // keep receiving (see the retry at the
                                // top of the loop; a try_send spin here
                                // would stop the drain that frees the
                                // budget — all-workers spin = deadlock).
                                deferred.push_back((content_hash, path, size));
                                continue;
                            }
                            if !run_reserved_file(content_hash, path, size) {
                                return; // inference pool is gone
                            }
                            continue;
                        }
                    };

                let Some(tensor) = tensor else {
                    unreachable!("file failures continue inside the arm");
                };
                if tensor_tx
                    .send(pipeline::TensorUnit { content_hash, tensor })
                    .is_err()
                {
                    return; // inference pool is gone
                }
                counters.lock().expect("counters").newly += 1;
                counters.lock().expect("counters").done += 1;
                progress.done.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }
    // Producer (DB): every to-embed task into the queue, then feed done.
    let producer = {
        let hashed_tx = hashed_tx.clone();
        let progress = Arc::clone(&progress);
        let feed_done = Arc::clone(&feed_done);
        thread::spawn(move || {
            for task in tasks {
                progress.discovered.fetch_add(1, Ordering::Relaxed);
                if hashed_tx
                    .send(pipeline::PreprocTask::File {
                        content_hash: task.content_hash,
                        path: task.path,
                    })
                    .is_err()
                {
                    break; // preprocess pool is gone
                }
            }
            // Release: publishes this producer's `discovered` increments
            // to the stage workers' Acquire exit check.
            feed_done.store(true, Ordering::Release);
        })
    };
    drop(hashed_tx); // main's copy; the producer holds theirs

    // Inference workers: K sessions x 1 thread; exit when the tensor
    // queue closes (preprocess stage finished and drained).
    let tensor_rx = Arc::new(std::sync::Mutex::new(tensor_rx));
    let mut infer_workers = Vec::with_capacity(k);
    for session in sessions {
        let tensor_rx = Arc::clone(&tensor_rx);
        let event_tx = event_tx.clone();
        let mut session = session;
        infer_workers.push(thread::spawn(move || loop {
            let task = {
                let rx = tensor_rx.lock().expect("tensor channel mutex poisoned");
                rx.recv_timeout(Duration::from_millis(5))
            };
            match task {
                Ok(unit) => {
                    let pipeline::TensorUnit { content_hash, tensor } = unit;
                    match session.run(tensor) {
                        Ok(embedding) => {
                            let _ = event_tx.send(pipeline::Event::Embedded {
                                content_hash,
                                embedding,
                            });
                        }
                        Err(_) => {
                            let _ = event_tx.send(pipeline::Event::EmbedFailed);
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }));
    }
    drop(tensor_rx); // main's Arc handle; workers hold theirs
    drop(tensor_tx); // main's copy; preprocess workers hold clones
    drop(event_tx);  // main's copy; workers hold clones

    // Collector: one event channel, one consumer (the main thread).
    let mut newly: Vec<(String, Vec<f32>)> = Vec::new();
    let mut bad = 0usize;
    for ev in event_rx {
        match ev {
            pipeline::Event::Row(_) => {}
            pipeline::Event::Embedded { content_hash, embedding } => {
                newly.push((content_hash, embedding));
            }
            pipeline::Event::EmbedFailed => bad += 1,
        }
    }
    for worker in preprocess_workers {
        worker.join().expect("preprocess thread panicked");
    }
    producer.join().expect("producer thread panicked");
    for worker in infer_workers {
        worker.join().expect("infer thread panicked");
    }

    for (content_hash, embedding) in &newly {
        store.semantic_add(content_hash, embedding)?;
    }
    if !newly.is_empty() {
        // legacy-F32 stores migrate to F16 here: the vectors are already
        // in RAM, this re-ENCODES them (fast, no re-inference) and the
        // saved file leaves as v2+F16 (half the size, same quality)
        let keys: Vec<u64> = contents.iter().filter_map(|h| vecsearch::key_of(h).ok()).collect();
        let migrated = store.quantize_semantic_f16(&keys)?;
        if migrated > 0 {
            eprintln!(
                "vec: migrated {} semantic embedding(s) F32 → F16 (file halves on save)",
                migrated
            );
        }
        store.save()?;
    }
    let c = prog.finish();
    // End-of-run totals come from the collected inference events, not
    // from the preprocess counters: every failure (decode, stat, read,
    // inference) emits exactly one EmbedFailed, and `newly` holds only
    // successful embeddings — c.bad would double-count decode failures
    // and c.newly counts tensors whose inference may still have
    // failed. The preprocess counters stay with the live 5s ticker and
    // the shutdown condition; they count work, not results.
    let newly_count = newly.len();

    println!(
        "embeddings: {} content(s) total — already embedded: {}, newly embedded: {} ({} file(s) missing, {} failed) in {:.1?} — avg {:.1} ms/content ({:.1} content(s)/s)",
        c.total,
        c.already,
        newly_count,
        c.missing,
        bad,
        started.elapsed(),
        started.elapsed().as_secs_f64() * 1000.0 / c.done.max(1) as f64,
        c.done.max(1) as f64 / started.elapsed().as_secs_f64().max(0.001),
    );
    println!(
        "vec: {} semantic embeddings → {}",
        store.semantic_size(),
        index_path.display()
    );
    Ok(())
}

/// Print one ignored-file line when `--show-ignored` asks for its
/// severity class. stderr only: stdout stays a clean summary.
fn report_ignored(floor: &AtomicU8, severity: u8, path: &Path, class: &str, detail: &str) {
    if floor.load(Ordering::Relaxed) <= severity {
        eprintln!("ignored [{class}] {}: {detail}", path.display());
    }
}

/// The image mime carried by the bytes, or None when the content isn't a
/// decodable image. infer's magic table is authoritative; a small
/// supplement covers raster formats the image crate decodes but infer
/// doesn't table (PNM family, QOI, DDS, EXR, Radiance HDR, farbfeld).
/// TGA is deliberately absent: it has no reliable magic, so it can't be
/// sniffed — and what can't be sniffed isn't accepted.
fn sniff_mime(head: &[u8]) -> Option<String> {
    if let Some(t) = infer::get(head) {
        return t
            .mime_type()
            .starts_with("image/")
            .then(|| t.mime_type().to_string());
    }
    // PNM magic, per spec: 'P' + '1'..'6' (ASCII or binary) + whitespace.
    if head.len() >= 3
        && head[0] == b'P'
        && (b'1'..=b'6').contains(&head[1])
        && head[2].is_ascii_whitespace()
    {
        return Some("image/x-portable-anymap".into());
    }
    const SUPPLEMENT: &[(&[u8], &str)] = &[
        (b"qoif", "image/qoi"),                       // QOI
        (b"DDS ", "image/x-dds"),                     // DirectDraw Surface
        (b"\x76\x2f\x31\x01", "image/x-exr"),         // OpenEXR
        (b"#?RADIANCE", "image/vnd.radiance"),        // Radiance HDR
        (b"#?RGBE", "image/vnd.radiance"),            // Radiance HDR (alt)
        (b"farbfeld", "image/x-farbfeld"),            // farbfeld
    ];
    SUPPLEMENT
        .iter()
        .find(|(magic, _)| head.starts_with(magic))
        .map(|(_, mime)| mime.to_string())
}

/// Real image formats the decoder set cannot open. Sniffing still
/// recognizes them, so they are reported honestly instead of
/// masquerading as corruption.
const UNDECODABLE: &[(&str, &str)] = &[
    ("image/heif", "HEIF/HEIC (Apple/iPhone) — needs libheif, which this binary doesn't ship"),
    ("image/jp2", "JPEG 2000 — no decoder in the image crate"),
    ("image/avif", "AVIF — the image crate has no AVIF decoder"),
    ("image/jxl", "JPEG XL — no decoder in the image crate"),
];

/// One pipeline unit (UoW Simples) for a file that already passed the
/// IO-budget gate: ONE read into a shared buffer — head first, so
/// non-image bytes never cost more than HEAD_LEN of IO — then sniff,
/// header dims, SHA-256 and metadata all straight from the buffer. No
/// second file read anywhere. Returns the LightOut for the next stage;
/// `None` for anything whose bytes don't prove to be an image (reported
/// through the same ignore channels as the streaming version this
/// replaces). The IO reservation is settled/released here unless
/// `keep_source` hands the buffer to the next stage (fused mode: the
/// Preprocess worker releases it after the decode).
#[allow(clippy::too_many_arguments)]
fn process_unit(
    task: FileTask,
    keep_source: bool,
    reserved: u64,
    budget: &pipeline::IoBudget,
    skipped_not_image: &AtomicU64,
    ignored_floor: &AtomicU8,
) -> Option<LightOut> {
    let FileTask { path, size_bytes, created_at, modified_at } = task;

    macro_rules! bail {
        ($severity:expr, $class:expr, $detail:expr) => {{
            budget.release(reserved);
            report_ignored(ignored_floor, $severity, &path, $class, &$detail);
            return None;
        }};
    }

    let mut file = match File::open(&path) {
        Ok(f) => f,
        Err(e) => bail!(SEV_SEVERE, "io", format!("open failed: {e}")),
    };

    // head: enough for mime sniffing before any bulk IO happens
    let mut buf = Vec::with_capacity(HEAD_LEN + (reserved as usize).min(64 * 1024 * 1024));
    let mut chunk = [0u8; HEAD_LEN];
    let mut filled = 0;
    while filled < chunk.len() {
        match file.read(&mut chunk[filled..]) {
            Ok(0) => break,
            Ok(n) => {
                buf.extend_from_slice(&chunk[filled..filled + n]);
                filled += n;
            }
            Err(e) => bail!(SEV_SEVERE, "io", format!("read failed: {e}")),
        }
    }

    // Trust the bytes, not the extension: unknown content and non-image
    // types (a mislabeled video, a truncated file) are ignored here and
    // now — before a single byte beyond the head is read.
    let mime_type = match sniff_mime(&buf[..filled]) {
        Some(mime) => mime,
        None => {
            skipped_not_image.fetch_add(1, Ordering::Relaxed);
            let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("(none)");
            let detail = match infer::get(&buf[..filled]) {
                Some(t) => format!(
                    "content is {}, not an image (extension .{}, {} bytes)",
                    t.mime_type(),
                    ext,
                    size_bytes
                ),
                None => format!(
                    "no known magic — not an image (extension .{}, {} bytes)",
                    ext,
                    size_bytes
                ),
            };
            bail!(SEV_BENIGN, "not-an-image", detail);
        }
    };

    // Recognized image formats the decoder set can't open: report
    // honestly instead of pretending the file is corrupt.
    if let Some((_, why)) = UNDECODABLE.iter().find(|(mime, _)| *mime == mime_type) {
        skipped_not_image.fetch_add(1, Ordering::Relaxed);
        bail!(SEV_SEVERE, "unsupported", why);
    }

    // The bytes proved to be an image: read the rest into the same
    // buffer, reconcile the reservation with the real size, and never
    // touch the file again (dims, hash, metadata all come from here).
    // The read is CAPPED at FILE_SIZE_CAP + 1 total bytes: the stat
    // passed, but the file may have grown since (a live write) — the
    // extra byte proves it now exceeds the cap and the file is
    // rejected instead of slurped whole.
    let rest = (pipeline::FILE_SIZE_CAP + 1).saturating_sub(buf.len() as u64);
    if let Err(e) = file.by_ref().take(rest).read_to_end(&mut buf) {
        bail!(SEV_SEVERE, "io", format!("read failed mid-hash: {e}"));
    }
    if buf.len() as u64 > pipeline::FILE_SIZE_CAP {
        bail!(SEV_SEVERE, "io", "file grew past the pipeline cap mid-read");
    }
    budget.settle(reserved, buf.len() as u64);

    let (width, height) = match phash::dimensions_of_bytes(&buf) {
        Ok(dims) => dims,
        Err(e) => bail!(SEV_SEVERE, "corrupt", e.to_string()),
    };

    let mut hasher = Sha256::new();
    hasher.update(&buf);
    let content_hash = hex::encode(hasher.finalize());

    let path_str = path.to_string_lossy().into_owned();
    let path_hash = scan::sha256_hex(path_str.as_bytes());

    let metadata = metadata::extract_bytes(&buf, &mime_type);
    let orientation = metadata::orientation_of_bytes(&buf);

    let buf_bytes = buf.len() as u64;
    let source = if keep_source {
        Some(Arc::new(buf)) // the Preprocess stage releases this budget
    } else {
        budget.release(buf_bytes);
        None
    };

    Some(LightOut {
        row: db::ImageRow {
            path_hash,
            path: path_str,
            content_hash: content_hash.clone(),
            mime_type,
            size_bytes,
            width: width as i64,
            height: height as i64,
            orientation,
            created_at,
            modified_at,
            metadata,
        },
        content_hash,
        source,
        budget_bytes: buf_bytes,
    })
}

/// `--search <QUERY>`: natural-language search over the SigLIP 2
/// semantic index. The query is embedded with the SigLIP 2 text encoder
/// and KNN-ranked against the image embeddings (same 768-dim space).
/// Requires the semantic index; exits with guidance when it's missing.
fn run_search(
    db_path: &Path,
    key: Option<&str>,
    query: &str,
    top: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let index_path = vecsearch::index_path(db_path);
    if !index_path.exists() {
        return Err(format!(
            "no vector index at {} — run --generate-embeddings first",
            index_path.display()
        )
        .into());
    }
    let store = vecsearch::VectorStore::open(&index_path)?;
    if store.semantic_size() == 0 {
        return Err(format!(
            "the semantic index is empty — run --generate-embeddings first (index at {})",
            index_path.display()
        )
        .into());
    }

    let conn = db::open(db_path, key)?;
    let text = embed::ensure_file(embed::TEXT_FILE)?;
    let tokenizer = embed::ensure_file(embed::TOKENIZER_FILE)?;
    let mut text_embedder = embed::TextEmbedder::new(&text.path, &tokenizer.path)?;
    let embedding = text_embedder.embed_text(query).map_err(|e| e.to_string())?;

    println!(
        "search: {query:?} — nearest images (semantic similarity, 1 = identical):"
    );
    for (key_hex, distance) in store.semantic_search(&embedding, top) {
        let similarity = 1.0 - distance;
        println!("  sim={similarity:<7.3} {}", list_paths(&conn, &key_hex));
    }
    Ok(())
}

/// One line listing every known path for a content-hash prefix (the
/// USearch key hex).
fn list_paths(conn: &Connection, key_hex: &str) -> String {
    let sql = format!(
        "SELECT path FROM images WHERE substr(content_hash, 1, 16) = '{key_hex}'
         ORDER BY path"
    );
    let mut stmt = conn.prepare(&sql).expect("sql");
    let paths: Vec<String> = stmt
        .query_map([], |r| r.get::<_, String>(0))
        .expect("sql")
        .filter_map(Result::ok)
        .collect();
    if paths.len() > 3 {
        format!("{} (+{} more)", paths[..3].join(", "), paths.len() - 3)
    } else {
        paths.join(", ")
    }
}

/// The single, append-only database: `image_index.db` in the current
/// directory. Created on first use, appended to on every run.
fn image_index_path() -> std::io::Result<PathBuf> {
    let cwd = std::env::current_dir()?;
    Ok(cwd.join("image_index.db"))
}

/// Spawns the Preprocess + Infer stages shared by the heavy standalone
/// pass and the fused run. Preprocess workers exit when `feed_done` is
/// set (last producer left) and their queue+progress are drained; the
/// Infer pool exits when the tensor queue closes behind them. Returns
/// all handles for joining.
#[allow(clippy::too_many_arguments)]
fn spawn_embed_stages(
    hashed_rx: Arc<std::sync::Mutex<Receiver<pipeline::PreprocTask>>>,
    tensor_rx: Arc<std::sync::Mutex<Receiver<pipeline::TensorUnit>>>,
    tensor_tx: SyncSender<pipeline::TensorUnit>,
    event_tx: SyncSender<pipeline::Event>,
    budget: Arc<pipeline::IoBudget>,
    progress: Arc<pipeline::Progress>,
    feed_done: Arc<AtomicBool>,
    counters: Arc<Mutex<EnrichCounters>>,
    sessions: Vec<embed::InferSession>,
    d_workers: usize,
) -> Vec<thread::JoinHandle<()>> {
    let k = sessions.len();
    let pre = Arc::new(embed::Preprocessor::new().expect("preprocessor"));
    let mut handles = Vec::with_capacity(d_workers + k);

    // Preprocess workers: stat → cap → budget gate (defer when
    // full) → ONE read → decode → resize → tensor. The raw bytes'
    // budget is released here — they die the moment the resize shrinks
    // them away. The scan row (fused mode) is ALWAYS emitted, even on
    // decode failure.
    for _ in 0..d_workers {
        let hashed_rx = Arc::clone(&hashed_rx);
        let tensor_tx = tensor_tx.clone();
        let event_tx = event_tx.clone();
        let budget = Arc::clone(&budget);
        let progress = Arc::clone(&progress);
        let feed_done = Arc::clone(&feed_done);
        let counters = Arc::clone(&counters);
        let pre = Arc::clone(&pre);
        handles.push(thread::spawn(move || {
            // Budget-starved files wait HERE (worker-local, oldest
            // first) — not in a try_send spin: a spinning worker stops
            // receiving, and only received work frees budget, so an
            // all-worker spin with a full queue deadlocks the stage.
            // A deferred file cannot strand the exit check either:
            // feed_done() needs done >= discovered and a deferred file
            // is not done yet.
            let mut deferred: VecDeque<(String, PathBuf, u64)> = VecDeque::new();
            // One reserved File unit: read → settle → preprocess →
            // tensor out. False only when the inference pool is gone
            // (the caller returns).
            let run_reserved_file = |content_hash: String,
                                     path: PathBuf,
                                     size: u64|
             -> bool {
                // capped read: the stat passed, but the file may have
                // grown since (live write) — the extra byte rejects it
                // instead of an unbounded slurp
                let bytes = match pipeline::read_capped(&path) {
                    Ok(b) => b,
                    Err(_) => {
                        budget.release(size);
                        counters.lock().expect("counters").bad += 1;
                        counters.lock().expect("counters").done += 1;
                        progress.done.fetch_add(1, Ordering::Relaxed);
                        let _ = event_tx.send(pipeline::Event::EmbedFailed);
                        return true;
                    }
                };
                if bytes.len() as u64 > pipeline::FILE_SIZE_CAP {
                    budget.release(size);
                    counters.lock().expect("counters").bad += 1;
                    counters.lock().expect("counters").done += 1;
                    progress.done.fetch_add(1, Ordering::Relaxed);
                    let _ = event_tx.send(pipeline::Event::EmbedFailed);
                    return true;
                }
                budget.settle(size, bytes.len() as u64);
                let tensor = pre.preprocess_bytes(&bytes);
                budget.release(bytes.len() as u64);
                let tensor = match tensor {
                    Ok(t) => t,
                    Err(_) => {
                        counters.lock().expect("counters").bad += 1;
                        counters.lock().expect("counters").done += 1;
                        progress.done.fetch_add(1, Ordering::Relaxed);
                        let _ = event_tx.send(pipeline::Event::EmbedFailed);
                        return true;
                    }
                };
                if tensor_tx
                    .send(pipeline::TensorUnit { content_hash, tensor })
                    .is_err()
                {
                    return false; // inference pool is gone
                }
                counters.lock().expect("counters").newly += 1;
                counters.lock().expect("counters").done += 1;
                progress.done.fetch_add(1, Ordering::Relaxed);
                true
            };
            loop {
                // Oldest deferral first: it needs budget room, not
                // queue space — and this receive loop is what makes
                // room appear.
                while let Some((hash, path, size)) = deferred.pop_front() {
                    if budget.try_reserve(size) {
                        if !run_reserved_file(hash, path, size) {
                            return; // inference pool is gone
                        }
                    } else {
                        deferred.push_front((hash, path, size));
                        break;
                    }
                }
                let task = {
                    let rx = hashed_rx.lock().expect("hashed channel mutex poisoned");
                    // Acquire: pairs with the producer's Release store — a
                    // true flag guarantees the full `discovered` count is
                    // visible, so the drain check cannot pass on a stale one.
                    if feed_done.load(Ordering::Acquire) && progress.feed_done() {
                        return;
                    }
                    rx.recv_timeout(Duration::from_millis(5))
                };
                let task = match task {
                    Ok(task) => task,
                    Err(RecvTimeoutError::Timeout) => continue,
                    Err(RecvTimeoutError::Disconnected) => {
                        return;
                    }
                };
                // materialize the tensor: shared bytes (fused) or one disk
                // read (heavy-standalone); the raw buffer never outlives the
                // resize
                let (content_hash, tensor): (String, Option<embed::VisionTensor>) =
                    match task {
                        pipeline::PreprocTask::Bytes { content_hash, source, budget_bytes, row } => {
                            budget.release(budget_bytes);
                            let tensor = match pre.preprocess_bytes(&source) {
                                Ok(t) => t,
                                Err(_) => {
                                    counters.lock().expect("counters").bad += 1;
                                    counters.lock().expect("counters").done += 1;
                                    progress.done.fetch_add(1, Ordering::Relaxed);
                                    let _ = event_tx.send(pipeline::Event::EmbedFailed);
                                    if let Some(row) = row {
                                        let _ = event_tx.send(pipeline::Event::Row(row));
                                    }
                                    continue;
                                }
                            };
                            if let Some(row) = row {
                                let _ = event_tx.send(pipeline::Event::Row(row));
                            }
                            (content_hash, Some(tensor))
                        }
                        pipeline::PreprocTask::File { content_hash, path } => {
                            let fail = || {
                                counters.lock().expect("counters").bad += 1;
                                counters.lock().expect("counters").done += 1;
                                progress.done.fetch_add(1, Ordering::Relaxed);
                                let _ = event_tx.send(pipeline::Event::EmbedFailed);
                            };
                            let size = match std::fs::metadata(&path) {
                                Ok(m) => m.len(),
                                Err(_) => {
                                    fail(); // stat failed
                                    continue;
                                }
                            };
                            if size > pipeline::FILE_SIZE_CAP {
                                fail(); // oversize
                                continue;
                            }
                            if !budget.try_reserve(size) {
                                // Budget full: defer worker-locally and
                                // keep receiving (see the retry at the
                                // top of the loop; a try_send spin here
                                // would stop the drain that frees the
                                // budget — all-workers spin = deadlock).
                                deferred.push_back((content_hash, path, size));
                                continue;
                            }
                            if !run_reserved_file(content_hash, path, size) {
                                return; // inference pool is gone
                            }
                            continue;
                        }
                    };

                let Some(tensor) = tensor else {
                    unreachable!("file failures continue inside the arm");
                };
                if tensor_tx
                    .send(pipeline::TensorUnit { content_hash, tensor })
                    .is_err()
                {
                    return; // inference pool is gone
                }
                counters.lock().expect("counters").newly += 1;
                counters.lock().expect("counters").done += 1;
                progress.done.fetch_add(1, Ordering::Relaxed);
            }
        }));
    }

    // Inference workers: K sessions x 1 thread; exit when the tensor
    // queue closes (Preprocess finished and drained).
    for session in sessions {
        let tensor_rx = Arc::clone(&tensor_rx);
        let event_tx = event_tx.clone();
        let mut session = session;
        handles.push(thread::spawn(move || loop {
            let task = {
                let rx = tensor_rx.lock().expect("tensor channel mutex poisoned");
                rx.recv_timeout(Duration::from_millis(5))
            };
            match task {
                Ok(unit) => {
                    let pipeline::TensorUnit { content_hash, tensor } = unit;
                    match session.run(tensor) {
                        Ok(embedding) => {
                            let _ = event_tx.send(pipeline::Event::Embedded {
                                content_hash,
                                embedding,
                            });
                        }
                        Err(_) => {
                            let _ = event_tx.send(pipeline::Event::EmbedFailed);
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => continue,
                Err(RecvTimeoutError::Disconnected) => return,
            }
        }));
    }
    handles
}

/// `--create`: the fast observation pass, as a pipeline of UnitOfWorks.
/// One read per file into a shared buffer (IO budget gate + per-file
/// cap — a unit the budget can't admit defers worker-locally while the
/// worker keeps receiving), sniff/dims/hash/
/// metadata all from the buffer, rows collected over one event channel
/// and committed at the end (same flush protocol and prints).
///
/// Fused mode (`--create --generate-embeddings`): the light workers
/// hand the shared buffer to a Preprocess stage instead of releasing
/// it, a DB producer feeds still-missing contents from older scans
/// into the same pool, and everything streams — inference starts while
/// the walk is still running. The scan row is ALWAYS emitted (even when
/// decode/inference fail); the raw buffer dies inside Preprocess.
#[allow(clippy::too_many_arguments)]
fn run_create(
    conn: &mut Connection,
    db_path: &Path,
    args: &Args,
    root: PathBuf,
    embed: Option<warmup::WarmupHandle<Vec<embed::InferSession>>>,
) -> Result<(), Box<dyn std::error::Error>> {
    let started = Instant::now();
    // Captured once, before the walker starts: every row appended by this
    // run receives this exact value, so scanned_at doubles as the scan's
    // grouping key (rows of one execution always share it). The host name
    // is captured the same way: with scanned_at it identifies the run.
    let now = SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs() as i64;
    let hostname = scan::hostname();

    let root = root.canonicalize()?;
    if !root.is_dir() {
        return Err(format!("{} is not a directory", root.display()).into());
    }

    let exts: HashSet<String> = args
        .extensions
        .iter()
        .map(|e| e.trim_start_matches('.').to_ascii_lowercase())
        .collect();
    if exts.is_empty() {
        return Err("the extension list is empty".into());
    }

    // First feedback, before any work starts: what is being scanned.
    println!(
        "scanning {} — extensions: {}",
        root.display(),
        args.extensions.join(",")
    );

    db::create_table(conn)?;
    let existing_rows = db::count_rows(conn)?;

    let n_workers = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);

    let (task_tx, task_rx) = sync_channel::<FileTask>(256);
    let (event_tx, event_rx) = sync_channel::<pipeline::Event>(512);
    // fused-only channels (light mode leaves them idle/closed)
    let (hashed_tx, hashed_rx) = sync_channel::<pipeline::PreprocTask>(256);
    let (tensor_tx, tensor_rx) = sync_channel::<pipeline::TensorUnit>(128);

    let budget = Arc::new(pipeline::IoBudget::new(pipeline::IO_BUDGET_BYTES));
    let scan_progress = Arc::new(pipeline::Progress::new());
    // Flip when the walker is done: workers' exit condition becomes
    // "queue drained AND every task processed" — an explicit flag, so
    // exit never depends on sender-drop ordering.
    let walker_done = Arc::new(AtomicBool::new(false));

    // Fused mode: resolve the warm-up (K sessions), open the vector
    // store and preload the embedded set. Contents from OLDER scans
    // (the DB still predates this run's commit) feed the same stage
    // pool through a DB producer; `feeders` counts live producers —
    // each decrements on exit, and the last one flips the heavy
    // feed-done flag so the Preprocess stage can drain and exit.
    let mut store: Option<vecsearch::VectorStore> = None;
    let mut contents_old: Vec<String> = Vec::new();
    let mut all_paths: HashMap<String, Vec<String>> = HashMap::new();
    let mut sessions: Option<Vec<embed::InferSession>> = None;
    let heavy_progress = Arc::new(pipeline::Progress::new());
    let heavy_feed_done = Arc::new(AtomicBool::new(false));
    let embed_ctx: Option<Arc<FusedEmbed>> = match embed {
        Some(warmup) => {
            sessions = Some(warmup.get().map_err(|e| e.to_string())?);
            let index_path = vecsearch::index_path(db_path);
            let opened = vecsearch::VectorStore::open(&index_path)?;
            contents_old = db::contents_all(conn)?;
            all_paths = db::all_paths_by_content(conn)?;
            let mut embedded = HashSet::new();
            for h in &contents_old {
                if opened.semantic_has(h) {
                    embedded.insert(h.clone());
                }
            }
            // the stage pool AND the final persistence both use this store
            store = Some(opened);
            // feeders = light workers (each -1 on exit) + db producer
            Some(Arc::new(FusedEmbed {
                embedded,
                claimed: Mutex::new(HashSet::new()),
                hashed_tx: hashed_tx.clone(),
                heavy_progress: Arc::clone(&heavy_progress),
                counters: Arc::new(Mutex::new(EnrichCounters {
                    done: 0,
                    total: 0,
                    newly: 0,
                    already: 0,
                    missing: 0,
                    bad: 0,
                })),
                feeders: Arc::new(AtomicUsize::new(n_workers + 1)),
                heavy_feed_done: Arc::clone(&heavy_feed_done),
                dispatched: AtomicU64::new(0),
                missing: AtomicU64::new(0),
            }))
        }
        None => None,
    };

    let skipped_zero_byte = Arc::new(AtomicU64::new(0));
    let skipped_not_image = Arc::new(AtomicU64::new(0));
    let skipped_oversize = Arc::new(AtomicU64::new(0));
    // Per-file ignore reporting floor (see --show-ignored).
    let ignored_floor = Arc::new(AtomicU8::new(match args.show_ignored {
        Some(ShowIgnored::All) => SEV_BENIGN,
        Some(ShowIgnored::Severe) => SEV_SEVERE,
        None => SEV_NEVER,
    }));

    // Progress reporter: an aggregated line every 5s once hashing is
    // underway. Exits the moment it's stopped, so the final summary is
    // never delayed.
    let (stop_tx, stop_rx) = channel::<()>();
    let reporter = {
        let scan_progress = Arc::clone(&scan_progress);
        let skipped_zero_byte = Arc::clone(&skipped_zero_byte);
        let skipped_not_image = Arc::clone(&skipped_not_image);
        let skipped_oversize = Arc::clone(&skipped_oversize);
        thread::spawn(move || {
            let started = Instant::now();
            let mut last_seen = 0u64;
            loop {
                match stop_rx.recv_timeout(Duration::from_secs(5)) {
                    Ok(()) | Err(RecvTimeoutError::Disconnected) => break,
                    Err(RecvTimeoutError::Timeout) => {}
                }
                let done = scan_progress.done.load(Ordering::Relaxed);
                // Worker rejections are part of `done`; walker skips
                // (empty/oversize) never entered the pipeline and are
                // NOT. Subtract only the matching population, saturated
                // (a rejection counter can lead its own done increment
                // by an instant) — the naive `done - ignored` went
                // negative on skip-heavy trees.
                let rejected = skipped_not_image.load(Ordering::Relaxed);
                let walked_off = skipped_zero_byte.load(Ordering::Relaxed)
                    + skipped_oversize.load(Ordering::Relaxed);
                println!(
                    "  … {:.0}s: {} processed, {} indexed, {} ignored (+{} in the last 5s)",
                    started.elapsed().as_secs_f32(),
                    done,
                    done.saturating_sub(rejected),
                    rejected + walked_off,
                    done - last_seen
                );
                last_seen = done;
            }
        })
    };

    // Producer: walk the tree, filter by extension, stat each match.
    // Empty and oversize files are rejected here, before any worker
    // spends IO on them; traversal errors and stat failures are silently
    // skipped. Every enqueued task increments `discovered` exactly once —
    // tasks are never duplicated (a budget-starved unit defers in the
    // worker, not in the queue).
    let producer = {
        let root = root.clone();
        let exts = exts.clone();
        let task_tx = task_tx.clone();
        let skipped_zero_byte = Arc::clone(&skipped_zero_byte);
        let skipped_oversize = Arc::clone(&skipped_oversize);
        let ignored_floor = Arc::clone(&ignored_floor);
        let scan_progress = Arc::clone(&scan_progress);
        let walker_done = Arc::clone(&walker_done);
        thread::spawn(move || {
            for entry in walkdir::WalkDir::new(root) {
                let Ok(entry) = entry else { continue };
                if !entry.file_type().is_file() {
                    continue;
                }
                let matches = entry
                    .path()
                    .extension()
                    .and_then(|e| e.to_str())
                    .map(|e| e.to_ascii_lowercase())
                    .is_some_and(|e| exts.contains(&e));
                if !matches {
                    continue;
                }
                let Ok(path) = entry.path().canonicalize() else {
                    continue;
                };
                let Ok(meta) = std::fs::metadata(&path) else {
                    continue;
                };
                if meta.len() == 0 {
                    skipped_zero_byte.fetch_add(1, Ordering::Relaxed);
                    report_ignored(&ignored_floor, SEV_BENIGN, &path, "empty", "zero-byte file");
                    continue;
                }
                if meta.len() > pipeline::FILE_SIZE_CAP {
                    skipped_oversize.fetch_add(1, Ordering::Relaxed);
                    report_ignored(
                        &ignored_floor,
                        SEV_BENIGN,
                        &path,
                        "oversize",
                        &format!(
                            "{} bytes — above the {} MB pipeline cap",
                            meta.len(),
                            pipeline::FILE_SIZE_CAP / (1024 * 1024)
                        ),
                    );
                    continue;
                }
                let task = FileTask {
                    path,
                    size_bytes: meta.len(),
                    created_at: scan::unix_ts(meta.created().ok()),
                    modified_at: scan::unix_ts(meta.modified().ok()),
                };
                scan_progress.discovered.fetch_add(1, Ordering::Relaxed);
                if task_tx.send(task).is_err() {
                    break; // workers are gone, stop walking
                }
            }
            // Release: publishes the walker's `discovered` increments to
            // the scan workers' Acquire exit check.
            walker_done.store(true, Ordering::Release);
            // Printed by the walker itself (not the reporter) so the
            // candidate count lands the moment the walk ends, not on the
            // next 5s tick — which a run can outlive.
            println!(
                "  walk complete: {} candidate file(s) — hashing …",
                scan_progress.discovered.load(Ordering::Relaxed)
            );
        })
    };

    // Consumers (UoW Simples): one per CPU core. Exit condition is
    // walker_done AND every task processed. The lock NEVER holds more
    // than 5ms: a recv_timeout holding the mutex for longer would
    // serialize every sibling worker's exit check (24 workers x 250ms
    // = the collector waits ~6s after the last row).
    let task_rx = Arc::new(std::sync::Mutex::new(task_rx));
    let mut workers = Vec::with_capacity(n_workers);
    for _ in 0..n_workers {
        let task_rx = Arc::clone(&task_rx);
        let event_tx = event_tx.clone();
        let budget = Arc::clone(&budget);
        let scan_progress = Arc::clone(&scan_progress);
        let walker_done = Arc::clone(&walker_done);
        let skipped_not_image = Arc::clone(&skipped_not_image);
        let ignored_floor = Arc::clone(&ignored_floor);
        let embed_ctx = embed_ctx.clone();
        workers.push(thread::spawn(move || {
            // Budget-starved units wait HERE (worker-local, oldest
            // first) — not in a try_send spin: a spinning worker stops
            // receiving, so a full queue never drains (and, fused, the
            // bytes it holds never hand off). A deferred unit cannot
            // strand the exit check either: feed_done() needs
            // done >= discovered and a deferred unit is not done yet.
            let mut deferred: VecDeque<FileTask> = VecDeque::new();
            let task = 'unit: loop {
                // Oldest deferral first: it needs budget room, not
                // queue space — and this receive loop is what makes
                // room appear.
                if let Some(task) = deferred.pop_front() {
                    if budget.try_reserve(task.size_bytes) {
                        break 'unit task;
                    }
                    deferred.push_front(task);
                }
                let received = {
                    let rx = task_rx.lock().expect("task channel mutex poisoned");
                    // Acquire: pairs with the walker's Release store — a
                    // true flag guarantees the full `discovered` count
                    // is visible.
                    if walker_done.load(Ordering::Acquire)
                        && scan_progress.feed_done()
                    {
                        if let Some(fused) = embed_ctx.as_ref() {
                            fused.release_feeder();
                        }
                        return;
                    }
                    rx.recv_timeout(Duration::from_millis(5))
                };
                match received {
                    Ok(task) => {
                        // Budget gate: no room → defer worker-locally
                        // and keep receiving (a try_send spin would
                        // stop the drain it depends on).
                        if budget.try_reserve(task.size_bytes) {
                            break 'unit task;
                        }
                        deferred.push_back(task);
                    }
                    Err(RecvTimeoutError::Timeout) => {}
                    Err(RecvTimeoutError::Disconnected) => {
                        if let Some(fused) = embed_ctx.as_ref() {
                            fused.release_feeder();
                        }
                        return;
                    }
                }
            };
            let reserved = task.size_bytes;
            let keep_source = embed_ctx.is_some();
            match process_unit(
                task,
                keep_source,
                reserved,
                &budget,
                &skipped_not_image,
                &ignored_floor,
            ) {
                None => {
                    // rejected: counted as processed
                    scan_progress.done.fetch_add(1, Ordering::Relaxed);
                }
                Some(out) => match (out.source, embed_ctx.as_ref()) {
                    // light mode: row goes straight out
                    (None, _) => {
                        let _ = event_tx.send(pipeline::Event::Row(out.row));
                        scan_progress.done.fetch_add(1, Ordering::Relaxed);
                    }
                    // light mode without embed: buffer already released
                    // inside the unit
                    (Some(_), None) => {
                        let _ = event_tx.send(pipeline::Event::Row(out.row));
                        scan_progress.done.fetch_add(1, Ordering::Relaxed);
                    }
                    // fused, already embedded in an older run OR a
                    // duplicate claimed in-flight: row goes out, the
                    // buffer dies here
                    (Some(source), Some(fused))
                        if fused.embedded.contains(&out.content_hash)
                            || !fused.claimed.lock().expect("claimed").insert(out.content_hash.clone()) =>
                    {
                        budget.release(out.budget_bytes);
                        drop(source);
                        fused
                            .counters
                            .lock()
                            .expect("counters")
                            .already += 1;
                        let _ = event_tx.send(pipeline::Event::Row(out.row));
                        scan_progress.done.fetch_add(1, Ordering::Relaxed);
                    }
                    // fused, new content: buffer crosses into Preprocess
                    // (the scan unit is done; the heavy stage takes over
                    // the budget reservation)
                    (Some(source), Some(fused)) => {
                        fused.dispatched.fetch_add(1, Ordering::Relaxed);
                        fused
                            .heavy_progress
                            .discovered
                            .fetch_add(1, Ordering::Relaxed);
                        let _ = fused.hashed_tx.send(pipeline::PreprocTask::Bytes {
                            content_hash: out.content_hash,
                            source,
                            budget_bytes: out.budget_bytes,
                            row: Some(out.row),
                        });
                        scan_progress.done.fetch_add(1, Ordering::Relaxed);
                    }
                },
            }
        }));
    }
    drop(task_tx); // main's copy; the walker holds theirs
    // Fused: spawn the Preprocess + Infer stages and the DB producer
    // for older still-missing contents.
    let mut stage_handles: Vec<thread::JoinHandle<()>> = Vec::new();
    if let (Some(fused), Some(sessions)) = (&embed_ctx, sessions) {
        let k = sessions.len();
        let cores = thread::available_parallelism().map(|n| n.get()).unwrap_or(4);
        let d_workers = (cores.saturating_sub(k)).clamp(1, 12);
        println!(
            "enriching fused: {} old content(s) on top of this scan — {} infer session(s) x 1 thread, {} preprocess worker(s)",
            contents_old.len(),
            k,
            d_workers
        );
        let hashed_rx = Arc::new(std::sync::Mutex::new(hashed_rx));
        let tensor_rx = Arc::new(std::sync::Mutex::new(tensor_rx));
        stage_handles = spawn_embed_stages(
            hashed_rx,
            tensor_rx,
            tensor_tx.clone(),
            event_tx.clone(),
            Arc::clone(&budget),
            Arc::clone(&heavy_progress),
            Arc::clone(&heavy_feed_done),
            Arc::clone(&fused.counters),
            sessions,
            d_workers,
        );
        // DB producer: older contents that still lack an embedding.
        let fused = Arc::clone(fused);
        let all_paths = all_paths.clone();
        let contents_old = contents_old.clone();
        thread::spawn(move || {
            for h in &contents_old {
                if fused.embedded.contains(h) {
                    continue; // already embedded in an older run
                }
                // Find a live path BEFORE claiming: a claim left on a
                // pathless hash would block the scan from embedding the
                // same bytes when they reappear at a new path later in
                // this walk.
                let Some(path) = all_paths.get(h).and_then(|paths| {
                    paths.iter().find(|p| Path::new(p).exists()).cloned().map(PathBuf::from)
                }) else {
                    fused.missing.fetch_add(1, Ordering::Relaxed);
                    continue;
                };
                // Claim at the last moment. The Mutex insert is atomic,
                // so the scan and the producer still never dispatch the
                // same hash twice: whoever inserts first wins, the other
                // stands down.
                if !fused.claimed.lock().expect("claimed").insert(h.clone()) {
                    continue; // the scan claimed it
                }
                fused
                    .heavy_progress
                    .discovered
                    .fetch_add(1, Ordering::Relaxed);
                fused.dispatched.fetch_add(1, Ordering::Relaxed);
                if fused
                    .hashed_tx
                    .send(pipeline::PreprocTask::File { content_hash: h.clone(), path })
                    .is_err()
                {
                    break; // preprocess pool is gone
                }
            }
            fused.release_feeder();
        });
    }
    drop(hashed_tx); // main's copy; the fused context holds theirs
    drop(tensor_tx); // main's copy; preprocess workers hold theirs
    drop(event_tx);  // main's copy; workers/stages/producer hold theirs

    // Collector: one event channel, one consumer (the main thread).
    // The channel closes when every producer/worker exits; in fused
    // mode that is gated by the feeders counter hitting zero.
    let mut rows: Vec<db::ImageRow> = Vec::new();
    let mut newly: Vec<(String, Vec<f32>)> = Vec::new();
    let mut embed_failed = 0usize;
    for ev in event_rx {
        match ev {
            pipeline::Event::Row(row) => rows.push(row),
            pipeline::Event::Embedded { content_hash, embedding } => {
                newly.push((content_hash, embedding));
            }
            pipeline::Event::EmbedFailed => embed_failed += 1,
        }
    }
    for worker in workers {
        worker.join().expect("worker thread panicked");
    }
    producer.join().expect("producer thread panicked");
    for handle in stage_handles {
        handle.join().expect("stage thread panicked");
    }
    let _ = stop_tx.send(());
    reporter.join().expect("reporter thread panicked");

    rows.sort_unstable_by(|a, b| a.path_hash.cmp(&b.path_hash));

    let rebuild = existing_rows == 0
        || (rows.len() as f64) > REBUILD_RATIO * existing_rows as f64;
    {
        let tx = conn.transaction()?;
        if rebuild {
            db::drop_indexes(&tx)?;
        }
        for row in &rows {
            db::insert_image(&tx, row, &hostname, now)?;
        }
        // No-op in incremental mode; the bulk (re)build in rebuild mode.
        db::create_indexes(&tx)?;
        tx.commit()?;
    }

    // Fused: persist the embeddings that streamed through the stages —
    // AFTER the scan rows are committed: if the vector save fails, the
    // committed rows stay in the DB for a later enrichment retry
    // (--generate-embeddings feeds still-missing contents from the DB).
    if let Some(store) = store.as_mut() {
        for (content_hash, embedding) in &newly {
            store.semantic_add(content_hash, embedding)?;
        }
        if !newly.is_empty() {
            // legacy-F32 migration on save (see the standalone pass)
            let mut keys: Vec<u64> =
                contents_old.iter().filter_map(|h| vecsearch::key_of(h).ok()).collect();
            keys.extend(rows.iter().filter_map(|r| vecsearch::key_of(&r.content_hash).ok()));
            keys.sort_unstable();
            keys.dedup();
            let migrated = store.quantize_semantic_f16(&keys)?;
            if migrated > 0 {
                eprintln!(
                    "vec: migrated {} semantic embedding(s) F32 → F16 (file halves on save)",
                    migrated
                );
            }
            store.save()?;
        }
    }
    let scan_elapsed = started.elapsed();

    let skipped_zero = skipped_zero_byte.load(Ordering::Relaxed);
    let skipped_img = skipped_not_image.load(Ordering::Relaxed);
    let skipped_big = skipped_oversize.load(Ordering::Relaxed);
    println!(
        "indexed {} image(s) under {} in {:.1?} ({} worker threads)",
        rows.len(),
        root.display(),
        scan_elapsed,
        n_workers
    );
    println!(
        "  ignored: {} (empty: {}, non-image or corrupt: {}, oversize: {})",
        skipped_zero + skipped_img + skipped_big,
        skipped_zero,
        skipped_img,
        skipped_big
    );
    println!(
        "db: {} — appended {} row(s), table now {} row(s) [insert: {}]",
        db_path.display(),
        rows.len(),
        existing_rows + rows.len() as i64,
        if rebuild { "index rebuild" } else { "incremental" }
    );
    println!("hint: run --generate-phash and/or --generate-embeddings to enrich, then --search to query");

    // Fused summary: same format as the standalone pass, computed from
    // the stage counters (already = dup skips + older-run hits).
    if let Some(fused) = &embed_ctx {
        let c = fused.counters.lock().expect("counters");
        let missing = fused.missing.load(Ordering::Relaxed);
        let dispatched = fused.dispatched.load(Ordering::Relaxed);
        // Content totals are DISTINCT content hashes: rows are file
        // observations (duplicate files share one content) and a
        // content present in both this scan and older runs counts
        // once. dispatched/missing classify each content exactly once,
        // so the remainder is "already embedded in an older run".
        let mut contents: HashSet<&String> = contents_old.iter().collect();
        contents.extend(rows.iter().map(|r| &r.content_hash));
        let total = contents.len();
        let already_total = total
            .saturating_sub(dispatched as usize)
            .saturating_sub(missing as usize);
        println!(
            "embeddings: {} content(s) total — already embedded: {}, newly embedded: {} ({} file(s) missing, {} failed) in {:.1?} — avg {:.1} ms/content ({:.1} content(s)/s)",
            total,
            already_total,
            newly.len(),
            missing,
            embed_failed,
            started.elapsed(),
            started.elapsed().as_secs_f64() * 1000.0 / dispatched.max(1) as f64,
            dispatched.max(1) as f64 / started.elapsed().as_secs_f64().max(0.001),
        );
        let _already_counter = c.already;
        if let Some(store) = store.as_ref() {
            println!(
                "vec: {} semantic embeddings → {}",
                store.semantic_size(),
                vecsearch::index_path(db_path).display()
            );
        }
        println!(
            "fused total: scan {:.1?} + fused stages {:.1?} = {:.1?} (one process — --create --generate-embeddings)",
            scan_elapsed,
            started.elapsed().saturating_sub(scan_elapsed),
            started.elapsed()
        );
    }

    // End-of-run report: raw counters plus the derived per-file cost.
    let processed_files = scan_progress.done.load(Ordering::Relaxed);
    let secs = scan_elapsed.as_secs_f64();
    println!(
        "report: processed {} file(s) in {:.1?} — avg {:.2} ms/file ({:.0} file(s)/s)",
        processed_files,
        scan_elapsed,
        if processed_files > 0 { secs * 1000.0 / processed_files as f64 } else { 0.0 },
        if secs > 0.0 { processed_files as f64 / secs } else { 0.0 },
    );
    Ok(())
}

