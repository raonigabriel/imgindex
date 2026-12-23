//! Unit-of-work pipeline: ONE file read, the shared buffer handed from
//! stage to stage, an in-flight RAM budget for the raw buffers, and
//! safety caps everywhere.
//!
//! Stages (the types that cross queues):
//!   FileTask (walker) → [UoW Simple: read 1x + sniff + SHA-256 + dims + metadata]
//!     → PreprocTask::Bytes (live raw bytes: Arc<Vec<u8>>) → [UoW Preprocess: decode →
//!     resize → tensor; the raw Arc dies here] → TensorUnit → [UoW Infer: ORT →
//!     embedding] → EmbeddedOut.
//!
//! Backpressure: the IO budget caps live raw bytes (a unit that
//! doesn't fit is DEFERRED in the worker's local queue while the
//! worker keeps receiving — the queue keeps draining, so the budget
//! keeps freeing; file_cap < budget guarantees every deferred unit
//! eventually fits); the typed queues cap items (classic backpressure).

use std::io::Read;
use std::sync::atomic::{AtomicU64, Ordering};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// IO budget: raw bytes (Arc<Vec<u8>>) allowed in flight in the pipeline.
pub const IO_BUDGET_BYTES: u64 = 500 * 1024 * 1024;
/// Per-file cap — MUST be smaller than the IO budget (anti-livelock
/// invariant: the largest possible item fits in an empty budget). Files
/// above this never enter the pipeline (`ignored [oversize]`).
pub const FILE_SIZE_CAP: u64 = 256 * 1024 * 1024;

/// Read at most [`FILE_SIZE_CAP`] + 1 bytes of a file. The stat that
/// gated the read passed, but the file may have GROWN since (a live
/// write mid-scan): the extra byte proves it now exceeds the cap, and
/// the caller rejects the file instead of slurping it whole.
pub fn read_capped(path: &Path) -> std::io::Result<Vec<u8>> {
    let file = std::fs::File::open(path)?;
    let mut buf = Vec::new();
    file.take(FILE_SIZE_CAP + 1).read_to_end(&mut buf)?;
    Ok(buf)
}

/// In-flight RAM budget. `try_reserve` gates the read; the caller
/// defers the unit (worker-local queue) when it returns `false`.
/// `settle` reconciles the reservation (stat size) against the bytes
/// actually read (the file may have grown between stat and read —
/// reads are capped at FILE_SIZE_CAP + 1 bytes, so growth is tolerated
/// only up to the cap).
pub struct IoBudget {
    used: Mutex<u64>,
    max: u64,
}

impl IoBudget {
    pub fn new(max: u64) -> Self {
        Self { used: Mutex::new(0), max }
    }

    pub fn try_reserve(&self, want: u64) -> bool {
        let mut used = self.used.lock().expect("io budget poisoned");
        if *used + want <= self.max {
            *used += want;
            true
        } else {
            false
        }
    }

    pub fn settle(&self, reserved: u64, actual: u64) {
        let mut used = self.used.lock().expect("io budget poisoned");
        *used = (*used + actual).saturating_sub(reserved);
    }

    pub fn release(&self, bytes: u64) {
        let mut used = self.used.lock().expect("io budget poisoned");
        *used = used.saturating_sub(bytes);
    }
}

/// Feed progress: `discovered` is incremented by the producer for each
/// task created (once per file); `done` when it has been actually
/// PROCESSED (deferred doesn't count). The pipeline terminates when
/// the producer is done AND done == discovered — so a unit parked in
/// a worker's defer queue always holds the stage open until it runs.
pub struct Progress {
    pub discovered: AtomicU64,
    pub done: AtomicU64,
}

impl Progress {
    pub fn new() -> Self {
        Self { discovered: AtomicU64::new(0), done: AtomicU64::new(0) }
    }

    pub fn feed_done(&self) -> bool {
        self.done.load(Ordering::Relaxed) >= self.discovered.load(Ordering::Relaxed)
    }
}

/// Heavy-standalone task: bytes still on disk — the Preprocess worker
/// does stat → budget gate → read (a single read).
pub struct HeavyTask {
    pub content_hash: String,
    pub path: PathBuf,
}

/// Preprocess stage input: bytes already in memory (fused mode — the
/// UoW Simple shares the buffer) or a disk path (heavy-standalone).
/// `row` is filled in fused mode: the scan observation is ALWAYS
/// emitted, even when decode/inference fail.
pub enum PreprocTask {
    Bytes {
        content_hash: String,
        source: Arc<Vec<u8>>,
        budget_bytes: u64,
        row: Option<crate::db::ImageRow>,
    },
    File {
        content_hash: String,
        path: PathBuf,
    },
}

/// Post-UoW-Preprocess unit: the small blob (normalized CHW tensor,
/// ~786 KB) that crosses the queue into inference.
pub struct TensorUnit {
    pub content_hash: String,
    pub tensor: crate::embed::VisionTensor,
}

/// Events the pipeline hands back to the CLI (collected over a single
/// channel — no select across multiple mpsc). The scan row is ALWAYS
/// emitted, even when decode/inference fail: the observation belongs to
/// the scan; the failed enrichment is counted separately.
pub enum Event {
    Row(crate::db::ImageRow),
    Embedded { content_hash: String, embedding: Vec<f32> },
    EmbedFailed,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budget_gates_settles_and_releases() {
        let b = IoBudget::new(1000);
        assert!(b.try_reserve(600));
        assert!(!b.try_reserve(500), "600+500 > 1000: re-enqueue");
        b.settle(600, 700); // file grew between stat and read: 700 live
        assert!(b.try_reserve(300)); // 700+300 == 1000: exact fit
        assert!(!b.try_reserve(1), "budget full: re-enqueue");
        b.settle(300, 200); // file shrank: 900 live
        b.release(700); // buffer handed back by the preprocess stage
        assert!(b.try_reserve(800)); // 200+800 == 1000: exact fit again
        b.release(1000);
        b.release(50); // saturating: never negative
        assert!(b.try_reserve(1000), "exact fit on an empty budget");
    }

    #[test]
    fn progress_done_tracks_discovered() {
        let p = Progress::new();
        p.discovered.fetch_add(2, Ordering::Relaxed);
        assert!(!p.feed_done());
        p.done.fetch_add(1, Ordering::Relaxed);
        assert!(!p.feed_done());
        p.done.fetch_add(1, Ordering::Relaxed);
        assert!(p.feed_done());
    }
}
