//! Early model warm-up (feat/pipeline-uow, etapa 2): as soon as the CLI
//! parse says SigLIP 2 is part of the plan (fused or standalone heavy
//! pass), a background thread starts fetching/verifying the Hugging Face
//! cache and building the inference session — OVERLAPPING with whatever
//! runs first (the scan in the fused mode, the DB open otherwise). The
//! stage that needs the model blocks on the handle only when it is
//! actually about to use it.

use std::sync::mpsc::{channel, Receiver};

/// Handle to a resource being prepared on a background thread. Generic
/// so tests can exercise the mechanics without loading any model.
pub struct WarmupHandle<T> {
    rx: Receiver<Result<T, String>>,
}

impl<T: Send + 'static> WarmupHandle<T> {
    /// Start preparing `build` on a background thread right now.
    pub fn spawn<F>(build: F) -> Self
    where
        F: FnOnce() -> Result<T, String> + Send + 'static,
    {
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            // the receiver half dying (CLI error-exited before the model
            // was needed) must not panic the thread
            let _ = tx.send(build());
        });
        Self { rx }
    }

    /// Block until the resource is ready (or the build failed). Panics
    /// propagate as a String error: a panic in the builder thread means
    /// the model pipeline is unusable and the stage will report it.
    pub fn get(self) -> Result<T, String> {
        self.rx.recv().unwrap_or_else(|_| {
            Err("model warm-up thread terminated unexpectedly".to_string())
        })
    }
}

/// Builds K SigLIP 2 vision inference sessions (plus fetching/verifying
/// every model file in the Hugging Face cache — first run downloads
/// ~416 MB). Runs on a background thread: the CLI spawns it at parse
/// time, the scan overlaps the whole load, and the inference pool
/// blocks on the handle only when its first tensor is ready.
pub fn spawn_vision_sessions(
    sessions: usize,
    intra_threads: usize,
) -> WarmupHandle<Vec<crate::embed::InferSession>> {
    WarmupHandle::spawn(move || {
        let fetched = crate::embed::ensure_models()?;
        crate::embed::report_fetched(&fetched);
        let vision_model = fetched
            .iter()
            .find(|f| f.repo_file == crate::embed::VISION_FILE)
            .map(|f| f.path.clone())
            .ok_or("vision model missing from warm-up")?;
        let mut out = Vec::with_capacity(sessions.max(1));
        for _ in 0..sessions.max(1) {
            out.push(crate::embed::InferSession::new_with_threads(
                &vision_model,
                intra_threads,
            )?);
        }
        Ok(out)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn handle_delivers_result_and_survives_dropped_receiver() {
        let h = WarmupHandle::spawn(|| Ok::<_, String>(41));
        assert_eq!(h.get().unwrap(), 41);

        // builder finishing after the receiver died must not panic
        {
            let _h = WarmupHandle::spawn(|| {
                std::thread::sleep(std::time::Duration::from_millis(50));
                Ok::<_, String>(1)
            });
        } // receiver dropped here
          // give the builder thread time to run its send into a dead channel
        std::thread::sleep(std::time::Duration::from_millis(120));
    }

    #[test]
    fn handle_propagates_build_error() {
        let h = WarmupHandle::spawn(|| Err::<u8, _>("boom".to_string()));
        assert_eq!(h.get().unwrap_err(), "boom");
    }
}
