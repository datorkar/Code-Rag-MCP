//! Model downloads with progress.
//!
//! FastEmbed downloads missing files itself but only reports progress to a
//! terminal, so the large files are fetched into the same cache beforehand.
//! A download runs on its own thread: cancelling an index build only stops
//! waiting for it, and the next build picks up the running (or finished) one.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use anyhow::{anyhow, bail, Context, Result};

/// `(file name, bytes done, bytes total)`; total is 0 until it is known.
pub type OnDownload<'a> = &'a mut (dyn FnMut(&str, u64, u64) + Send);

#[derive(Default)]
struct Download {
    done: AtomicU64,
    total: AtomicU64,
    result: Mutex<Option<std::result::Result<(), String>>>,
}

struct Counter(Arc<Download>);

impl hf_hub::api::Progress for Counter {
    fn init(&mut self, size: usize, _filename: &str) {
        // Also called when a transfer (re)starts; `update` then adds what a
        // resumed download already has.
        self.0.total.store(size as u64, Ordering::Relaxed);
        self.0.done.store(0, Ordering::Relaxed);
    }
    fn update(&mut self, size: usize) {
        self.0.done.fetch_add(size as u64, Ordering::Relaxed);
    }
    fn finish(&mut self) {}
}

pub(crate) fn cache(cache_dir: &Path) -> hf_hub::Cache {
    // Same rule as FastEmbed, so both use one cache.
    hf_hub::Cache::new(std::env::var("HF_HOME").map(Into::into).unwrap_or(cache_dir.to_path_buf()))
}

pub(crate) fn api(cache_dir: &Path) -> Result<hf_hub::api::sync::Api> {
    let mut b = hf_hub::api::sync::ApiBuilder::from_cache(cache(cache_dir)).with_progress(false);
    if let Some(e) = std::env::var("HF_ENDPOINT").ok().filter(|e| !e.trim().is_empty()) {
        b = b.with_endpoint(e.trim().trim_end_matches('/').to_string());
    }
    b.build().context("initialising Hugging Face client")
}

/// Join the running download of this file, or start one.
fn start(cache_dir: &Path, repo: &str, file: &str) -> Arc<Download> {
    static ACTIVE: OnceLock<Mutex<HashMap<String, Arc<Download>>>> = OnceLock::new();
    let active = ACTIVE.get_or_init(Default::default);
    let key = format!("{}|{repo}|{file}", cache_dir.display());
    let mut map = active.lock().unwrap();
    if let Some(d) = map.get(&key) {
        return d.clone();
    }
    let d = Arc::new(Download::default());
    map.insert(key.clone(), d.clone());
    let (out, dir, repo, file) = (d.clone(), cache_dir.to_path_buf(), repo.to_string(), file.to_string());
    std::thread::spawn(move || {
        tracing::info!("downloading {repo}/{file}");
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| -> Result<()> {
            api(&dir)?.model(repo.clone()).download_with_progress(&file, Counter(out.clone()))?;
            Ok(())
        }));
        let res = match res {
            Ok(r) => r.map_err(|e| format!("{e:#}")),
            Err(_) => Err("download failed unexpectedly".to_string()),
        };
        *out.result.lock().unwrap() = Some(res);
        ACTIVE.get_or_init(Default::default).lock().unwrap().remove(&key);
    });
    d
}

/// Fetch the files of `repo` that are not cached yet, one after the other.
pub(crate) async fn fetch(
    cache_dir: &Path,
    repo: &str,
    files: &[String],
    cancel: &AtomicBool,
    on_progress: OnDownload<'_>,
) -> Result<()> {
    for file in files {
        if cache(cache_dir).model(repo.to_string()).get(file).is_some() {
            continue;
        }
        let d = start(cache_dir, repo, file);
        loop {
            if cancel.load(Ordering::Relaxed) {
                bail!(crate::Cancelled);
            }
            on_progress(file, d.done.load(Ordering::Relaxed), d.total.load(Ordering::Relaxed));
            if let Some(r) = d.result.lock().unwrap().as_ref() {
                r.as_ref().map_err(|e| anyhow!("downloading {repo}/{file}: {e}"))?;
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
    }
    Ok(())
}
