//! Incremental index synchronisation: walk -> hash -> diff -> delete stale ->
//! chunk -> length-sorted batched embedding -> upsert -> rebuild FTS.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::Serialize;

use crate::chunker::{chunk_file, Chunk};
use crate::config::{AppConfig, IndexConfig};
use crate::embedder;
use crate::extract::{self, ReadError};
use crate::lock::FileLock;
use crate::manifest::{self, Manifest};
use crate::paths::Paths;
use crate::store::{self, ChunkStore};
use crate::{walker, Cancelled};

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    #[default]
    Waiting,
    Scanning,
    Hashing,
    Deleting,
    Chunking,
    DownloadingModel,
    LoadingModel,
    Embedding,
    BuildingIndex,
    Done,
    Cancelled,
    Error,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct Progress {
    pub index_id: String,
    pub phase: Phase,
    pub files_scanned: usize,
    pub files_total: usize,
    pub files_changed: usize,
    pub chunks_embedded: usize,
    pub chunks_total: usize,
    pub chunks_per_sec: f64,
    pub elapsed_secs: f64,
    /// Estimated seconds left for embedding, based on token throughput (chunks
    /// are processed short-to-long, so chunks/s alone underestimates).
    pub eta_secs: Option<f64>,
    /// Chunking phase: files chunked so far / files to chunk.
    pub files_chunked: usize,
    pub files_to_chunk: usize,
    /// Index phase: completed steps / total steps (0/0 outside that phase).
    pub index_step: usize,
    pub index_steps: usize,
    /// Model download: bytes so far / total (0 = unknown).
    pub download_done: u64,
    pub download_total: u64,
    pub message: Option<String>,
    /// Known once the model is loaded.
    pub model: Option<embedder::RunningModel>,
}

pub type ProgressFn = Arc<dyn Fn(&Progress) + Send + Sync>;

#[derive(Clone, Default)]
pub struct SyncOptions {
    pub force_full: bool,
    pub cancel: Arc<AtomicBool>,
    pub progress: Option<ProgressFn>,
    /// How long to wait for the index lock. `None` = wait forever.
    pub lock_timeout: Option<Duration>,
    /// Refuse (without touching anything) if a full rebuild is needed or more
    /// than this many files changed. Used by search-triggered auto-sync.
    pub max_changed_files: Option<usize>,
    /// Refuse (without touching anything) when a full (re)build is needed.
    /// Used by the MCP `reindex_path` tool.
    pub deny_full: bool,
}

/// Returned by a capped sync that would be too large to run inline.
#[derive(Debug, Clone, thiserror::Error)]
pub enum SyncTooLarge {
    #[error("index needs a full (re)build, which only runs in the All-Index app")]
    FullRebuild,
    #[error("{changed} files changed (auto-sync limit is {cap})")]
    TooManyFiles { changed: usize, cap: usize },
}

/// Seconds spent per phase (writing overlaps embedding).
#[derive(Debug, Clone, Copy, Serialize, Default)]
pub struct PhaseTimings {
    pub scan: f64,
    pub delete: f64,
    pub chunk: f64,
    /// Waited for the model; it loads while files are scanned and chunked.
    pub load_model: f64,
    pub embed: f64,
    pub write: f64,
    pub index: f64,
    /// Index phase split: compaction, keyword index, path index, cleanup.
    pub index_steps: [f64; 4],
}

impl std::fmt::Display for PhaseTimings {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "scan {:.1}s · chunk {:.1}s · model {:.1}s · embed {:.1}s · write {:.1}s · index {:.1}s",
            self.scan, self.chunk, self.load_model, self.embed, self.write, self.index
        )?;
        let [c, k, p, u] = self.index_steps;
        if c + k + p + u > 0.0 {
            write!(f, " [compact {c:.1}s · keyword {k:.1}s · path {p:.1}s · cleanup {u:.1}s]")?;
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct SyncReport {
    pub index_id: String,
    pub full_rebuild: bool,
    pub files_scanned: usize,
    pub files_added: usize,
    pub files_modified: usize,
    pub files_removed: usize,
    /// Changed files that could not be read; retried by the next sync.
    pub files_unreadable: usize,
    /// Changed files without usable text (scanned, password protected, binary).
    pub files_no_text: usize,
    /// Documents of which a part is missing (unreadable sheets or pages, cut off).
    pub files_partial: usize,
    pub chunks_embedded: usize,
    /// Chunks whose vector was reused (unchanged text or duplicate in this sync).
    pub chunks_reused: usize,
    pub total_chunks: usize,
    pub duration_secs: f64,
    pub timings: PhaseTimings,
    /// `None` when nothing had to be embedded.
    pub model: Option<embedder::RunningModel>,
}

struct Reporter {
    p: Progress,
    start: Instant,
    embed_start: Option<Instant>,
    tokens_total: usize,
    tokens_done: usize,
    cb: Option<ProgressFn>,
    last_emit: Instant,
}

impl Reporter {
    fn emit(&mut self, force: bool) {
        self.p.elapsed_secs = self.start.elapsed().as_secs_f64();
        if let Some(t) = self.embed_start {
            let s = t.elapsed().as_secs_f64();
            if s > 0.0 {
                self.p.chunks_per_sec = self.p.chunks_embedded as f64 / s;
                if self.tokens_done > 0 {
                    let rate = self.tokens_done as f64 / s;
                    self.p.eta_secs = Some(self.tokens_total.saturating_sub(self.tokens_done) as f64 / rate);
                }
            }
        }
        if force || self.last_emit.elapsed() >= Duration::from_millis(100) {
            self.last_emit = Instant::now();
            if let Some(cb) = &self.cb {
                cb(&self.p);
            }
        }
    }
    fn phase(&mut self, phase: Phase, msg: impl Into<Option<String>>) {
        self.p.phase = phase;
        self.p.message = msg.into();
        self.emit(true);
    }
}

/// CPU pool for hashing/chunking: all logical threads, or all but 2 in
/// low-impact mode (same rule as ONNX Runtime's threads).
fn cpu_pool(threads: Option<usize>) -> Result<rayon::ThreadPool> {
    let mut b = rayon::ThreadPoolBuilder::new().stack_size(16 << 20).thread_name(|i| format!("rag-cpu-{i}"));
    if let Some(n) = threads {
        b = b.num_threads(n);
    }
    Ok(b.build()?)
}

/// Wait for the index lock; cancelling stops the wait.
async fn lock_index(path: &std::path::Path, timeout: Option<Duration>, cancel: &AtomicBool) -> Result<Option<FileLock>> {
    let start = Instant::now();
    loop {
        check(cancel)?;
        if let Some(l) = FileLock::try_exclusive(path)? {
            return Ok(Some(l));
        }
        if timeout.is_some_and(|t| start.elapsed() >= t) {
            return Ok(None);
        }
        tokio::time::sleep(Duration::from_millis(150)).await;
    }
}

fn check(cancel: &AtomicBool) -> Result<()> {
    if cancel.load(Ordering::Relaxed) {
        bail!(Cancelled);
    }
    Ok(())
}

pub async fn sync_index(paths: &Paths, index_id: &str, opts: SyncOptions) -> Result<SyncReport> {
    let mut rep = Reporter {
        p: Progress {
            index_id: index_id.to_string(),
            ..Default::default()
        },
        start: Instant::now(),
        embed_start: None,
        tokens_total: 0,
        tokens_done: 0,
        cb: opts.progress.clone(),
        last_emit: Instant::now(),
    };
    // GPU detection decides thread counts and batch sizes below.
    crate::runtime::ready().await;
    let _priority = (AppConfig::load(paths).map(|c| c.resource_mode != crate::config::ResourceMode::Max).unwrap_or(true))
        .then(crate::runtime::BackgroundPriority::enter);
    let result = sync_inner(paths, index_id, &opts, &mut rep).await;
    // Free the extra GPU/CPU sessions used for parallel batches.
    embedder::drop_worker_sessions();
    match &result {
        Ok(r) => rep.phase(
            Phase::Done,
            format!(
                "+{} ~{} -{} files, {} chunks embedded, {} total",
                r.files_added, r.files_modified, r.files_removed, r.chunks_embedded, r.total_chunks
            ),
        ),
        Err(e) if e.is::<Cancelled>() => rep.phase(Phase::Cancelled, "cancelled".to_string()),
        Err(e) => rep.phase(Phase::Error, format!("{e:#}")),
    }
    result
}

/// How many copies of the model to load.
#[derive(Clone, Copy)]
enum Sessions {
    Fixed(usize),
    /// As many as this much video memory allows, which depends on the variant
    /// that could be loaded.
    Fit(u64),
}

/// The embedding model, downloaded and loaded in the background while files are
/// scanned and chunked. Dropping it stops the work at the next step.
struct ModelLoad {
    task: tokio::task::JoinHandle<Result<Vec<embedder::SharedEmbedder>>>,
    stage: tokio::sync::watch::Receiver<LoadStage>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum LoadStage {
    Downloading(u64, u64),
    Loading,
}

impl ModelLoad {
    fn start(paths: &Paths, cfg: &IndexConfig, app: &AppConfig, max_len: usize, want: Sessions, cancel: Arc<AtomicBool>) -> Self {
        let (tx, stage) = tokio::sync::watch::channel(LoadStage::Loading);
        let (model, variant, dir) = (cfg.embed_model.clone(), cfg.model_variant(app), paths.models_dir());
        let (ep, threads) = (app.execution_provider, app.intra_threads());
        let task = tokio::spawn(async move {
            embedder::ensure_model(&model, variant, &dir, &cancel, &mut |_, done, total| {
                tx.send_replace(LoadStage::Downloading(done, total));
            })
            .await?;
            tx.send_replace(LoadStage::Loading);
            let t = Instant::now();
            let mut sessions: Vec<embedder::SharedEmbedder> = Vec::new();
            loop {
                let w = sessions.len();
                let workers = match (want, sessions.first()) {
                    (Sessions::Fixed(n), _) => n.max(1),
                    (Sessions::Fit(_), None) => 1,
                    (Sessions::Fit(vram), Some(e)) => {
                        // Not held for long: only a search could be using it.
                        let weights = e.lock().unwrap_or_else(|e| e.into_inner()).weight_bytes();
                        crate::batching::gpu_sessions(vram, weights)
                    }
                };
                if w >= workers {
                    break;
                }
                check(&cancel)?;
                let (model, dir) = (model.clone(), dir.clone());
                sessions.push(
                    tokio::task::spawn_blocking(move || embedder::cached_worker(&model, ep, &dir, max_len, variant, threads, w))
                        .await??,
                );
            }
            tracing::info!("{model} ready in {:.1}s ({} session(s))", t.elapsed().as_secs_f64(), sessions.len());
            Ok(sessions)
        });
        Self { task, stage }
    }

    /// Wait for the sessions, reporting what is still being done. Also returns
    /// the seconds spent waiting for the load (not the download).
    async fn wait(mut self, rep: &mut Reporter, name: &str) -> Result<(Vec<embedder::SharedEmbedder>, f64)> {
        let mut loading: Option<Instant> = None;
        while !self.task.is_finished() {
            let stage = *self.stage.borrow_and_update();
            match stage {
                LoadStage::Downloading(done, total) => {
                    (rep.p.download_done, rep.p.download_total) = (done, total);
                    if rep.p.phase == Phase::DownloadingModel {
                        rep.emit(false);
                    } else {
                        rep.phase(Phase::DownloadingModel, format!("downloading {name}"));
                    }
                }
                LoadStage::Loading if loading.is_none() => {
                    loading = Some(Instant::now());
                    rep.phase(Phase::LoadingModel, format!("loading {name}"));
                }
                LoadStage::Loading => {}
            }
            // The sender is gone once the task ends: only the result is left.
            if self.stage.changed().await.is_err() {
                break;
            }
        }
        let sessions = (&mut self.task).await??;
        Ok((sessions, loading.map_or(0.0, |t| t.elapsed().as_secs_f64())))
    }
}

impl Drop for ModelLoad {
    fn drop(&mut self) {
        self.task.abort();
    }
}

async fn sync_inner(
    paths: &Paths,
    index_id: &str,
    opts: &SyncOptions,
    rep: &mut Reporter,
) -> Result<SyncReport> {
    let app = AppConfig::load(paths)?;
    let cfg = app
        .index(index_id)
        .cloned()
        .ok_or_else(|| anyhow!("unknown index '{index_id}'"))?;
    let cancel = opts.cancel.clone();

    rep.phase(Phase::Waiting, "waiting for index lock".to_string());
    let _lock = lock_index(&paths.lock_file(index_id), opts.lock_timeout, &cancel)
        .await?
        .ok_or_else(|| anyhow!("index '{index_id}' is busy (being indexed by another process)"))?;

    let spec = embedder::model_spec(&cfg.embed_model)?;
    let conn = store::connect(paths).await?;
    let mut manifest = Manifest::load(paths, index_id)?;
    let existing = ChunkStore::open(&conn, index_id).await?;

    let full = opts.force_full
        || manifest.fingerprint != cfg.fingerprint()
        || (existing.is_none() && !manifest.files.is_empty());
    if full && (opts.deny_full || opts.max_changed_files.is_some()) {
        bail!(SyncTooLarge::FullRebuild);
    }
    let previous_files = manifest.files.len();
    if full {
        // In memory only: the stored index stays untouched until the scan below
        // has shown that the source is there.
        manifest = Manifest { fingerprint: cfg.fingerprint(), building: true, ..Default::default() };
    }

    // --- model (in the background) -----------------------------------------
    // Never produce chunks longer than the model can read (covers configs
    // saved before this check or edited by hand).
    let chunk_size = cfg.chunk_size.min(spec.max_chunk_chars);
    let max_len = embedder::max_length_for_chunk_size(chunk_size, spec.multilingual);
    let gpu = !matches!(app.execution_provider, crate::ExecutionProvider::Cpu) && crate::runtime::gpu_available();
    let low = app.low_impact();
    // Batches are sized to this; `None` = the CPU or an integrated GPU does the work.
    let vram = (gpu && !crate::runtime::integrated_gpu_only())
        .then(|| crate::hardware::discrete_vram().unwrap_or(crate::batching::UNKNOWN_VRAM));
    let sessions = match (app.embed_workers, vram) {
        (0, Some(v)) if !low => Sessions::Fit(v),
        (0, _) => Sessions::Fixed(1),
        (n, _) => Sessions::Fixed(n.min(8)),
    };
    let load_model = || ModelLoad::start(paths, &cfg, &app, max_len, sessions, cancel.clone());
    // A full build needs the model for sure (if the folder is there);
    // otherwise only once changed files are found.
    let mut model = (full && std::path::Path::new(&cfg.root_path).is_dir()).then(load_model);

    // --- walk + hash -------------------------------------------------------
    let mut timings = PhaseTimings::default();
    let t_scan = Instant::now();
    rep.phase(Phase::Scanning, format!("scanning {}", cfg.root_path));
    let (files, hashed) = {
        let cfg = cfg.clone();
        let cancel = cancel.clone();
        // Moved into the blocking task and handed back (no copy of a 100k-entry map).
        let prev = std::mem::take(&mut manifest.files);
        let cb = rep.cb.clone();
        let id = index_id.to_string();
        let threads = app.intra_threads();
        let res = tokio::task::spawn_blocking(move || -> Result<_> {
            let pool = cpu_pool(threads)?;
            let files = walker::walk(&cfg, &cancel)?;
            let total = files.len();
            let last = std::sync::Mutex::new(Instant::now());
            let hashed = pool.install(|| walker::hash_all(&files, &prev, &cancel, |n| {
                if let Some(cb) = &cb {
                    let mut last = last.lock().unwrap();
                    if last.elapsed() >= Duration::from_millis(100) || n == total {
                        *last = Instant::now();
                        cb(&Progress {
                            index_id: id.clone(),
                            phase: Phase::Hashing,
                            files_scanned: n,
                            files_total: total,
                            ..Default::default()
                        });
                    }
                }
            }));
            Ok((files, hashed, prev))
        })
        .await??;
        manifest.files = res.2;
        let (files, hashed) = (res.0, res.1?);
        (files, hashed)
    };
    // An empty scan of a previously indexed folder is almost always an
    // unmounted drive / unsynced workspace, not a real mass delete: keep the index.
    if files.is_empty() && previous_files > 0 && !opts.force_full {
        bail!(
            "no matching files found under '{}' (previously {}); is the folder/drive available, and do the \
             include folders / extensions still match? Use Full rebuild if the files were really removed.",
            cfg.root_path,
            previous_files
        );
    }
    if full {
        // Licence headers repeated across many files are not indexed.
        let threads = app.intra_threads();
        let list: Vec<(String, std::path::PathBuf)> =
            files.iter().map(|f| (f.rel_path.clone(), f.abs_path.clone())).collect();
        manifest.boilerplate = tokio::task::spawn_blocking(move || -> Result<Vec<String>> {
            use rayon::prelude::*;
            Ok(cpu_pool(threads)?.install(|| {
                crate::boilerplate::detect(list.par_iter().map(|(r, p)| (r.as_str(), p.as_path())))
            }))
        })
        .await??;
        if !manifest.boilerplate.is_empty() {
            tracing::info!("[{index_id}] {} shared licence header(s) excluded", manifest.boilerplate.len());
        }
        check(&cancel)?;
        tracing::info!("[{index_id}] full rebuild");
        drop(existing);
        // Table first: if we stop in between, a missing table with a filled
        // manifest makes the next sync a full rebuild again.
        ChunkStore::drop(&conn, index_id).await?;
        manifest.save(paths, index_id)?;
    }
    rep.p.files_scanned = files.len();
    rep.p.files_total = files.len();
    timings.scan = t_scan.elapsed().as_secs_f64();

    let diff = manifest::diff(&manifest.files, &hashed);
    let changed: Vec<String> = diff.changed().cloned().collect();
    rep.p.files_changed = changed.len() + diff.removed.len();
    tracing::info!(
        "[{index_id}] {} files: +{} ~{} -{} ={}",
        files.len(),
        diff.added.len(),
        diff.modified.len(),
        diff.removed.len(),
        diff.unchanged
    );

    if let Some(cap) = opts.max_changed_files {
        let n = changed.len() + diff.removed.len();
        if n > cap {
            bail!(SyncTooLarge::TooManyFiles { changed: n, cap });
        }
    }

    let store = ChunkStore::open_or_create(&conn, index_id, spec.dim).await?;
    let mut report = SyncReport {
        index_id: index_id.to_string(),
        full_rebuild: full,
        files_scanned: files.len(),
        files_added: diff.added.len(),
        files_modified: diff.modified.len(),
        files_removed: diff.removed.len(),
        timings,
        ..Default::default()
    };

    if diff.is_empty() {
        if !store.has_fts_index().await && store.count().await? > 0 {
            rep.phase(Phase::BuildingIndex, "building full-text index".to_string());
            let _ = store
                .rebuild_indices(&mut |step, steps, label| {
                    rep.p.index_step = step;
                    rep.p.index_steps = steps;
                    rep.phase(Phase::BuildingIndex, label.to_string());
                })
                .await?;
        }
        return finish(paths, index_id, &store, manifest, report, rep).await;
    }

    if model.is_none() && !changed.is_empty() {
        model = Some(load_model());
    }

    // --- delete stale chunks ----------------------------------------------
    // `added` is included too: a cancelled previous run may have left partial
    // chunks for files that never made it into the manifest.
    rep.phase(Phase::Deleting, "removing stale chunks".to_string());
    let t_del = Instant::now();
    // Vectors of the changed files' current chunks, keyed by text hash: chunks
    // whose text is unchanged are not re-embedded.
    let cache: HashMap<String, Vec<f32>> =
        if full { HashMap::new() } else { store.cached_vectors(&changed).await? };
    let to_delete: Vec<String> = diff.removed.iter().chain(changed.iter()).cloned().collect();
    if !full {
        store.delete_paths(&to_delete).await?;
    }
    for p in &to_delete {
        manifest.files.remove(p);
    }
    manifest.save(paths, index_id)?;
    report.timings.delete = t_del.elapsed().as_secs_f64();
    check(&cancel)?;

    // --- chunk ---------------------------------------------------------------
    let t_chunk = Instant::now();
    rep.phase(Phase::Chunking, format!("chunking {} files", changed.len()));
    let abs: HashMap<&str, &std::path::Path> =
        files.iter().map(|f| (f.rel_path.as_str(), f.abs_path.as_path())).collect();
    let jobs: Vec<(String, std::path::PathBuf)> = changed
        .iter()
        .filter_map(|p| abs.get(p.as_str()).map(|a| (p.clone(), a.to_path_buf())))
        .collect();
    let overlap = if cfg.chunk_overlap >= chunk_size { chunk_size / 10 } else { cfg.chunk_overlap };
    let boilerplate: std::collections::HashSet<String> = manifest.boilerplate.iter().cloned().collect();
    let no_text = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let partial = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (chunks, unreadable): (Vec<Chunk>, Vec<String>) = {
        let (no_text, partial, cfg) = (no_text.clone(), partial.clone(), cfg.clone());
        let cancel = cancel.clone();
        let threads = app.intra_threads();
        let (cb, base) = (rep.cb.clone(), rep.p.clone());
        tokio::task::spawn_blocking(move || -> Result<(Vec<Chunk>, Vec<String>)> {
            // Files are independent: chunk them in parallel, reporting progress.
            use rayon::prelude::*;
            let total = jobs.len();
            let done = std::sync::atomic::AtomicUsize::new(0);
            let last = std::sync::Mutex::new(Instant::now());
            let report = |n: usize| {
                if let Some(cb) = &cb {
                    let mut last = last.lock().unwrap();
                    if last.elapsed() >= Duration::from_millis(100) || n == total {
                        *last = Instant::now();
                        cb(&Progress { phase: Phase::Chunking, files_chunked: n, files_to_chunk: total, ..base.clone() });
                    }
                }
            };
            let per_file: Vec<Result<Vec<Chunk>, String>> = cpu_pool(threads)?.install(|| {
                jobs.par_iter()
                    .map(|(rel, path)| {
                        if cancel.load(Ordering::Relaxed) {
                            return Ok(Vec::new());
                        }
                        let format = cfg.format(rel);
                        let out = match extract::read_text(path, format, Some(&cancel)) {
                            Ok(t) => {
                                if !t.warnings.is_empty() {
                                    tracing::warn!("{rel}: {}", t.warnings.join("; "));
                                    partial.fetch_add(1, Ordering::Relaxed);
                                }
                                Ok(chunk_file(rel, &t.text, format, chunk_size, overlap, &boilerplate))
                            }
                            // Not tried again until the file changes.
                            Err(e @ ReadError::NoText(_)) => {
                                tracing::warn!("{rel}: {e}");
                                no_text.fetch_add(1, Ordering::Relaxed);
                                Ok(Vec::new())
                            }
                            Err(ReadError::Io(e)) => {
                                tracing::warn!("cannot read {}: {e}", path.display());
                                Err(rel.clone())
                            }
                        };
                        report(done.fetch_add(1, Ordering::Relaxed) + 1);
                        out
                    })
                    .collect()
            });
            check(&cancel)?;
            let (mut chunks, mut unreadable) = (Vec::new(), Vec::new());
            for f in per_file {
                match f {
                    Ok(c) => chunks.extend(c),
                    Err(rel) => unreadable.push(rel),
                }
            }
            Ok((chunks, unreadable))
        })
        .await??
    };

    let mut remaining: HashMap<String, usize> = changed.iter().map(|p| (p.clone(), 0)).collect();
    for c in &chunks {
        *remaining.get_mut(&c.rel_path).expect("chunk of changed file") += 1;
    }
    // Unreadable files (locked by another program) stay out of the manifest, so
    // the next sync tries them again.
    for p in &unreadable {
        remaining.remove(p);
    }
    report.files_unreadable = unreadable.len();
    report.files_no_text = no_text.load(Ordering::Relaxed);
    report.files_partial = partial.load(Ordering::Relaxed);
    // Files that produced no chunks are complete already.
    for (p, n) in &remaining {
        if *n == 0 {
            if let Some(e) = hashed.get(p) {
                manifest.files.insert(p.clone(), e.clone());
            }
        }
    }

    report.timings.chunk = t_chunk.elapsed().as_secs_f64();

    // --- reuse cached vectors / dedupe -----------------------------------------
    let hashes: Vec<String> =
        chunks.iter().map(|c| blake3::hash(c.embedding_input().as_bytes()).to_hex().to_string()).collect();
    let mut vecs: Vec<Option<Vec<f32>>> = hashes.iter().map(|h| cache.get(h).cloned()).collect();
    drop(cache);
    // Unique chunks that still need embedding; duplicates ride along.
    let mut dups: HashMap<&str, Vec<usize>> = HashMap::new();
    let mut unique: Vec<usize> = Vec::new();
    for (i, h) in hashes.iter().enumerate() {
        if vecs[i].is_some() {
            continue;
        }
        let entry = dups.entry(h.as_str()).or_default();
        if entry.is_empty() {
            unique.push(i);
        }
        entry.push(i);
    }
    report.chunks_reused = chunks.len() - unique.len();

    // --- writer task (overlaps embedding) ------------------------------------
    let (tx, mut rx) = tokio::sync::mpsc::channel::<WriteBatch>(2);
    let writer = {
        let store = ChunkStore { table: store.table.clone() };
        let (paths, id, dim) = (paths.clone(), index_id.to_string(), spec.dim);
        let hashed = hashed.clone();
        let mut manifest = std::mem::take(&mut manifest);
        tokio::spawn(async move {
            let mut write_secs = 0.0;
            // Saving a large manifest after every batch costs more than the
            // batch itself. What a crash loses in between is indexed again.
            let mut saved = Instant::now();
            while let Some(b) = rx.recv().await {
                let t = Instant::now();
                if let Err(e) = store.add(&b.chunks, &b.hashes, b.vecs, dim).await {
                    let _ = manifest.save(&paths, &id);
                    return Err(e);
                }
                for c in &b.chunks {
                    let n = remaining.get_mut(&c.rel_path).expect("tracked");
                    *n -= 1;
                    if *n == 0 {
                        if let Some(e) = hashed.get(&c.rel_path) {
                            manifest.files.insert(c.rel_path.clone(), e.clone());
                        }
                    }
                }
                if saved.elapsed() >= MANIFEST_SAVE_INTERVAL {
                    manifest.save(&paths, &id)?;
                    saved = Instant::now();
                }
                write_secs += t.elapsed().as_secs_f64();
            }
            manifest.save(&paths, &id)?;
            anyhow::Ok((manifest, write_secs))
        })
    };
    const FLUSH_ROWS: usize = 2048;
    const MANIFEST_SAVE_INTERVAL: Duration = Duration::from_secs(10);
    let mut pending = WriteBatch::default();

    // Errors are collected, not returned: the writer must finish before the
    // index lock is released, and its own error (e.g. disk full) is the cause
    // when sending to it fails.
    let embedded: Result<bool> = async {
        // Reused chunks go straight to the writer.
        for i in 0..chunks.len() {
            if let Some(v) = vecs[i].take() {
                pending.push(&chunks[i], &hashes[i], v);
                if pending.len() >= FLUSH_ROWS {
                    tx.send(std::mem::take(&mut pending)).await.map_err(|_| anyhow!("writer stopped"))?;
                }
            }
        }

        // --- embed (length-sorted, token-budget batches) --------------------------
        // Longest first: out-of-memory shows up immediately, and the token-based
        // ETA is accurate from the start.
        unique.sort_by_key(|&i| std::cmp::Reverse(chunks[i].text.len()));
        let tokens: Vec<usize> =
            unique.iter().map(|&i| crate::batching::est_tokens(chunks[i].text.len(), max_len)).collect();
        rep.p.chunks_total = unique.len();
        rep.tokens_total = tokens.iter().sum();

        let mut cancelled = false;
        if !unique.is_empty() {
            let load = model.take().unwrap_or_else(load_model);
            let (workers, waited) = load.wait(rep, &spec.id).await?;
            report.timings.load_model = waited;

            // What a batch may use: video memory is the limit that matters, the
            // token budget only keeps batches at a sensible size.
            let limit = {
                let e = workers[0].lock().unwrap();
                let running =
                    embedder::RunningModel::new(&e, cfg.model_variant(&app), app.execution_provider, workers.len());
                rep.p.model = Some(running.clone());
                report.model = Some(running);
                let limit = match vram {
                    Some(v) => crate::batching::gpu_batch_limit(v, e.weight_bytes(), workers.len()),
                    None => SYSTEM_BATCH_BYTES,
                };
                tracing::info!(
                    "[{index_id}] {:?} model, {} session(s), up to {} MB per batch{}",
                    e.variant,
                    workers.len(),
                    limit >> 20,
                    vram.map_or(String::new(), |v| format!(" ({:.1} GB video memory)", v as f64 / (1u64 << 30) as f64))
                );
                limit
            };
            // The budget is the total across workers: each in-flight batch gets its share.
            let total_budget = match app.embed_token_budget {
                0 if gpu && !low => crate::batching::GPU_TOKEN_BUDGET,
                0 => crate::batching::CPU_TOKEN_BUDGET,
                n => n,
            };
            let budget = Arc::new(std::sync::atomic::AtomicUsize::new((total_budget / workers.len()).max(512)));
            let reused_msg = (report.chunks_reused > 0).then(|| format!("{} chunks reused", report.chunks_reused));
            rep.phase(Phase::Embedding, reused_msg);
            rep.embed_start = Some(Instant::now());

            // One batch in flight per session. Results are written as they complete.
            let mut inflight = futures::stream::FuturesUnordered::new();
            let mut free: Vec<usize> = (0..workers.len()).collect();
            let mut i = 0;
            let embed_t0 = Instant::now();
            loop {
                while !cancelled && i < unique.len() && !free.is_empty() {
                    if cancel.load(Ordering::Relaxed) {
                        cancelled = true;
                        break;
                    }
                    let w = free.pop().unwrap();
                    let end = crate::batching::next_batch_end(&tokens, i, budget.load(Ordering::Relaxed), app.embed_batch_size);
                    let ids: Vec<usize> = unique[i..end].to_vec();
                    let tok: usize = tokens[i..end].iter().sum();
                    let texts: Vec<String> = ids.iter().map(|&k| chunks[k].embedding_input()).collect();
                    let (e, b) = (workers[w].clone(), budget.clone());
                    inflight.push(async move {
                        let r = tokio::task::spawn_blocking(move || embed_fitting(&mut e.lock().unwrap(), &texts, limit, &b)).await;
                        (w, ids, tok, r)
                    });
                    i = end;
                }
                let Some((w, ids, tok, r)) = futures::StreamExt::next(&mut inflight).await else { break };
                free.push(w);
                let out = r??;
                for (k, v) in ids.iter().zip(out) {
                    for &d in &dups[hashes[*k].as_str()] {
                        pending.push(&chunks[d], &hashes[d], v.clone());
                    }
                }
                rep.p.chunks_embedded += ids.len();
                rep.tokens_done += tok;
                report.chunks_embedded += ids.len();
                rep.emit(false);
                if pending.len() >= FLUSH_ROWS {
                    tx.send(std::mem::take(&mut pending)).await.map_err(|_| anyhow!("writer stopped"))?;
                }
            }
            report.timings.embed = embed_t0.elapsed().as_secs_f64();
        }
        if !pending.is_empty() {
            tx.send(pending).await.map_err(|_| anyhow!("writer stopped"))?;
        }
        Ok(cancelled)
    }
    .await;
    drop(tx);
    let (manifest, write_secs) = writer.await??;
    report.timings.write = write_secs;
    if embedded? {
        // Keep what was written; complete files are in the manifest and the
        // rest will be redone on the next sync.
        bail!(Cancelled);
    }

    // Chunk texts and hashes are no longer needed; free them before the
    // (potentially long) index phase.
    let rows_changed = chunks.len() + to_delete.len();
    drop(dups);
    drop((chunks, hashes, unique, vecs));
    rep.phase(Phase::BuildingIndex, "updating indexes".to_string());
    let t_index = Instant::now();
    report.timings.index_steps = store
        .update_indices(rows_changed, &mut |step, steps, label| {
            rep.p.index_step = step;
            rep.p.index_steps = steps;
            rep.phase(Phase::BuildingIndex, label.to_string());
        })
        .await?;
    report.timings.index = t_index.elapsed().as_secs_f64();
    finish(paths, index_id, &store, manifest, report, rep).await
}

#[derive(Default)]
struct WriteBatch {
    chunks: Vec<Chunk>,
    hashes: Vec<String>,
    vecs: Vec<Vec<f32>>,
}

impl WriteBatch {
    fn push(&mut self, c: &Chunk, h: &str, v: Vec<f32>) {
        self.chunks.push(c.clone());
        self.hashes.push(h.to_string());
        self.vecs.push(v);
    }
    fn len(&self) -> usize {
        self.chunks.len()
    }
    fn is_empty(&self) -> bool {
        self.chunks.is_empty()
    }
}

/// Working memory per batch in system RAM (CPU, integrated GPU).
const SYSTEM_BATCH_BYTES: u64 = 1 << 30;

/// Embed texts in batches of at most `limit` bytes. The caller's batches rest on
/// an estimate; numbers, tables and generated code have far more tokens.
fn embed_fitting(
    e: &mut embedder::Embedder,
    texts: &[String],
    limit: u64,
    budget: &std::sync::atomic::AtomicUsize,
) -> Result<Vec<Vec<f32>>> {
    let tokens = e.count_tokens(texts)?;
    let groups = crate::batching::fit_batches(&tokens, limit, |n, len| e.batch_bytes(n, len));
    if groups.len() == 1 {
        return embed_split(e, texts, budget);
    }
    let mut out = vec![Vec::new(); texts.len()];
    for g in groups {
        let part: Vec<String> = g.iter().map(|&i| texts[i].clone()).collect();
        for (i, v) in g.into_iter().zip(embed_split(e, &part, budget)?) {
            out[i] = v;
        }
    }
    Ok(out)
}

/// Embed a batch; on failure (typically GPU out-of-memory) split it in half,
/// retry, and halve the token budget for the following batches.
fn embed_split(
    e: &mut embedder::Embedder,
    texts: &[String],
    budget: &std::sync::atomic::AtomicUsize,
) -> Result<Vec<Vec<f32>>> {
    match e.embed_documents(texts, texts.len()) {
        Ok(v) => Ok(v),
        Err(err) if texts.len() > 1 => {
            let b = budget.load(Ordering::Relaxed);
            let nb = (b / 2).max(512);
            budget.store(nb, Ordering::Relaxed);
            tracing::warn!("embedding batch of {} failed ({err:#}); splitting, token budget {b} -> {nb}", texts.len());
            let mid = texts.len() / 2;
            let mut a = embed_split(e, &texts[..mid], budget)?;
            a.extend(embed_split(e, &texts[mid..], budget)?);
            Ok(a)
        }
        Err(err) => Err(err),
    }
}

async fn finish(
    paths: &Paths,
    index_id: &str,
    store: &ChunkStore,
    mut manifest: Manifest,
    mut report: SyncReport,
    rep: &mut Reporter,
) -> Result<SyncReport> {
    let total = store.count().await?;
    report.total_chunks = total;
    if manifest.building {
        manifest.building = false;
        manifest.save(paths, index_id)?;
    }
    report.duration_secs = rep.start.elapsed().as_secs_f64();
    let id = index_id.to_string();
    AppConfig::update(paths, move |c| {
        if let Some(ix) = c.index_mut(&id) {
            ix.last_indexed_at = Some(Utc::now());
            ix.chunk_count = total as u64;
        }
        Ok(())
    })
    .context("updating config after sync")?;
    Ok(report)
}
