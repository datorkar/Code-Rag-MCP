//! Incremental index synchronisation: walk -> hash -> diff -> delete stale ->
//! chunk -> length-sorted batched embedding -> upsert -> rebuild FTS.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::Serialize;

use crate::batching::Vram;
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
/// Stands in for a GPU in tests.
pub type SimulatedGpu = Arc<dyn Fn() -> crate::vram::Reading + Send + Sync>;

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
    /// Size batches as if this GPU did the work.
    #[doc(hidden)]
    pub simulated_gpu: Option<SimulatedGpu>,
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
    /// Tokens per batch at the end, all copies together.
    pub token_budget: usize,
    /// How often the model was reloaded to free video memory.
    pub reloads: usize,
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

/// Where the use of the GPU is read, and what to assume without that.
#[derive(Clone)]
struct GpuWatch {
    source: Arc<Mutex<GpuSource>>,
    /// Video memory from the hardware detection.
    total: u64,
}

enum GpuSource {
    Unopened,
    Real(Option<crate::vram::GpuMemory>),
    Simulated(SimulatedGpu),
}

impl GpuWatch {
    fn new(total: u64, simulated: Option<SimulatedGpu>) -> Self {
        let source = simulated.map_or(GpuSource::Unopened, GpuSource::Simulated);
        Self { source: Arc::new(Mutex::new(source)), total }
    }

    /// Now, with a model of `weights` bytes loaded. Also what this process
    /// holds, if that can be measured.
    fn read(&self, weights: u64) -> (Vram, Option<u64>) {
        let mut source = self.source.lock().unwrap_or_else(|e| e.into_inner());
        if let GpuSource::Unopened = *source {
            *source = GpuSource::Real(crate::vram::GpuMemory::open());
        }
        let reading = match &mut *source {
            GpuSource::Simulated(f) => Some(f()),
            GpuSource::Real(m) => m.as_mut().and_then(|m| m.read()),
            GpuSource::Unopened => None,
        };
        match reading {
            // Without the model in it, it is the wrong GPU or a wrong reading.
            Some(r) if r.own >= weights / 2 => (Vram { total: r.total, others: Some(r.others) }, Some(r.own)),
            _ => (Vram { total: self.total, others: None }, None),
        }
    }

    /// Only what this process holds; quick.
    fn own(&self) -> u64 {
        match &*self.source.lock().unwrap_or_else(|e| e.into_inner()) {
            GpuSource::Simulated(f) => f().own,
            GpuSource::Real(Some(m)) => m.own(),
            _ => 0,
        }
    }
}

/// How many copies of the model to load.
#[derive(Clone)]
enum Sessions {
    Fixed(usize),
    /// One, and a second one behind it if the free video memory allows, which
    /// depends on the variant that could be loaded.
    Fit(GpuWatch),
}

/// The embedding model, downloaded and loaded in the background while files are
/// scanned and chunked. Dropping it stops the work at the next step.
struct ModelLoad {
    task: tokio::task::JoinHandle<Result<Loaded>>,
    stage: tokio::sync::watch::Receiver<LoadStage>,
}

struct Loaded {
    workers: Vec<embedder::SharedEmbedder>,
    second: Option<SecondCopy>,
}

type LoadCopy = Arc<dyn Fn(usize) -> Result<embedder::SharedEmbedder> + Send + Sync>;

/// A second copy of the model for the GPU. Loading takes as long as for the
/// first one, which already works in the meantime.
struct SecondCopy {
    load: LoadCopy,
    task: Option<tokio::task::JoinHandle<Result<embedder::SharedEmbedder>>>,
}

impl SecondCopy {
    /// Does nothing if it is loading already.
    fn start(&mut self) {
        if self.task.is_none() {
            let load = self.load.clone();
            self.task = Some(tokio::task::spawn_blocking(move || load(1)));
        }
    }

    async fn loaded(&mut self) -> Result<embedder::SharedEmbedder> {
        let r = match &mut self.task {
            Some(t) => t.await,
            None => std::future::pending().await,
        };
        self.task = None;
        r?
    }
}

impl Drop for SecondCopy {
    /// Not needed any more: a load can't be stopped, so unload what comes out.
    fn drop(&mut self) {
        if let (Some(t), Ok(rt)) = (self.task.take(), tokio::runtime::Handle::try_current()) {
            rt.spawn(async move {
                if let Ok(Ok(e)) = t.await {
                    embedder::unload(vec![e]);
                }
            });
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum LoadStage {
    Downloading(u64, u64),
    Loading,
}

impl ModelLoad {
    /// `large`: load a second copy right away, before the amount of work is known.
    fn start(
        paths: &Paths,
        cfg: &IndexConfig,
        app: &AppConfig,
        max_len: usize,
        want: Sessions,
        large: bool,
        cancel: Arc<AtomicBool>,
    ) -> Self {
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
            let load: LoadCopy =
                Arc::new(move |w| embedder::cached_worker(&model, ep, &dir, max_len, variant, threads, w));
            let count = if let Sessions::Fixed(n) = want { n.max(1) } else { 1 };
            let mut workers = Vec::new();
            for w in 0..count {
                check(&cancel)?;
                let load = load.clone();
                workers.push(tokio::task::spawn_blocking(move || load(w)).await??);
            }
            let mut second = None;
            if let Sessions::Fit(gpu) = want {
                // Not held for long: only a search could be using it.
                let weights = workers[0].lock().unwrap_or_else(|e| e.into_inner()).weight_bytes();
                if tokio::task::spawn_blocking(move || gpu.read(weights).0.sessions(weights)).await? > 1 {
                    let mut copy = SecondCopy { load, task: None };
                    if large {
                        copy.start();
                    }
                    second = Some(copy);
                }
            }
            tracing::info!("model ready in {:.1}s ({} session(s))", t.elapsed().as_secs_f64(), workers.len());
            Ok(Loaded { workers, second })
        });
        Self { task, stage }
    }

    /// Wait for the sessions, reporting what is still being done. Also returns
    /// the seconds spent waiting for the load (not the download).
    async fn wait(mut self, rep: &mut Reporter, name: &str) -> Result<(Loaded, f64)> {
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
        let loaded = (&mut self.task).await??;
        Ok((loaded, loading.map_or(0.0, |t| t.elapsed().as_secs_f64())))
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
    let gpu = opts.simulated_gpu.is_some()
        || !matches!(app.execution_provider, crate::ExecutionProvider::Cpu) && crate::runtime::gpu_available();
    let low = app.low_impact();
    // Batches are sized to this; `None` = the CPU or an integrated GPU does the work.
    let watch = (gpu && !crate::runtime::integrated_gpu_only()).then(|| {
        let total = crate::hardware::discrete_vram().unwrap_or(crate::batching::UNKNOWN_VRAM);
        GpuWatch::new(total, opts.simulated_gpu.clone())
    });
    let sessions = match (app.embed_workers, &watch) {
        (0, Some(w)) if !low => Sessions::Fit(w.clone()),
        (0, _) => Sessions::Fixed(1),
        (n, _) => Sessions::Fixed(n.min(8)),
    };
    let load_model = || ModelLoad::start(paths, &cfg, &app, max_len, sessions.clone(), full, cancel.clone());
    // A full build needs the model for sure (if the folder is there);
    // otherwise only once changed files are found.
    let mut model = (full && std::path::Path::new(&cfg.root_path).is_dir()).then(load_model);

    // --- walk + hash -------------------------------------------------------
    let mut timings = PhaseTimings::default();
    let t_scan = Instant::now();
    rep.phase(Phase::Scanning, format!("scanning {}", cfg.root_path));
    let (files, mut hashed) = {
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
            if full {
                // Everything is read below anyway: hashed there, in one go.
                let entry = |f: &walker::WalkedFile| manifest::FileEntry { hash: String::new(), size: f.size, mtime_ns: f.mtime_ns };
                let all = files.iter().map(|f| (f.rel_path.clone(), entry(f))).collect();
                return Ok((files, Ok(all), prev));
            }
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
                let sample = crate::boilerplate::sample(list.iter().map(|(r, p)| (r.as_str(), p.as_path())));
                crate::boilerplate::detect(sample.into_par_iter())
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
    let mut jobs: Vec<(String, std::path::PathBuf)> = changed
        .iter()
        .filter_map(|p| abs.get(p.as_str()).map(|a| (p.clone(), a.to_path_buf())))
        .collect();
    // Large files first, or the last one keeps a single core busy at the end.
    jobs.sort_by_cached_key(|(rel, _)| hashed.get(rel).map_or(0, |e| e.size) < LARGE_FILE);
    let overlap = if cfg.chunk_overlap >= chunk_size { chunk_size / 10 } else { cfg.chunk_overlap };
    let boilerplate: std::collections::HashSet<String> = manifest.boilerplate.iter().cloned().collect();
    let out = {
        let (cfg, cancel) = (cfg.clone(), cancel.clone());
        let threads = app.intra_threads();
        let readers = if low { READERS_LOW } else { READERS };
        let (cb, base) = (rep.cb.clone(), rep.p.clone());
        tokio::task::spawn_blocking(move || {
            let last = Mutex::new(Instant::now());
            let total = jobs.len();
            let report = |n: usize| {
                if let Some(cb) = &cb {
                    let mut last = last.lock().unwrap();
                    if last.elapsed() >= Duration::from_millis(100) || n == total {
                        *last = Instant::now();
                        cb(&Progress { phase: Phase::Chunking, files_chunked: n, files_to_chunk: total, ..base.clone() });
                    }
                }
            };
            let chunk = |rel: &str, text: &str| chunk_file(rel, text, cfg.format(rel), chunk_size, overlap, &boilerplate);
            chunk_files(&jobs, &cpu_pool(threads)?, readers, |rel| cfg.format(rel), chunk, full, &cancel, report)
        })
        .await??
    };
    let Chunked { chunks, hashes, unreadable, no_text, partial, file_hashes } = out;
    for (rel, hash) in file_hashes {
        if let Some(e) = hashed.get_mut(&rel) {
            e.hash = hash;
        }
    }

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
    report.files_no_text = no_text;
    report.files_partial = partial;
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
        let tokens_est: Vec<usize> =
            unique.iter().map(|&i| crate::batching::est_tokens(chunks[i].text.len(), max_len)).collect();
        rep.p.chunks_total = unique.len();
        rep.tokens_total = tokens_est.iter().sum();

        let mut cancelled = false;
        if !unique.is_empty() {
            let load = model.take().unwrap_or_else(load_model);
            let (Loaded { mut workers, mut second }, waited) = load.wait(rep, &spec.id).await?;
            match &mut second {
                Some(s) if unique.len() >= SECOND_COPY_CHUNKS => s.start(),
                // One copy is done before another would be loaded.
                _ => second = None,
            }
            // Limits count the second copy from the start.
            let copies = workers.len() + second.is_some() as usize;
            report.timings.load_model = waited;

            let variant = cfg.model_variant(&app);
            let (weights, running, cost, count) = {
                let e = workers[0].lock().unwrap();
                let running = embedder::RunningModel::new(&e, variant, app.execution_provider, workers.len());
                (e.weight_bytes(), running, e.batch_cost(), Arc::new(e.token_counter()))
            };
            rep.p.model = Some(running);
            // What a batch may use: video memory is the limit that matters, the
            // token budget only keeps batches at a sensible size.
            let mut sizer = watch.as_ref().map(|w| {
                let (vram, own) = w.read(weights);
                let s = crate::batching::BatchSizer::new(weights, copies, own.filter(|_| second.is_none()));
                tracing::info!(
                    "[{index_id}] {copies} session(s), {vram:?}, up to {} MB per batch",
                    s.limit(vram) >> 20
                );
                s
            });
            // The budget is the total across workers: each in-flight batch gets its share.
            let total_budget = match app.embed_token_budget {
                0 if gpu && !low => crate::batching::GPU_TOKEN_BUDGET,
                0 => crate::batching::CPU_TOKEN_BUDGET,
                n => n,
            };
            let budget = Arc::new(std::sync::atomic::AtomicUsize::new((total_budget / copies).max(512)));
            let reused_msg = (report.chunks_reused > 0).then(|| format!("{} chunks reused", report.chunks_reused));
            rep.phase(Phase::Embedding, reused_msg);
            rep.embed_start = Some(Instant::now());

            // Only worth it where batches are not limited by hand.
            let mut tuner = (watch.is_some() && !low && app.embed_token_budget == 0 && app.embed_batch_size == 0)
                .then(|| crate::batching::BudgetTuner::new(budget.load(Ordering::Relaxed)));

            // Texts are read into `ready` ahead of the GPU, with their real token
            // counts: the estimate is far off for tables and generated code.
            // Longest first, as in `unique`.
            let mut ready: Vec<Ready> = Vec::new();
            let mut reading: Option<tokio::task::JoinHandle<Result<Vec<usize>>>> = None;
            let mut next_read = 0;

            // One batch in flight per session. Results are written as they complete.
            let mut inflight = futures::stream::FuturesUnordered::new();
            let mut free: Vec<usize> = (0..workers.len()).collect();
            let embed_t0 = Instant::now();
            let mut sample = tokio::time::interval(GPU_SAMPLE);
            sample.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            // Since when All-Index holds too much, and the last reload for that.
            let (mut over, mut released): (Option<Instant>, Option<Instant>) = (None, None);
            let mut release = false;
            loop {
                if release && inflight.is_empty() && !cancelled {
                    tracing::info!("[{index_id}] reloading the model to free video memory for other programs");
                    let before = workers.len();
                    embedder::unload(std::mem::take(&mut workers));
                    let load = load_model();
                    let loaded = load.wait(rep, &spec.id).await?.0;
                    (workers, second) = (loaded.workers, loaded.second);
                    if let Some(s) = &mut second {
                        s.start();
                    }
                    free = (0..workers.len()).collect();
                    let copies = workers.len() + second.is_some() as usize;
                    // The same tokens in total, from however many copies fit now.
                    budget.store(budget.load(Ordering::Relaxed) * before / copies, Ordering::Relaxed);
                    if let (Some(w), Some(s)) = (&watch, &mut sizer) {
                        *s = s.reloaded(weights, copies, w.read(weights).1.filter(|_| second.is_none()));
                    }
                    if let Some(m) = &mut rep.p.model {
                        m.sessions = workers.len();
                    }
                    report.reloads += 1;
                    tuner = None; // its measurements no longer apply
                    (release, over, released) = (false, None, Some(Instant::now()));
                    rep.phase(Phase::Embedding, "Gave GPU memory back to other programs".to_string());
                }
                if !cancelled && reading.is_none() && next_read < unique.len() && ready.len() < READY_CHUNKS {
                    // A small first share, so the GPU starts right away.
                    let n = if next_read == 0 { 256 } else { READY_CHUNKS };
                    let ids = &unique[next_read..(next_read + n).min(unique.len())];
                    let texts: Vec<String> = ids.iter().map(|&k| chunks[k].embedding_input()).collect();
                    let count = count.clone();
                    reading = Some(tokio::task::spawn_blocking(move || count(&texts)));
                }
                while !cancelled && !release && !free.is_empty() && !ready.is_empty() {
                    if cancel.load(Ordering::Relaxed) {
                        cancelled = true;
                        break;
                    }
                    // Other programs come and go: look before every batch.
                    let mut limit = SYSTEM_BATCH_BYTES;
                    if let (Some(gpu), Some(s)) = (&watch, &mut sizer) {
                        let (vram, own) = gpu.read(weights);
                        limit = s.limit(vram);
                        if let Some(own) = own {
                            s.sample(own);
                            over = s.should_release(vram, own).then(|| over.unwrap_or_else(Instant::now));
                            release = second.is_none()
                                && over.is_some_and(|t| t.elapsed() >= RELEASE_AFTER)
                                && released.is_none_or(|t| t.elapsed() >= RELEASE_PAUSE);
                        }
                        if let Some(m) = &mut rep.p.model {
                            m.gpu_memory = own.map(|used| embedder::GpuUse {
                                used,
                                limit: s.allowance(vram),
                                others: vram.others.unwrap_or(0),
                            });
                        }
                        if release {
                            break;
                        }
                    }
                    let real: Vec<usize> = ready.iter().map(|r| r.tokens).collect();
                    let n = crate::batching::take_batch(&real, budget.load(Ordering::Relaxed), app.embed_batch_size, limit, cost);
                    if n == ready.len() && reading.is_some() {
                        break; // more may fit
                    }
                    let w = free.pop().unwrap();
                    let bytes = cost(n, real[0]);
                    let batch: Vec<Ready> = ready.drain(..n).collect();
                    let ids: Vec<usize> = batch.iter().map(|r| r.id).collect();
                    let tok = Tokens { estimated: batch.iter().map(|r| r.estimated).sum(), real: real[..n].iter().sum() };
                    let texts: Vec<String> = ids.iter().map(|&k| chunks[k].embedding_input()).collect();
                    let (e, b) = (workers[w].clone(), budget.clone());
                    inflight.push(async move {
                        let r = tokio::task::spawn_blocking(move || {
                            let t = Instant::now();
                            embed_split(&mut e.lock().unwrap(), &texts, &b).map(|v| (v, t.elapsed().as_secs_f64()))
                        })
                        .await;
                        (w, ids, tok, bytes, r)
                    });
                }
                if cancelled && inflight.is_empty() || ready.is_empty() && inflight.is_empty() && reading.is_none() {
                    break;
                }
                if release && inflight.is_empty() {
                    continue;
                }
                let done = loop {
                    tokio::select! {
                        biased;
                        counted = async { reading.as_mut().unwrap().await }, if reading.is_some() => {
                            reading = None;
                            let counts = counted??;
                            for tokens in counts {
                                let (id, estimated) = (unique[next_read], tokens_est[next_read]);
                                ready.push(Ready { id, tokens, estimated });
                                next_read += 1;
                            }
                            ready.sort_by_key(|r| std::cmp::Reverse(r.tokens));
                            break None;
                        }
                        copy = async { second.as_mut().unwrap().loaded().await }, if second.is_some() && !cancelled => {
                            second = None;
                            match copy {
                                Ok(e) => {
                                    free.push(workers.len());
                                    workers.push(e);
                                    // Measured anew: loading takes extra memory for a moment.
                                    if let Some(s) = &mut sizer {
                                        *s = s.reloaded(weights, workers.len(), None);
                                    }
                                }
                                Err(e) => {
                                    // The first copy gets everything.
                                    tracing::warn!("[{index_id}] second copy of the model: {e:#}");
                                    budget.store(budget.load(Ordering::Relaxed) * 2, Ordering::Relaxed);
                                    if let Some(s) = &mut sizer {
                                        *s = s.reloaded(weights, workers.len(), None);
                                    }
                                }
                            }
                            if let Some(m) = &mut rep.p.model {
                                m.sessions = workers.len();
                            }
                            break None;
                        }
                        Some(done) = futures::StreamExt::next(&mut inflight), if !inflight.is_empty() => break Some(done),
                        _ = sample.tick(), if sizer.is_some() && !inflight.is_empty() => {
                            if let (Some(gpu), Some(s)) = (&watch, &mut sizer) {
                                s.sample(gpu.own());
                            }
                        }
                    }
                };
                let Some((w, ids, tok, bytes, r)) = done else { continue };
                free.push(w);
                let (out, secs) = r??;
                if let Some(s) = &mut sizer {
                    s.finished(w, bytes);
                    if let Some(t) = tuner.as_mut().filter(|_| s.settled()) {
                        if let Some(b) = t.finished(embed_t0.elapsed(), tok.real, secs, workers.len(), budget.load(Ordering::Relaxed)) {
                            budget.store(b, Ordering::Relaxed);
                        }
                    }
                }
                for (k, v) in ids.iter().zip(out) {
                    for &d in &dups[hashes[*k].as_str()] {
                        pending.push(&chunks[d], &hashes[d], v.clone());
                    }
                }
                rep.p.chunks_embedded += ids.len();
                rep.tokens_done += tok.estimated;
                report.chunks_embedded += ids.len();
                rep.emit(false);
                if pending.len() >= FLUSH_ROWS {
                    tx.send(std::mem::take(&mut pending)).await.map_err(|_| anyhow!("writer stopped"))?;
                }
            }
            report.timings.embed = embed_t0.elapsed().as_secs_f64();
            report.model = rep.p.model.clone();
            report.token_budget = budget.load(Ordering::Relaxed) * workers.len();
            if let Some(s) = &sizer {
                tracing::info!("[{index_id}] batches took up to {:.1}x their estimate, reserve included", s.factor());
            }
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

/// Files read at the same time while chunking. Reading waits for the drive (and
/// a virus scanner), not the CPU, so this does not depend on the cores.
const READERS: usize = 32;
/// The same in low-impact mode.
const READERS_LOW: usize = 8;
/// Read, but not chunked yet. Bounds the memory for file contents.
const READ_AHEAD: usize = 64;
const LARGE_FILE: u64 = 256 << 10;

#[derive(Default)]
struct Chunked {
    chunks: Vec<Chunk>,
    /// Of what is embedded, for each chunk.
    hashes: Vec<String>,
    unreadable: Vec<String>,
    no_text: usize,
    partial: usize,
    /// Path and content hash, if asked for.
    file_hashes: Vec<(String, String)>,
}

#[derive(Default)]
struct ChunkedFile {
    chunks: Vec<(Chunk, String)>,
    hash: Option<String>,
    unreadable: bool,
    no_text: bool,
    partial: bool,
}

/// Read and chunk files: `readers` threads read ahead, `pool` does the CPU work.
/// Each file is read once, also when its hash is wanted (`hash`).
fn chunk_files(
    jobs: &[(String, std::path::PathBuf)],
    pool: &rayon::ThreadPool,
    readers: usize,
    format: impl Fn(&str) -> extract::Format + Sync,
    chunk: impl Fn(&str, &str) -> Vec<Chunk> + Sync,
    hash: bool,
    cancel: &AtomicBool,
    report: impl Fn(usize) + Sync,
) -> Result<Chunked> {
    use rayon::prelude::*;
    use std::sync::atomic::AtomicUsize;

    // `None`: read by the converter.
    type Content = Option<std::io::Result<Vec<u8>>>;
    let one = |(i, content): (usize, Content)| -> (usize, ChunkedFile) {
        let (rel, path) = &jobs[i];
        let mut out = ChunkedFile::default();
        let format = format(rel);
        let text = match content {
            _ if cancel.load(Ordering::Relaxed) => return (i, out),
            Some(Ok(bytes)) => {
                out.hash = hash.then(|| walker::hash_bytes(&bytes));
                extract::text_of(&bytes, format)
            }
            Some(Err(e)) => Err(ReadError::Io(e)),
            None => {
                let file_hash = if hash { walker::hash_file(path).map(Some) } else { Ok(None) };
                file_hash.map_err(ReadError::Io).and_then(|h| {
                    out.hash = h;
                    extract::read_text(path, format, Some(cancel))
                })
            }
        };
        match text {
            Ok(t) => {
                if !t.warnings.is_empty() {
                    tracing::warn!("{rel}: {}", t.warnings.join("; "));
                    out.partial = true;
                }
                let hashed = |c: Chunk| {
                    let h = walker::hash_bytes(c.embedding_input().as_bytes());
                    (c, h)
                };
                out.chunks = chunk(rel, &t.text).into_iter().map(hashed).collect();
            }
            // Not tried again until the file changes.
            Err(e @ ReadError::NoText(_)) => {
                tracing::warn!("{rel}: {e}");
                out.no_text = true;
            }
            Err(ReadError::Io(e)) => {
                tracing::warn!("cannot read {}: {e}", path.display());
                out.unreadable = true;
            }
        }
        (i, out)
    };

    let (next, done) = (AtomicUsize::new(0), AtomicUsize::new(0));
    let mut files: Vec<(usize, ChunkedFile)> = std::thread::scope(|s| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<(usize, Content)>(READ_AHEAD);
        for _ in 0..readers.min(jobs.len()) {
            let (tx, next, format) = (tx.clone(), &next, &format);
            s.spawn(move || loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some((rel, path)) = jobs.get(i).filter(|_| !cancel.load(Ordering::Relaxed)) else { break };
                let content = format(rel).in_process().then(|| std::fs::read(path));
                // Only fails if the pool below has panicked.
                if tx.send((i, content)).is_err() {
                    break;
                }
            });
        }
        drop(tx);
        pool.install(|| {
            // One file at a time, so no core sits idle while another has a queue.
            rx.into_iter()
                .par_bridge()
                .map(|c| {
                    let out = one(c);
                    report(done.fetch_add(1, Ordering::Relaxed) + 1);
                    out
                })
                .collect()
        })
    });
    check(cancel)?;

    // Same order every time, whichever file was done first.
    files.sort_unstable_by_key(|f| f.0);
    let mut all = Chunked::default();
    for (i, f) in files {
        let rel = &jobs[i].0;
        for (c, h) in f.chunks {
            all.chunks.push(c);
            all.hashes.push(h);
        }
        if f.unreadable {
            all.unreadable.push(rel.clone());
        }
        all.file_hashes.extend(f.hash.map(|h| (rel.clone(), h)));
        all.no_text += f.no_text as usize;
        all.partial += f.partial as usize;
    }
    Ok(all)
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

/// How often the use of the GPU is measured while a batch runs.
const GPU_SAMPLE: Duration = Duration::from_millis(25);
/// All-Index holds too much for this long before the model is reloaded.
const RELEASE_AFTER: Duration = Duration::from_secs(2);
/// Time between two such reloads.
const RELEASE_PAUSE: Duration = Duration::from_secs(60);

/// A second copy of the model pays off from about this many chunks.
const SECOND_COPY_CHUNKS: usize = 2000;
/// Chunks tokenized ahead of the GPU.
const READY_CHUNKS: usize = 2048;

/// A chunk that can go into the next batch.
struct Ready {
    /// Index into the chunks.
    id: usize,
    tokens: usize,
    /// Tokens the progress counts with.
    estimated: usize,
}

struct Tokens {
    estimated: usize,
    real: usize,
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
