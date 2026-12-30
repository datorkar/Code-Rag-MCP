//! Tauri v2 backend: thin command layer over `rag-core`.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use rag_core::agents::{AgentEnv, AgentInfo};
use rag_core::embedder::{self, ModelSpec};
use rag_core::{
    AppConfig, Cancelled, Engine, ExecutionProvider, IndexConfig, IndexInfo, Phase, Progress, SaveResult,
    SearchFilter, SearchOutcome, SyncOptions,
};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter, Manager, State};


struct AppState {
    engine: Engine,
    jobs: Mutex<HashMap<String, Arc<AtomicBool>>>,
    /// Result of the last `check_update`, installed by `install_update`.
    pending_update: Mutex<Option<tauri_plugin_updater::Update>>,
    /// Index builds run one at a time: two would share the GPU and memory.
    build_slot: Arc<tokio::sync::Semaphore>,
    /// Running imports, exports and deletions.
    file_ops: Arc<AtomicUsize>,
    /// An update is being downloaded or installed; nothing new may start.
    updating: Arc<AtomicBool>,
    /// The latest file count for the index dialog; a newer one cancels it.
    preview: Mutex<Arc<AtomicBool>>,
    /// The "quit while busy" question is open / was answered with yes.
    asking_quit: AtomicBool,
    quitting: AtomicBool,
}

impl AppState {
    fn new(engine: Engine) -> Self {
        Self {
            engine,
            jobs: Default::default(),
            pending_update: Default::default(),
            build_slot: Arc::new(tokio::sync::Semaphore::new(1)),
            file_ops: Default::default(),
            updating: Default::default(),
            preview: Default::default(),
            asking_quit: Default::default(),
            quitting: Default::default(),
        }
    }

    /// What would be interrupted by closing the app or installing an update.
    fn busy(&self) -> Option<&'static str> {
        if self.jobs.lock().unwrap().keys().any(|k| !is_winml_job(k)) {
            Some("An index is being built")
        } else if self.file_ops.load(Ordering::SeqCst) > 0 {
            Some("An index is being imported, exported or deleted")
        } else {
            None
        }
    }

    fn check_not_updating(&self) -> CmdResult<()> {
        if self.updating.load(Ordering::SeqCst) {
            return Err("an update is being installed; the app restarts in a moment".into());
        }
        Ok(())
    }

    fn file_op(&self) -> CmdResult<FileOp> {
        // Counted before the check, so an update that starts now sees it.
        self.file_ops.fetch_add(1, Ordering::SeqCst);
        let op = FileOp(self.file_ops.clone());
        self.check_not_updating()?;
        Ok(op)
    }
}

/// Counts a running import / export / deletion while alive.
struct FileOp(Arc<AtomicUsize>);

impl Drop for FileOp {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::SeqCst);
    }
}

type CmdResult<T> = Result<T, String>;

fn err(e: impl std::fmt::Display) -> String {
    format!("{e:#}")
}

#[derive(Serialize, Deserialize, Clone)]
struct GlobalSettings {
    active_embed_model: String,
    document_embed_model: String,
    execution_provider: ExecutionProvider,
    embed_batch_size: usize,
    #[serde(default)]
    embed_token_budget: usize,
    #[serde(default)]
    force_fp32: bool,
    #[serde(default)]
    resource_mode: rag_core::ResourceMode,
    reranker_model: Option<String>,
    rerank_candidates: usize,
    auto_sync_max_files: usize,
    snippet_max_lines: usize,
    #[serde(default)]
    data_dir: String,
    #[serde(default)]
    gpu_features: Vec<String>,
    #[serde(default = "yes")]
    check_updates: bool,
    /// Running app version (read-only).
    #[serde(default)]
    app_version: String,
    #[serde(default)]
    default_precision: rag_core::Precision,
    #[serde(default)]
    setup_completed: bool,
    /// Number of configured indexes (read-only; the setup shows on first launch only).
    #[serde(default)]
    index_count: usize,
    /// Read-only here; see `save_file_presets`.
    #[serde(default)]
    file_presets: Vec<rag_core::FilePreset>,
}

fn yes() -> bool {
    true
}

#[derive(Serialize, Clone)]
struct FinishedEvent {
    index_id: String,
    ok: bool,
    cancelled: bool,
    message: String,
    /// Shown even though the build succeeded.
    warning: Option<String>,
}

#[derive(Serialize)]
struct ConnectInfo {
    exe_path: String,
    exe_exists: bool,
    agents: Vec<AgentInfo>,
    /// `mcpServers` JSON for clients that are not listed.
    generic: String,
    /// Paragraph for AGENTS.md / CLAUDE.md covering all indexes.
    instructions: String,
}

#[tauri::command(async)]
fn list_indexes(state: State<'_, AppState>) -> CmdResult<Vec<IndexInfo>> {
    let mut v = state.engine.list().map_err(err)?;
    // A job started from this window is "indexing" even while it waits on the lock.
    let jobs = state.jobs.lock().unwrap();
    for i in &mut v {
        if jobs.contains_key(&i.config.id) {
            i.status = rag_core::IndexStatus::Indexing;
        }
    }
    Ok(v)
}

#[tauri::command]
fn list_models() -> Vec<ModelSpec> {
    embedder::supported_models()
}

/// What the model lists need to show the precision used on this PC.
#[derive(Serialize)]
struct DeviceSummary {
    gpu: bool,
    fp16_override: Option<bool>,
}

#[tauri::command]
async fn device_summary() -> DeviceSummary {
    rag_core::runtime::ready().await;
    DeviceSummary { gpu: rag_core::runtime::gpu_available(), fp16_override: rag_core::config::fp16_override() }
}

#[tauri::command]
fn list_rerankers() -> Vec<String> {
    embedder::supported_rerankers()
}

#[tauri::command(async)]
fn get_settings(state: State<'_, AppState>) -> CmdResult<GlobalSettings> {
    let c = state.engine.config().map_err(err)?;
    Ok(settings_of(&c, &state.engine))
}

fn settings_of(c: &AppConfig, engine: &Engine) -> GlobalSettings {
    let gpu: Vec<String> = if cfg!(windows) {
        vec!["winml".into(), "directml".into()]
    } else {
        vec!["cuda".into()]
    };
    GlobalSettings {
        active_embed_model: c.active_embed_model.clone(),
        document_embed_model: c.document_embed_model.clone(),
        execution_provider: c.execution_provider,
        embed_batch_size: c.embed_batch_size,
        embed_token_budget: c.embed_token_budget,
        force_fp32: c.force_fp32,
        resource_mode: c.resource_mode,
        reranker_model: c.reranker_model.clone(),
        rerank_candidates: c.rerank_candidates,
        auto_sync_max_files: c.auto_sync_max_files,
        snippet_max_lines: c.snippet_max_lines,
        data_dir: engine.paths.root().display().to_string(),
        gpu_features: gpu,
        check_updates: c.check_updates,
        app_version: env!("CARGO_PKG_VERSION").to_string(),
        default_precision: c.default_precision,
        setup_completed: c.setup_completed,
        index_count: c.indexes.len(),
        file_presets: c.file_presets.clone(),
    }
}

#[tauri::command(async)]
fn save_settings(state: State<'_, AppState>, settings: GlobalSettings) -> CmdResult<GlobalSettings> {
    embedder::resolve_model(&settings.active_embed_model).map_err(err)?;
    embedder::resolve_model(&settings.document_embed_model).map_err(err)?;
    let reranker = settings.reranker_model.clone().filter(|m| !m.trim().is_empty());
    if let Some(r) = &reranker {
        embedder::resolve_reranker(r).map_err(err)?;
    }
    let c = state
        .engine
        .update_settings(|c| {
            c.active_embed_model = settings.active_embed_model.clone();
            c.document_embed_model = settings.document_embed_model.clone();
            c.execution_provider = settings.execution_provider;
            c.embed_batch_size = settings.embed_batch_size.min(512);
            c.embed_token_budget = settings.embed_token_budget;
            c.force_fp32 = settings.force_fp32;
            c.resource_mode = settings.resource_mode;
            c.reranker_model = reranker.clone();
            c.rerank_candidates = settings.rerank_candidates.clamp(5, 200);
            c.auto_sync_max_files = settings.auto_sync_max_files;
            c.snippet_max_lines = settings.snippet_max_lines;
            c.check_updates = settings.check_updates;
            c.default_precision = settings.default_precision;
            c.setup_completed = settings.setup_completed;
        })
        .map_err(err)?;
    Ok(settings_of(&c, &state.engine))
}

#[tauri::command(async)]
fn save_file_presets(state: State<'_, AppState>, presets: Vec<rag_core::FilePreset>) -> CmdResult<GlobalSettings> {
    let c = state.engine.update_settings(|c| c.file_presets = presets).map_err(err)?;
    Ok(settings_of(&c, &state.engine))
}

#[tauri::command(async)]
fn save_index(
    state: State<'_, AppState>,
    index: IndexConfig,
    original_id: Option<String>,
) -> CmdResult<SaveResult> {
    state.engine.save_index(index, original_id.as_deref()).map_err(err)
}

#[tauri::command]
async fn delete_index(state: State<'_, AppState>, index_id: String) -> CmdResult<()> {
    let _op = state.file_op()?;
    if let Some(c) = state.jobs.lock().unwrap().get(&index_id) {
        c.store(true, Ordering::Relaxed);
    }
    state.engine.delete_index(&index_id).await.map_err(err)
}

#[tauri::command]
fn start_index(
    app: AppHandle,
    state: State<'_, AppState>,
    index_id: String,
    force_full: bool,
) -> CmdResult<()> {
    let cancel = Arc::new(AtomicBool::new(false));
    {
        let mut jobs = state.jobs.lock().unwrap();
        if jobs.contains_key(&index_id) {
            return Err(format!("index '{index_id}' is already being indexed"));
        }
        jobs.insert(index_id.clone(), cancel.clone());
        // After the insert, so an update that starts now sees the job.
        if let Err(e) = state.check_not_updating() {
            jobs.remove(&index_id);
            return Err(e);
        }
    }
    let engine = state.engine.clone();
    let slot = state.build_slot.clone();
    let emitter = app.clone();
    let progress: rag_core::ProgressFn = Arc::new(move |p: &Progress| {
        let _ = emitter.emit("index-progress", p);
    });
    tauri::async_runtime::spawn(async move {
        let res = async {
            let _turn = wait_turn(&slot, &index_id, &cancel, &progress).await?;
            let _awake = rag_core::runtime::KeepAwake::enter();
            let opts = SyncOptions {
                force_full,
                cancel: cancel.clone(),
                progress: Some(progress.clone()),
                ..Default::default()
            };
            let report = engine.sync(&index_id, opts).await?;
            fetch_reranker(&engine, &index_id, &cancel, &progress).await;
            anyhow::Ok(report)
        }
        .await;
        let ev = match res {
            Ok(r) => FinishedEvent {
                warning: r.model.as_ref().and_then(|m| m.warning.clone()),
                index_id: index_id.clone(),
                ok: true,
                cancelled: false,
                message: format!(
                    "+{} ~{} -{} files{}{}{} · {} chunks embedded, {} reused · {} total · {:.1}s ({}){}",
                    r.files_added, r.files_modified, r.files_removed,
                    if r.files_unreadable > 0 {
                        format!(" · {} could not be read (in use?), retried next time", r.files_unreadable)
                    } else {
                        String::new()
                    },
                    if r.files_no_text > 0 {
                        format!(" · {} without usable text (scanned, password protected or binary)", r.files_no_text)
                    } else {
                        String::new()
                    },
                    if r.files_partial > 0 {
                        format!(" · {} only partly readable (damaged or very long)", r.files_partial)
                    } else {
                        String::new()
                    },
                    r.chunks_embedded, r.chunks_reused, r.total_chunks, r.duration_secs, r.timings,
                    r.model.as_ref().map_or(String::new(), |m| {
                        format!(" · batches up to {} × {}k tokens", m.sessions, r.token_budget / m.sessions.max(1) / 1000)
                    })
                ),
            },
            Err(e) => FinishedEvent {
                warning: None,
                index_id: index_id.clone(),
                ok: false,
                cancelled: e.is::<Cancelled>(),
                message: format!("{e:#}"),
            },
        };
        let state = app.state::<AppState>();
        let idle = {
            let mut jobs = state.jobs.lock().unwrap();
            jobs.remove(&index_id);
            jobs.keys().all(|k| is_winml_job(k))
        };
        if idle {
            // Release model sessions (RAM/VRAM); a test search loads what it needs.
            rag_core::embedder::clear_caches();
        }
        let _ = app.emit("index-finished", ev);
    });
    Ok(())
}

/// Wait until no other index is being built.
async fn wait_turn(
    slot: &Arc<tokio::sync::Semaphore>,
    index_id: &str,
    cancel: &AtomicBool,
    progress: &rag_core::ProgressFn,
) -> anyhow::Result<tokio::sync::OwnedSemaphorePermit> {
    let mut told = false;
    loop {
        if cancel.load(Ordering::Relaxed) {
            anyhow::bail!(Cancelled);
        }
        if let Ok(p) = slot.clone().try_acquire_owned() {
            return Ok(p);
        }
        if !told {
            told = true;
            progress(&Progress {
                index_id: index_id.to_string(),
                message: Some("queued: starts when the current build is done".into()),
                ..Default::default()
            });
        }
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
}

/// Download the reranker after a build, with progress, instead of during
/// the first search. The index is fine without it, so errors only log.
async fn fetch_reranker(engine: &Engine, index_id: &str, cancel: &AtomicBool, progress: &rag_core::ProgressFn) {
    let Ok(c) = engine.config() else { return };
    let Some(model) = c.reranker_model.clone() else { return };
    let mut last = std::time::Instant::now() - Duration::from_secs(1);
    let res = embedder::ensure_reranker(&model, c.fp16_enabled(), &engine.paths.models_dir(), cancel, &mut |_, done, total| {
        if last.elapsed() < Duration::from_millis(150) {
            return;
        }
        last = std::time::Instant::now();
        progress(&Progress {
            index_id: index_id.to_string(),
            phase: Phase::DownloadingModel,
            download_done: done,
            download_total: total,
            message: Some(format!("downloading the reranker for searches ({model})")),
            ..Default::default()
        });
    })
    .await;
    if let Err(e) = res {
        tracing::warn!("reranker not downloaded: {e:#}");
    }
}

/// Load an index's model as soon as the search window shows it.
#[tauri::command]
async fn preload_index(state: State<'_, AppState>, index_id: String) -> CmdResult<()> {
    state.engine.preload(&index_id).await.map_err(err)
}

/// Test search from the app: the same results agents get.
#[tauri::command]
async fn search_index(
    state: State<'_, AppState>,
    index_id: String,
    query: String,
    limit: usize,
    path_filter: Option<String>,
    extensions: Vec<String>,
) -> CmdResult<SearchOutcome> {
    let filter = SearchFilter { path_glob: path_filter, extensions };
    state.engine.search_filtered(&index_id, &query, limit, false, &filter).await.map_err(err)
}

/// Count the files an index with these settings would contain. `None` when a
/// newer request replaced this one.
#[tauri::command]
async fn preview_index(
    state: State<'_, AppState>,
    mut index: IndexConfig,
) -> CmdResult<Option<rag_core::walker::Preview>> {
    let cancel = Arc::new(AtomicBool::new(false));
    std::mem::replace(&mut *state.preview.lock().unwrap(), cancel.clone()).store(true, Ordering::Relaxed);
    if index.id.trim().is_empty() {
        index.id = "preview".into();
    }
    index.normalize().map_err(err)?;
    let res = tauri::async_runtime::spawn_blocking(move || rag_core::walker::preview(&index, &cancel))
        .await
        .map_err(err)?;
    match res {
        Ok(p) => Ok(Some(p)),
        Err(e) if e.is::<Cancelled>() => Ok(None),
        Err(e) => Err(err(e)),
    }
}

#[tauri::command]
fn cancel_preview(state: State<'_, AppState>) {
    state.preview.lock().unwrap().store(true, Ordering::Relaxed);
}

#[derive(Serialize)]
struct HardwareSummary {
    hardware: rag_core::hardware::Hardware,
    recommendation: rag_core::hardware::Recommendation,
}

/// CPU / RAM / GPUs (with VRAM) and the matching model + settings for the first-run setup.
#[tauri::command]
async fn hardware_summary() -> CmdResult<HardwareSummary> {
    tauri::async_runtime::spawn_blocking(|| {
        let hardware = rag_core::hardware::detect();
        let recommendation = rag_core::hardware::recommend(&hardware);
        HardwareSummary { hardware, recommendation }
    })
    .await
    .map_err(err)
}

#[derive(Serialize)]
struct GpuStatus {
    runtime: Option<rag_core::runtime::RuntimeInfo>,
    runtime_error: Option<String>,
    /// Windows ML catalog (Windows builds only).
    providers: Vec<ProviderStatus>,
    providers_error: Option<String>,
    windows_ml: bool,
}

#[derive(Serialize, Clone)]
struct ProviderStatus {
    name: String,
    version: String,
    ready_state: String,
    certified: bool,
    registered: bool,
}

#[cfg(windows)]
#[derive(Serialize, Clone)]
struct WinmlProgress {
    provider: String,
    progress: f64,
    done: bool,
    ok: bool,
    message: Option<String>,
}

#[tauri::command]
async fn gpu_status() -> CmdResult<GpuStatus> {
    tauri::async_runtime::spawn_blocking(|| {
        let (runtime, runtime_error) = match rag_core::runtime::info() {
            Ok(i) => (Some(i), None),
            Err(e) => (None, Some(format!("{e:#}"))),
        };
        #[allow(unused_mut)]
        let (mut providers, mut providers_error) = (Vec::new(), None);
        #[cfg(windows)]
        match rag_core::runtime::winml_providers() {
            Ok(list) => {
                let reg = runtime.as_ref().map(|r| r.registered_providers.clone()).unwrap_or_default();
                providers = list
                    .into_iter()
                    .map(|p| ProviderStatus {
                        registered: reg.contains(&p.name),
                        ready_state: serde_json::to_value(p.ready_state)
                            .ok()
                            .and_then(|v| v.as_str().map(String::from))
                            .unwrap_or_default(),
                        name: p.name,
                        version: p.version,
                        certified: p.certified,
                    })
                    .collect();
            }
            Err(e) => providers_error = Some(format!("{e:#}")),
        }
        GpuStatus { runtime, runtime_error, providers, providers_error, windows_ml: cfg!(windows) }
    })
    .await
    .map_err(err)
}

/// Download + register Windows ML providers (`provider = None`: every certified
/// provider that is not ready yet). Progress: `winml-progress` events.
#[tauri::command]
fn winml_install(app: AppHandle, state: State<'_, AppState>, provider: Option<String>) -> CmdResult<()> {
    #[cfg(not(windows))]
    {
        let _ = (app, state, provider);
        Err("Windows ML is only available on Windows".into())
    }
    #[cfg(windows)]
    {
        let cancel = Arc::new(AtomicBool::new(false));
        {
            let mut jobs = state.jobs.lock().unwrap();
            if jobs.contains_key(WINML_JOB) {
                return Err("a Windows ML install is already running".into());
            }
            jobs.insert(WINML_JOB.into(), cancel.clone());
        }
        tauri::async_runtime::spawn_blocking(move || {
            let targets: Vec<String> = match &provider {
                Some(p) => vec![p.clone()],
                None => rag_core::runtime::winml_providers()
                    .map(|l| {
                        l.into_iter()
                            .filter(|p| p.certified && p.ready_state != rag_core::winml::ReadyState::Ready)
                            .map(|p| p.name)
                            .collect()
                    })
                    .unwrap_or_default(),
            };
            for name in targets {
                let emit = |progress: f64, done: bool, ok: bool, message: Option<String>| {
                    let _ = app.emit(
                        "winml-progress",
                        WinmlProgress { provider: name.clone(), progress, done, ok, message },
                    );
                };
                emit(0.0, false, true, None);
                let res = rag_core::runtime::install_winml_provider(&name, &cancel, &|p| emit(p, false, true, None));
                match res {
                    Ok(_) => emit(100.0, true, true, None),
                    Err(e) => {
                        let cancelled = e.is::<Cancelled>();
                        emit(0.0, true, false, Some(if cancelled { "cancelled".into() } else { format!("{e:#}") }));
                        if cancelled {
                            break;
                        }
                    }
                }
            }
            app.state::<AppState>().jobs.lock().unwrap().remove(WINML_JOB);
            // Also sent when there was nothing to install (no progress events).
            let _ = app.emit("winml-install-finished", ());
        });
        Ok(())
    }
}

#[cfg(windows)]
const WINML_JOB: &str = "__winml_install__";

/// The Windows ML install shares the job map with index jobs.
fn is_winml_job(key: &str) -> bool {
    key == "__winml_install__"
}

#[tauri::command]
fn winml_cancel(state: State<'_, AppState>) -> bool {
    #[cfg(windows)]
    if let Some(c) = state.jobs.lock().unwrap().get(WINML_JOB) {
        c.store(true, Ordering::Relaxed);
        return true;
    }
    let _ = state;
    false
}

#[tauri::command]
fn cancel_index(state: State<'_, AppState>, index_id: String) -> bool {
    match state.jobs.lock().unwrap().get(&index_id) {
        Some(c) => {
            c.store(true, Ordering::Relaxed);
            true
        }
        None => false,
    }
}

fn mcp_exe_path() -> PathBuf {
    let name = if cfg!(windows) { "allindexmcp.exe" } else { "allindexmcp" };
    let dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.to_path_buf()))
        .unwrap_or_default();
    dir.join(name)
}

fn agent_instructions(indexes: &[IndexConfig]) -> String {
    let mut s = String::from(
        "## Local search (MCP: all-index)\n\n\
         Use the `all-index` MCP tools to find code and documents before grepping large folders:\n\
         - `list_indexes` – show available indexes\n\
         - `search_index(index_id, query, limit?, path_filter?, extensions?)` – hybrid semantic + keyword search, \
         returns excerpts with their lines, page, slide or section; `path_filter` is a folder or glob, `extensions` e.g. [\".h\"]\n\
         - `reindex_path(index_id)` – re-sync an index after large changes\n\n\
         Available indexes:\n",
    );
    for i in indexes {
        s.push_str(&format!("- `{}` – {} (`{}`)\n", i.id, i.name, i.root_path));
    }
    s.push_str(
        "\nPrefer `search_index` with concrete identifiers (e.g. `UCharacterMovementComponent PhysWalking`) \
         or a short description of what you are looking for; open the returned code files for full context.\n",
    );
    s
}

/// Supported coding agents and whether they are connected.
#[tauri::command(async)]
fn connect_info(state: State<'_, AppState>) -> CmdResult<ConnectInfo> {
    let exe = mcp_exe_path();
    let cfg = state.engine.config().map_err(err)?;
    Ok(ConnectInfo {
        agents: AgentEnv::current().map_err(err)?.list(&exe),
        generic: rag_core::agents::generic_config(&exe),
        instructions: agent_instructions(&cfg.indexes),
        exe_exists: exe.exists(),
        exe_path: exe.display().to_string(),
    })
}

/// Register the MCP server with an agent, for all its projects.
#[tauri::command(async)]
fn connect_agent(id: String) -> CmdResult<String> {
    AgentEnv::current().and_then(|e| e.connect(&id, &mcp_exe_path())).map_err(|e| format!("{e:#}"))
}

#[tauri::command(async)]
fn disconnect_agent(id: String) -> CmdResult<String> {
    AgentEnv::current().and_then(|e| e.disconnect(&id)).map_err(|e| format!("{e:#}"))
}

/// Paste-ready AGENTS.md / CLAUDE.md paragraph for one index.
#[tauri::command(async)]
fn agents_snippet(state: State<'_, AppState>, index_id: String) -> CmdResult<String> {
    let cfg = state.engine.config().map_err(err)?;
    let ix = cfg.index(&index_id).ok_or_else(|| format!("unknown index '{index_id}'"))?;
    Ok(rag_core::agents_md::agents_md_snippet(ix, &cfg.indexes))
}

#[tauri::command]
async fn export_index(
    state: State<'_, AppState>,
    index_id: String,
    path: String,
    label: Option<String>,
) -> CmdResult<rag_core::share::ExportReport> {
    let _op = state.file_op()?;
    rag_core::share::export_index(&state.engine.paths, &index_id, std::path::Path::new(&path), label)
        .await
        .map_err(err)
}

#[tauri::command]
async fn inspect_export(path: String) -> CmdResult<rag_core::share::ExportMeta> {
    tauri::async_runtime::spawn_blocking(move || rag_core::share::inspect(std::path::Path::new(&path)))
        .await
        .map_err(err)?
        .map_err(err)
}

#[tauri::command]
async fn import_index(
    state: State<'_, AppState>,
    path: String,
    root_path: String,
    index_id: String,
    name: Option<String>,
) -> CmdResult<rag_core::share::ImportReport> {
    let _op = state.file_op()?;
    rag_core::share::import_index(&state.engine.paths, std::path::Path::new(&path), &root_path, &index_id, name)
        .await
        .map_err(err)
}

/// GitHub `owner/repo` that publishes releases (release pages only).
const REPO: &str = "datorkar/Code-Rag-MCP";

#[derive(Serialize, Clone)]
struct UpdateInfo {
    current: String,
    latest: String,
    available: bool,
    notes: String,
    published_at: Option<String>,
    /// Release page ("What's new").
    url: String,
}

#[derive(Serialize, Clone)]
struct UpdateProgress {
    downloaded: u64,
    total: Option<u64>,
    done: bool,
}

/// Release builds get the updater's public key from CI; local/dev builds
/// have none, and updates are disabled there.
fn updater_configured(app: &AppHandle) -> bool {
    app.config()
        .plugins
        .0
        .get("updater")
        .and_then(|u| u.get("pubkey"))
        .and_then(|k| k.as_str())
        .is_some_and(|k| !k.trim().is_empty())
}

/// Look for a newer signed release (GitHub `all-index.json`). `manual = false`
/// (startup) respects the "check for updates" setting and runs at most daily.
#[tauri::command]
async fn check_update(
    app: AppHandle,
    state: State<'_, AppState>,
    manual: bool,
) -> CmdResult<Option<UpdateInfo>> {
    use tauri_plugin_updater::UpdaterExt;
    if !updater_configured(&app) {
        return if manual { Err("updates are only available in release builds".into()) } else { Ok(None) };
    }
    if !manual {
        let c = state.engine.config().map_err(err)?;
        let recent = c
            .last_update_check
            .is_some_and(|t| chrono::Utc::now() - t < chrono::Duration::hours(24));
        if !c.check_updates || recent {
            return Ok(None);
        }
        // Record the attempt even if offline, so startup doesn't retry all day.
        let _ = state.engine.update_settings(|c| c.last_update_check = Some(chrono::Utc::now()));
    }
    let current = app.package_info().version.to_string();
    let found = app
        .updater_builder()
        .on_before_exit(move_locked_files_aside)
        .build()
        .map_err(err)?
        .check()
        .await
        .map_err(err)?;
    let info = match &found {
        Some(u) => UpdateInfo {
            current: current.clone(),
            latest: u.version.clone(),
            available: true,
            notes: u.body.clone().unwrap_or_default(),
            published_at: u.date.map(|d| d.to_string()),
            url: format!("https://github.com/{REPO}/releases/tag/v{}", u.version),
        },
        None => UpdateInfo {
            latest: current.clone(),
            url: format!("https://github.com/{REPO}/releases/latest"),
            current,
            available: false,
            notes: String::new(),
            published_at: None,
        },
    };
    *state.pending_update.lock().unwrap() = found;
    Ok(Some(info))
}

/// Download the update found by `check_update`, verify its signature,
/// run the installer (passive) and restart into the new version.
#[tauri::command]
async fn install_update(app: AppHandle, state: State<'_, AppState>) -> CmdResult<()> {
    /// Allows new work again unless the app restarts.
    struct Updating(Arc<AtomicBool>);
    impl Drop for Updating {
        fn drop(&mut self) {
            self.0.store(false, Ordering::SeqCst);
        }
    }
    if state.updating.swap(true, Ordering::SeqCst) {
        return Err("the update is already being installed".into());
    }
    let _updating = Updating(state.updating.clone());
    if let Some(what) = state.busy() {
        return Err(format!("{what}; install the update when it is done"));
    }
    // Cloned, not taken: a failed download can be retried from the banner.
    let update = state
        .pending_update
        .lock()
        .unwrap()
        .clone()
        .ok_or("no update available; check for updates first")?;
    let mut downloaded = 0u64;
    let emitter = app.clone();
    update
        .download_and_install(
            move |chunk, total| {
                downloaded += chunk as u64;
                let _ = emitter.emit("update-progress", UpdateProgress { downloaded, total, done: false });
            },
            || {},
        )
        .await
        .map_err(err)?;
    let _ = app.emit("update-progress", UpdateProgress { downloaded: 0, total: None, done: true });
    app.restart();
}

/// Files the installer replaces that a running `allindexmcp` (kept open by a
/// coding agent) holds locked. Windows allows renaming in-use files, so they are moved
/// aside right before the installer starts; the old process keeps running from
/// the renamed file and the next start uses the new one.
const LOCKED_FILES: &[&str] = &["allindexmcp.exe", "onnxruntime.dll", "DirectML.dll", "Microsoft.Windows.AI.MachineLearning.dll"];

fn exe_dir() -> Option<PathBuf> {
    std::env::current_exe().ok()?.parent().map(|d| d.to_path_buf())
}

fn move_locked_files_aside() {
    let Some(dir) = exe_dir() else { return };
    for name in LOCKED_FILES {
        let src = dir.join(name);
        if !src.exists() {
            continue;
        }
        // An older `.old` may still be in use by an older allindexmcp: pick a free name.
        let dst = (0..10)
            .map(|i| dir.join(if i == 0 { format!("{name}.old") } else { format!("{name}.old{i}") }))
            .find(|p| !p.exists() || std::fs::remove_file(p).is_ok());
        if let Some(dst) = dst {
            if let Err(e) = std::fs::rename(&src, &dst) {
                tracing::warn!("could not move {} aside before update: {e}", src.display());
            }
        }
    }
}

/// After an update: delete files moved aside (once no process uses them). If
/// an install failed and a file is missing, put the old one back.
fn cleanup_moved_files() {
    let Some(dir) = exe_dir() else { return };
    for name in LOCKED_FILES {
        let original = dir.join(name);
        for i in 0..10 {
            let old = dir.join(if i == 0 { format!("{name}.old") } else { format!("{name}.old{i}") });
            if !old.exists() {
                continue;
            }
            if !original.exists() {
                let _ = std::fs::rename(&old, &original);
            } else {
                let _ = std::fs::remove_file(&old);
            }
        }
    }
}

/// Closing the window would stop a running build: ask first.
fn on_close_requested(window: &tauri::Window, api: &tauri::CloseRequestApi) {
    use tauri_plugin_dialog::{DialogExt, MessageDialogButtons, MessageDialogKind};
    let app = window.app_handle().clone();
    let state = app.state::<AppState>();
    let Some(what) = state.busy().filter(|_| !state.quitting.load(Ordering::SeqCst)) else { return };
    api.prevent_close();
    if state.asking_quit.swap(true, Ordering::SeqCst) {
        return;
    }
    let handle = app.clone();
    app.dialog()
        .message(format!("{what}. Quit anyway? A build continues where it stopped with \"Index now\"."))
        .title("All-Index")
        .kind(MessageDialogKind::Warning)
        .buttons(MessageDialogButtons::OkCancelCustom("Quit".into(), "Keep running".into()))
        .show(move |quit| {
            let state = handle.state::<AppState>();
            state.asking_quit.store(false, Ordering::SeqCst);
            if !quit {
                return;
            }
            state.quitting.store(true, Ordering::SeqCst);
            for c in state.jobs.lock().unwrap().values() {
                c.store(true, Ordering::Relaxed);
            }
            let app = handle.clone();
            tauri::async_runtime::spawn(async move {
                // Give the builds a moment to save their progress.
                for _ in 0..50 {
                    if app.state::<AppState>().busy().is_none() {
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(100)).await;
                }
                app.exit(0);
            });
        });
}

/// Open a release page of this project in the browser.
#[tauri::command]
fn open_release(url: String) -> CmdResult<()> {
    let allowed = format!("https://github.com/{REPO}/releases/");
    if !url.starts_with(&allowed) || url.chars().any(|c| c.is_whitespace() || c == '"') {
        return Err("only this project's release pages can be opened".into());
    }
    open_url(&url)
}

#[cfg(windows)]
fn open_url(url: &str) -> CmdResult<()> {
    use windows_sys::Win32::UI::Shell::ShellExecuteW;
    use windows_sys::Win32::UI::WindowsAndMessaging::SW_SHOWNORMAL;
    let wide = |s: &str| s.encode_utf16().chain(std::iter::once(0)).collect::<Vec<u16>>();
    let (verb, target) = (wide("open"), wide(url));
    // Hands the https URL to the default browser (no command shell involved).
    let r = unsafe {
        ShellExecuteW(std::ptr::null_mut(), verb.as_ptr(), target.as_ptr(), std::ptr::null(), std::ptr::null(), SW_SHOWNORMAL)
    };
    if (r as isize) <= 32 {
        return Err(format!("could not open the browser (code {})", r as isize));
    }
    Ok(())
}

#[cfg(not(windows))]
fn open_url(url: &str) -> CmdResult<()> {
    let opener = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
    std::process::Command::new(opener).arg(url).spawn().map(|_| ()).map_err(err)
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    // Before loading ONNX Runtime: a failed update may have left its DLL renamed.
    cleanup_moved_files();
    let _ = tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "info,lance=error,lancedb=warn,ort=warn".into()),
        )
        .try_init();

    // Registering GPU providers can take seconds: the window does not wait for it.
    std::thread::spawn(|| {
        if let Err(e) = rag_core::runtime::init() {
            tracing::error!("ONNX Runtime unavailable: {e:#}");
        }
    });
    // Documents are parsed in a process of their own.
    rag_core::isolate::set_helper(mcp_exe_path());
    let engine = Engine::new().expect("failed to initialise data directory");
    tauri::Builder::default()
        .plugin(tauri_plugin_dialog::init())
        .plugin(tauri_plugin_clipboard_manager::init())
        .plugin(tauri_plugin_updater::Builder::new().build())
        .manage(AppState::new(engine))
        .setup(|_| {
            // Free the models a test search loaded.
            tauri::async_runtime::spawn(async {
                loop {
                    tokio::time::sleep(Duration::from_secs(60)).await;
                    embedder::unload_if_idle(Duration::from_secs(5 * 60));
                }
            });
            Ok(())
        })
        .on_window_event(|window, event| {
            if let tauri::WindowEvent::CloseRequested { api, .. } = event {
                on_close_requested(window, api);
            }
        })
        .invoke_handler(tauri::generate_handler![
            list_indexes,
            list_models,
            device_summary,
            list_rerankers,
            get_settings,
            save_settings,
            save_file_presets,
            save_index,
            delete_index,
            start_index,
            cancel_index,
            search_index,
            preload_index,
            preview_index,
            cancel_preview,
            connect_info,
            connect_agent,
            disconnect_agent,
            agents_snippet,
            gpu_status,
            export_index,
            inspect_export,
            import_index,
            winml_install,
            winml_cancel,
            check_update,
            install_update,
            hardware_summary,
            open_release,
        ])
        .run(tauri::generate_context!())
        .expect("error while running tauri application");
}
