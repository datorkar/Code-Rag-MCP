//! High-level facade shared by the MCP server and the Tauri GUI.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{anyhow, bail, Result};
use chrono::Utc;
use serde::Serialize;

use crate::config::{AppConfig, IndexConfig};
use crate::embedder;
use crate::lock::FileLock;
use crate::manifest::Manifest;
use crate::paths::Paths;
use crate::store::{self, ChunkStore, SearchHit};
use crate::snippet;
use crate::sync::{sync_index, Phase, Progress, SyncOptions, SyncReport, SyncTooLarge};

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum IndexStatus {
    Ready,
    Indexing,
    Stale,
    NeverIndexed,
}

#[derive(Debug, Clone, Serialize)]
pub struct IndexInfo {
    #[serde(flatten)]
    pub config: IndexConfig,
    pub status: IndexStatus,
    /// Settings changed since the last build (model / chunking) -> full rebuild needed.
    pub needs_rebuild: bool,
    /// The last full build did not finish; only part of the files is searchable.
    pub incomplete: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SaveResult {
    pub index: IndexConfig,
    pub created: bool,
    /// Set when settings were adjusted (e.g. chunk size clamped to the model).
    pub note: Option<String>,
    /// Model or chunk settings changed on an existing, built index.
    pub needs_rebuild: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchOutcome {
    pub hits: Vec<SearchHit>,
    /// A background sync that finished since the previous search.
    pub auto_sync: Option<SyncReport>,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Engine {
    pub paths: Paths,
    /// Background syncs started by searches, by index id.
    auto: Arc<Mutex<HashMap<String, AutoSync>>>,
}

#[derive(Debug, Default)]
struct AutoSync {
    running: bool,
    /// The running sync is replacing chunks (not just looking for changes).
    writing: Arc<AtomicBool>,
    /// Finished, not yet reported to a search.
    report: Option<SyncReport>,
    skip: Option<Skip>,
}

/// Why the next searches do not try again yet: scanning a big tree only to
/// find that too much changed is not worth repeating on every search.
#[derive(Debug, Clone)]
struct Skip {
    until: Instant,
    tries: u32,
    note: String,
    /// Another build or changed settings end the wait.
    index: IndexConfig,
    cap: usize,
}

/// Indexes older than this show as stale.
const STALE_HOURS: f64 = 7.0 * 24.0;

impl Engine {
    pub fn new() -> Result<Self> {
        Ok(Self::with_paths(Paths::resolve()?))
    }

    pub fn with_paths(paths: Paths) -> Self {
        Self { paths, auto: Default::default() }
    }

    pub fn config(&self) -> Result<AppConfig> {
        AppConfig::load(&self.paths)
    }

    pub fn update_settings(&self, f: impl FnOnce(&mut AppConfig)) -> Result<AppConfig> {
        AppConfig::update(&self.paths, |c| {
            f(c);
            Ok(c.clone())
        })
    }

    /// `(status, needs_rebuild, incomplete)`.
    pub fn status(&self, ix: &IndexConfig) -> (IndexStatus, bool, bool) {
        let lock = self.paths.lock_file(&ix.id);
        // Syncs lock exclusively; searches share the lock and are not "indexing".
        let busy = matches!(FileLock::try_shared(&lock), Ok(None));
        let state = Manifest::load_state(&self.paths, &ix.id);
        let needs_rebuild = ix.last_indexed_at.is_some() && state.fingerprint != ix.fingerprint();
        let incomplete = state.building && !busy;
        let status = if busy {
            IndexStatus::Indexing
        } else if ix.last_indexed_at.is_none() {
            IndexStatus::NeverIndexed
        } else if needs_rebuild
            || incomplete
            || ix.age_hours(Utc::now()).is_some_and(|h| h > STALE_HOURS.max(ix.auto_update_cooldown_hours))
        {
            IndexStatus::Stale
        } else {
            IndexStatus::Ready
        };
        (status, needs_rebuild, incomplete)
    }

    pub fn list(&self) -> Result<Vec<IndexInfo>> {
        Ok(self
            .config()?
            .indexes
            .into_iter()
            .map(|config| {
                let (status, needs_rebuild, incomplete) = self.status(&config);
                IndexInfo { config, status, needs_rebuild, incomplete }
            })
            .collect())
    }

    /// Insert or update an index. Runtime fields (last_indexed_at, chunk_count)
    /// are preserved from the stored copy. `original_id` allows renaming.
    pub fn save_index(&self, mut ix: IndexConfig, original_id: Option<&str>) -> Result<SaveResult> {
        ix.normalize()?;
        if !std::path::Path::new(&ix.root_path).is_dir() {
            bail!("root folder '{}' does not exist or is not a folder", ix.root_path);
        }
        let spec = embedder::model_spec(&ix.embed_model)?;
        let mut note = None;
        if ix.chunk_size > spec.max_chunk_chars {
            note = Some(format!(
                "Chunk size lowered from {} to {} characters: {} reads at most {} tokens.",
                ix.chunk_size, spec.max_chunk_chars, spec.id, spec.max_context
            ));
            ix.chunk_size = spec.max_chunk_chars;
            if ix.chunk_overlap >= ix.chunk_size {
                ix.chunk_overlap = ix.chunk_size / 10;
            }
        }
        AppConfig::update(&self.paths, |cfg| {
            let lookup = original_id.unwrap_or(&ix.id).to_string();
            if lookup != ix.id && cfg.index(&ix.id).is_some() {
                bail!("an index with id '{}' already exists", ix.id);
            }
            cfg.check_id_case(&ix.id)?;
            match cfg.index_mut(&lookup) {
                Some(existing) => {
                    if lookup != ix.id {
                        bail!("renaming index ids is not supported; create a new index instead");
                    }
                    let needs_rebuild =
                        existing.last_indexed_at.is_some() && existing.fingerprint() != ix.fingerprint();
                    ix.last_indexed_at = existing.last_indexed_at;
                    ix.chunk_count = existing.chunk_count;
                    *existing = ix.clone();
                    Ok(SaveResult { index: ix, created: false, needs_rebuild, note })
                }
                None => {
                    ix.last_indexed_at = None;
                    ix.chunk_count = 0;
                    cfg.indexes.push(ix.clone());
                    Ok(SaveResult { index: ix, created: true, needs_rebuild: false, note })
                }
            }
        })
    }

    pub async fn delete_index(&self, id: &str) -> Result<()> {
        let _lock = FileLock::exclusive(&self.paths.lock_file(id), Some(Duration::from_secs(5)))
            .await?
            .ok_or_else(|| anyhow!("index '{id}' is busy; cancel indexing first"))?;
        let conn = store::connect(&self.paths).await?;
        ChunkStore::drop(&conn, id).await?;
        Manifest::delete(&self.paths, id)?;
        AppConfig::update(&self.paths, |c| {
            c.indexes.retain(|i| i.id != id);
            Ok(())
        })
    }

    pub async fn sync(&self, id: &str, opts: SyncOptions) -> Result<SyncReport> {
        sync_index(&self.paths, id, opts).await
    }

    /// Start an incremental sync in the background, unless one is running.
    fn start_auto_sync(&self, ix: &IndexConfig, cap: usize) {
        let writing = {
            let mut auto = self.auto.lock().unwrap();
            let a = auto.entry(ix.id.clone()).or_default();
            if a.running {
                return;
            }
            a.running = true;
            a.writing = Arc::default();
            a.writing.clone()
        };
        let (engine, ix) = (self.clone(), ix.clone());
        tokio::spawn(async move {
            // Also resets `running` if the sync panics.
            struct Done(Engine, String);
            impl Drop for Done {
                fn drop(&mut self) {
                    if let Some(a) = self.0.auto.lock().unwrap().get_mut(&self.1) {
                        a.running = false;
                    }
                }
            }
            let done = Done(engine, ix.id.clone());
            let opts = SyncOptions {
                lock_timeout: Some(Duration::from_secs(10)),
                max_changed_files: Some(cap),
                progress: Some(Arc::new(move |p: &Progress| {
                    if !matches!(p.phase, Phase::Waiting | Phase::Scanning | Phase::Hashing) {
                        writing.store(true, Ordering::Relaxed);
                    }
                })),
                ..Default::default()
            };
            let res = done.0.sync(&ix.id, opts).await;
            let mut auto = done.0.auto.lock().unwrap();
            let Some(a) = auto.get_mut(&ix.id) else { return };
            match res {
                Ok(r) => {
                    a.skip = None;
                    a.report = Some(r);
                }
                Err(e) => {
                    tracing::warn!("background sync of '{}' skipped: {e:#}", ix.id);
                    let (note, first, max) = if e.is::<SyncTooLarge>() {
                        let note = format!(
                            "index not auto-updated: {e}; results may be out of date. \
                             Ask the user to run \"Index now\" in the All-Index app."
                        );
                        (note, 10 * 60, 2 * 3600)
                    } else {
                        (format!("last auto-update failed: {e:#}"), 60, 3600)
                    };
                    let tries = a.skip.as_ref().map_or(0, |s| s.tries);
                    let wait = (first << tries.min(8)).min(max);
                    a.skip = Some(Skip {
                        until: Instant::now() + Duration::from_secs(wait),
                        tries: tries + 1,
                        note,
                        index: ix,
                        cap,
                    });
                }
            }
        });
    }

    /// Wait until no background sync of this index is running.
    pub async fn wait_for_auto_sync(&self, id: &str) {
        while self.auto.lock().unwrap().get(id).is_some_and(|a| a.running) {
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
    }

    /// The model session that embeds queries for `ix`, loaded if needed.
    async fn query_embedder(&self, app: &AppConfig, ix: &IndexConfig) -> Result<embedder::SharedEmbedder> {
        let (model, ep, dir) = (ix.embed_model.clone(), app.execution_provider, self.paths.models_dir());
        let (chunk_size, multilingual) = embedder::model_spec(&ix.embed_model)
            .map(|m| (ix.chunk_size.min(m.max_chunk_chars), m.multilingual))
            .unwrap_or((ix.chunk_size, false));
        let max_len = embedder::max_length_for_chunk_size(chunk_size, multilingual);
        let variant = ix.model_variant(app);
        let threads = app.intra_threads();
        tokio::task::spawn_blocking(move || embedder::cached(&model, ep, &dir, max_len, variant, threads)).await?
    }

    /// Load the model a search of this index will use, so the first search does
    /// not wait for it. Never downloads; does nothing if the index isn't built.
    pub async fn preload(&self, id: &str) -> Result<()> {
        let app = self.config()?;
        let Some(mut ix) = app.index(id).cloned().filter(|i| i.last_indexed_at.is_some()) else { return Ok(()) };
        crate::runtime::ready().await;
        let state = Manifest::load_state(&self.paths, id);
        if !state.fingerprint.is_empty() && state.fingerprint != ix.fingerprint() {
            let Some(built) = ix.as_built(&state.fingerprint) else { return Ok(()) };
            ix = built;
        }
        if embedder::is_downloaded(&ix.embed_model, ix.model_variant(&app), &self.paths.models_dir()) {
            self.query_embedder(&app, &ix).await?;
        }
        Ok(())
    }

    /// Hybrid search. With `allow_auto_sync`, a search on an index that has
    /// `auto_update_on_search` and is past its cooldown starts an incremental
    /// sync in the background; the results come from the index as it is now.
    pub async fn search(
        &self,
        id: &str,
        query: &str,
        limit: usize,
        allow_auto_sync: bool,
    ) -> Result<SearchOutcome> {
        self.search_filtered(id, query, limit, allow_auto_sync, &SearchFilter::default()).await
    }

    /// [`search`](Self::search) restricted to paths matching `filter`.
    pub async fn search_filtered(
        &self,
        id: &str,
        query: &str,
        limit: usize,
        allow_auto_sync: bool,
        filter: &SearchFilter,
    ) -> Result<SearchOutcome> {
        let app = self.config()?;
        let ix = app.index(id).cloned().ok_or_else(|| {
            let ids: Vec<_> = app.indexes.iter().map(|i| i.id.as_str()).collect();
            anyhow!("unknown index '{id}'. Available: {}", ids.join(", "))
        })?;
        // GPU detection decides which model file is used below.
        crate::runtime::ready().await;
        let mut notes = Vec::new();
        let mut auto_sync = None;
        let mut want_sync =
            allow_auto_sync && ix.auto_update_on_search && ix.last_indexed_at.is_some() && ix.is_stale(Utc::now());
        let (mut syncing, mut writing) = (false, false);
        if let Some(a) = self.auto.lock().unwrap().get_mut(id) {
            syncing = a.running;
            writing = a.running && a.writing.load(Ordering::Relaxed);
            if allow_auto_sync {
                auto_sync = a.report.take();
            }
            if a.skip.as_ref().is_some_and(|s| s.index != ix || s.cap != app.auto_sync_max_files) {
                a.skip = None;
            }
            if let Some(s) = a.skip.as_ref().filter(|_| allow_auto_sync) {
                notes.push(s.note.clone());
                want_sync &= Instant::now() >= s.until;
            }
        }

        // Shared lock: wait briefly for a running GUI re-index; LanceDB reads are
        // MVCC-safe, so proceed (with a note) rather than block the LLM forever.
        // Our own background sync changes nothing while it looks for changes.
        let wait = if syncing && !writing { Duration::ZERO } else { Duration::from_secs(3) };
        let _guard = FileLock::shared(&self.paths.lock_file(id), Some(wait)).await?;
        if _guard.is_none() {
            if writing {
                notes.push("changed files are being re-indexed right now; their results may be missing for a moment".into());
            } else if !syncing {
                notes.push("index is currently being updated; results may be incomplete".into());
            }
        }

        let conn = store::connect(&self.paths).await?;
        let Some(store) = ChunkStore::open(&conn, id).await? else {
            bail!("index '{id}' has not been built yet; run reindex first");
        };
        // Embed the query with the model the stored vectors came from, not with
        // settings that were changed but not rebuilt yet.
        let state = Manifest::load_state(&self.paths, id);
        let stored = ix.clone();
        let mut ix = ix;
        if !state.fingerprint.is_empty() && state.fingerprint != ix.fingerprint() {
            ix = ix.as_built(&state.fingerprint).ok_or_else(|| {
                anyhow!("index '{id}' was built by an older version; ask the user to run \"Full rebuild\" in the All-Index app")
            })?;
            notes.push("the index settings changed after it was built; results use the old index until the user rebuilds it".into());
        }
        if state.building && _guard.is_some() {
            notes.push(
                "the last full build of this index was interrupted, so results are incomplete. \
                 Ask the user to run \"Index now\" in the All-Index app."
                    .into(),
            );
        }
        let emb = self.query_embedder(&app, &ix).await?;
        let q = query.to_string();
        let vector = tokio::task::spawn_blocking(move || emb.lock().unwrap().embed_query(&q)).await??;
        let limit = limit.clamp(1, 50);
        let candidates = if app.reranker_model.is_some() { limit.max(app.rerank_candidates) } else { limit };
        let sql = filter.to_sql(&ix.root_path);
        let mut hits = store.search(query, &vector, candidates, sql.as_deref()).await?;
        for h in &mut hits {
            h.document = ix.format(&h.path).is_document();
        }

        if let Some(model) = app.reranker_model.clone().filter(|_| hits.len() > 1) {
            match self.rerank(&model, app.execution_provider, app.fp16_enabled(), query, &hits).await {
                Ok(order) => {
                    hits = order
                        .into_iter()
                        .map(|(i, score)| SearchHit { score, ..hits[i].clone() })
                        .collect();
                }
                Err(e) => {
                    tracing::warn!("rerank failed: {e:#}");
                    notes.push(format!("reranker unavailable ({e}); showing hybrid ranking"));
                }
            }
        }
        // Overlapping / adjacent excerpts of one file become one result.
        let hits = {
            let (paths, ix, query) = (self.paths.clone(), ix.clone(), query.to_string());
            tokio::task::spawn_blocking(move || {
                let manifest = hits.iter().any(|h| h.document).then(|| Manifest::load_cached(&paths, &ix.id)).flatten();
                merge_adjacent(hits, &ix, manifest, limit)
                    .into_iter()
                    .map(|h| snippet::trim_hit(h, &query, app.snippet_max_lines))
                    .collect()
            })
            .await?
        };
        // Started last: the sync needs the lock this search holds.
        drop(_guard);
        if want_sync {
            if let Some(h) = stored.age_hours(Utc::now()).filter(|h| *h >= 1.0 && notes.is_empty()) {
                let age = if h < 48.0 { format!("{h:.0} hours") } else { format!("{:.0} days", h / 24.0) };
                notes.push(format!(
                    "the index was last synced {age} ago; changed files are being looked for in the background now. \
                     Search again in a minute if recent edits are missing"
                ));
            }
            self.start_auto_sync(&stored, app.auto_sync_max_files);
        }
        Ok(SearchOutcome { hits, auto_sync, notes })
    }

    /// Cross-encoder scores; returns `(hit index, score)` best first.
    async fn rerank(
        &self,
        model: &str,
        ep: crate::ExecutionProvider,
        fp16: bool,
        query: &str,
        hits: &[SearchHit],
    ) -> Result<Vec<(usize, f32)>> {
        let rr = {
            let (model, dir) = (model.to_string(), self.paths.models_dir());
            tokio::task::spawn_blocking(move || embedder::cached_reranker(&model, ep, &dir, fp16)).await??
        };
        let docs: Vec<String> = hits
            .iter()
            .map(|h| {
                let body: String = h.text.chars().take(3000).collect();
                if h.context.is_empty() {
                    format!("// File: {}\n{body}", h.path)
                } else {
                    format!("// File: {}\n// In: {}\n{body}", h.path, h.context)
                }
            })
            .collect();
        let q = query.to_string();
        let res = tokio::task::spawn_blocking(move || rr.lock().unwrap().rerank(q, docs, false, Some(16)))
            .await??;
        let mut order: Vec<(usize, f32)> = res.into_iter().map(|r| (r.index, r.score)).collect();
        order.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(order)
    }
}

/// Optional restriction of a search to part of an index.
#[derive(Debug, Clone, Default)]
pub struct SearchFilter {
    /// Glob on the relative path (`Runtime/Engine/**`, `**/*Movement*.cpp`).
    /// Without wildcards it is a path prefix (`Source/Runtime`).
    pub path_glob: Option<String>,
    /// File extensions (`.h`, `cpp`), case-insensitive.
    pub extensions: Vec<String>,
}

impl SearchFilter {
    /// SQL predicate for LanceDB, or `None` when unrestricted.
    /// Paths match case-insensitively; an absolute path inside `root` works too.
    pub fn to_sql(&self, root: &str) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(g) = self.path_glob.as_deref().map(str::trim).filter(|g| !g.is_empty()) {
            let g = g.replace('\\', "/").to_lowercase();
            let root = root.replace('\\', "/").to_lowercase();
            let root = root.trim_end_matches('/');
            let g = match g.strip_prefix(root) {
                Some(rest) if !root.is_empty() && (rest.is_empty() || rest.starts_with('/')) => rest,
                _ => g.as_str(),
            };
            let g = g.trim_start_matches("./").trim_start_matches('/');
            let has_wild = g.contains(['*', '?']);
            let mut like = String::new();
            let mut chars = g.chars().peekable();
            while let Some(c) = chars.next() {
                match c {
                    '*' => {
                        while chars.peek() == Some(&'*') {
                            chars.next();
                        }
                        like.push('%');
                    }
                    '?' => like.push('_'),
                    // Literal in file names, wildcards in LIKE.
                    '_' | '%' => {
                        like.push('\\');
                        like.push(c);
                    }
                    '\'' => like.push_str("''"),
                    c => like.push(c),
                }
            }
            if !has_wild {
                like = format!("{}%", like.trim_end_matches('/'));
            }
            if like != "%" {
                parts.push(format!("lower(path) LIKE '{like}'"));
            }
        }
        let exts: Vec<String> = self
            .extensions
            .iter()
            .map(|e| e.trim().trim_start_matches('.').to_ascii_lowercase())
            .filter(|e| !e.is_empty() && e.chars().all(|c| c.is_ascii_alphanumeric()))
            .map(|e| format!("lower(path) LIKE '%.{e}'"))
            .collect();
        if !exts.is_empty() {
            parts.push(format!("({})", exts.join(" OR ")));
        }
        (!parts.is_empty()).then(|| parts.join(" AND "))
    }
}

/// Files as they are now, looked at while preparing results.
struct Files<'a> {
    ix: &'a IndexConfig,
    manifest: Option<Arc<Manifest>>,
    lines: HashMap<String, Option<Arc<Vec<String>>>>,
    current: HashMap<String, bool>,
}

impl<'a> Files<'a> {
    fn new(ix: &'a IndexConfig, manifest: Option<Arc<Manifest>>) -> Self {
        Self { ix, manifest, lines: HashMap::new(), current: HashMap::new() }
    }

    fn lines(&mut self, rel: &str) -> Option<Arc<Vec<String>>> {
        if let Some(l) = self.lines.get(rel) {
            return l.clone();
        }
        let l = crate::extract::read_lines(&Path::new(&self.ix.root_path).join(rel), self.ix.format(rel));
        self.lines.insert(rel.to_string(), l.clone());
        l
    }

    /// The file is the one that was indexed, so its chunks are right as they are.
    fn is_current(&mut self, rel: &str) -> bool {
        let Some(m) = &self.manifest else { return false };
        *self.current.entry(rel.to_string()).or_insert_with(|| m.is_current(Path::new(&self.ix.root_path), rel))
    }
}

/// Compare a hit with the file as it is now. Code that only moved gets its new
/// line numbers (and headings); code that is gone or edited is marked `outdated`.
fn locate(h: &mut SearchHit, lines: Option<&Vec<String>>, headings: bool) {
    let Some(lines) = lines else {
        h.outdated = true;
        return;
    };
    let text = h.text.replace('\r', "");
    let text = text.trim();
    let (a, b) = (h.start_line as usize, h.end_line as usize);
    if !(a >= 1 && a <= b && b <= lines.len() && lines[a - 1..b].join("\n").contains(text)) {
        // Several identical copies: take the one closest to the old position.
        let all = lines.join("\n");
        let mut line = 1;
        let mut pos = 0;
        let found = all
            .match_indices(text)
            .map(|(i, _)| {
                line += all[pos..i].matches('\n').count();
                pos = i;
                line
            })
            .min_by_key(|l| l.abs_diff(a));
        match found {
            Some(l) if !text.is_empty() => {
                h.start_line = l as u32;
                h.end_line = (l + text.matches('\n').count()) as u32;
            }
            _ => {
                h.outdated = true;
                return;
            }
        }
    }
    // The page or section may have another number or name now.
    if headings {
        h.context = crate::chunker::heading_context(lines, h.start_line as usize);
    }
}

/// Text of two chunks of one unchanged file that overlap or follow each other.
fn join_chunks(a: &SearchHit, b: &SearchHit) -> Option<String> {
    let (a, b) = if (a.start_line, b.end_line) <= (b.start_line, a.end_line) { (a, b) } else { (b, a) };
    if a.text.contains(&b.text) {
        return Some(a.text.clone());
    }
    if b.text.contains(&a.text) {
        return Some(b.text.clone());
    }
    // Chunks of the same lines share their overlap; a few characters may be chance.
    let shared = b.text.char_indices().map(|(i, _)| i).take(4000).filter(|i| *i >= 10).filter(|i| a.text.ends_with(&b.text[..*i])).last();
    match shared {
        Some(n) => Some(format!("{}{}", a.text, &b.text[n..])),
        None if b.start_line == a.end_line + 1 => Some(format!("{}\n{}", a.text, b.text)),
        None => None,
    }
}

/// Merge hits whose line ranges overlap or touch within one file, keeping
/// rank order (a merged hit takes the better rank and score). Source files are
/// read from disk, so hits from files edited since indexing stay separate;
/// documents only if they changed, because converting them takes long.
fn merge_adjacent(hits: Vec<SearchHit>, ix: &IndexConfig, manifest: Option<Arc<Manifest>>, limit: usize) -> Vec<SearchHit> {
    let mut out: Vec<SearchHit> = Vec::new();
    let mut files = Files::new(ix, manifest);
    for mut h in hits {
        if out.len() >= limit && !out.iter().any(|k| k.path == h.path) {
            continue;
        }
        let unchanged = h.document && files.is_current(&h.path);
        let lines = if unchanged { None } else { files.lines(&h.path) };
        if !unchanged {
            let headings = ix.format(&h.path).has_headings();
            locate(&mut h, lines.as_deref(), headings);
        }
        let target = out.iter_mut().find(|k| {
            k.path == h.path
                && !k.outdated
                && !h.outdated
                // A document passage keeps its page / section.
                && (!h.document || k.context == h.context)
                && h.start_line <= k.end_line + 1
                && h.end_line + 1 >= k.start_line
        });
        if let Some(k) = target {
            let (start, end) = (k.start_line.min(h.start_line), k.end_line.max(h.end_line));
            let text = match &lines {
                Some(l) => Some(l[start as usize - 1..end as usize].join("\n")),
                None => join_chunks(k, &h),
            };
            if let Some(text) = text {
                (k.start_line, k.end_line, k.text) = (start, end, text);
                continue;
            }
        }
        if out.len() < limit {
            out.push(h);
        }
    }
    out
}

#[cfg(test)]
mod search_tests {
    use super::*;

    fn at(root: &Path) -> IndexConfig {
        IndexConfig { root_path: root.display().to_string(), ..Default::default() }
    }

    fn page(a: u32, b: u32, context: &str, text: &str) -> SearchHit {
        SearchHit {
            path: "a.html".into(),
            start_line: a,
            end_line: b,
            score: 1.0,
            text: text.into(),
            context: context.into(),
            chunk_lines: None,
            outdated: false,
            document: true,
        }
    }

    #[test]
    fn unchanged_documents_are_not_converted() {
        let dir = tempfile::tempdir().unwrap();
        // Converting this would not find the texts below.
        std::fs::write(dir.path().join("a.html"), "<p>x</p>").unwrap();
        let entry = crate::manifest::FileEntry {
            hash: crate::walker::hash_file(&dir.path().join("a.html")).unwrap(),
            size: 8,
            mtime_ns: 0,
        };
        let m = Manifest { files: [("a.html".to_string(), entry)].into(), ..Default::default() };
        let hits = vec![
            page(3, 4, "A", "tail of the first part\nlast line"),
            page(1, 3, "A", "start\n\ntail of the first part"),
            page(5, 5, "B", "other section"),
            page(5, 5, "A", "next line"),
        ];
        let out = merge_adjacent(hits, &at(dir.path()), Some(Arc::new(m)), 5);
        assert_eq!(out.len(), 2, "{out:?}");
        assert_eq!(out[0].text, "start\n\ntail of the first part\nlast line\nnext line");
        assert_eq!((out[0].start_line, out[0].end_line), (1, 5));
        assert!(!out[1].outdated);
    }

    #[test]
    fn moved_passage_names_its_new_section() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("a.html"), "<h1>New</h1><p>Added.</p><h1>Old, renamed</h1><p>The passage.</p>").unwrap();
        let out = merge_adjacent(vec![page(3, 3, "Old", "The passage.")], &at(dir.path()), None, 5);
        assert_eq!((out[0].outdated, out[0].context.as_str()), (false, "Old, renamed"));
    }

    #[test]
    fn filter_sql() {
        let f = |g: &str, e: &[&str]| SearchFilter {
            path_glob: (!g.is_empty()).then(|| g.to_string()),
            extensions: e.iter().map(|s| s.to_string()).collect(),
        }
        .to_sql(r"D:\Proj");
        assert_eq!(f("", &[]), None);
        assert_eq!(f("Runtime/Engine", &[]).unwrap(), "lower(path) LIKE 'runtime/engine%'");
        assert_eq!(f(r"d:\proj\Runtime\My_Dir", &[]).unwrap(), r"lower(path) LIKE 'runtime/my\_dir%'");
        assert_eq!(f("D:/Proj", &[]), None);
        assert_eq!(f("**", &[]), None);
        assert_eq!(f("Runtime/**/*.cpp", &[]).unwrap(), "lower(path) LIKE 'runtime/%/%.cpp'");
        assert_eq!(f("", &[".h", "CPP"]).unwrap(), "(lower(path) LIKE '%.h' OR lower(path) LIKE '%.cpp')");
        assert!(f("it's", &[]).unwrap().contains("it''s"));
        assert_eq!(f("", &["h; DROP"]), None);
    }

    #[test]
    fn merges_overlapping_hits() {
        let dir = tempfile::tempdir().unwrap();
        let body: String = (1..=30).map(|i| format!("line {i}\n")).collect();
        std::fs::write(dir.path().join("a.cpp"), body).unwrap();
        let hit = |p: &str, a: u32, b: u32, s: f32| SearchHit {
            path: p.into(),
            start_line: a,
            end_line: b,
            score: s,
            text: String::new(),
            context: String::new(),
            chunk_lines: None,
            outdated: false,
            document: false,
        };
        let hits = vec![hit("a.cpp", 10, 15, 0.9), hit("b.cpp", 1, 5, 0.8), hit("a.cpp", 14, 20, 0.7), hit("a.cpp", 25, 28, 0.6)];
        let out = merge_adjacent(hits, &at(dir.path()), None, 5);
        assert_eq!(out.len(), 3);
        assert_eq!((out[0].start_line, out[0].end_line), (10, 20));
        assert!(out[0].text.starts_with("line 10") && out[0].text.ends_with("line 20"));
        assert_eq!(out[2].start_line, 25);
    }

    #[test]
    fn edited_files_keep_hits_apart_and_moved_code_is_found() {
        let dir = tempfile::tempdir().unwrap();
        // Two lines were inserted at the top since indexing; line 5 was edited.
        std::fs::write(dir.path().join("a.cpp"), "new\r\nnew\r\none\r\ntwo\r\nthree\r\nfour\r\nEDITED\r\n").unwrap();
        let hit = |p: &str, a: u32, b: u32, t: &str| SearchHit {
            path: p.into(),
            start_line: a,
            end_line: b,
            score: 1.0,
            text: t.into(),
            context: String::new(),
            chunk_lines: None,
            outdated: false,
            document: false,
        };
        let out = merge_adjacent(
            vec![hit("a.cpp", 1, 2, "one\r\ntwo"), hit("a.cpp", 3, 5, "three\r\nfour\r\nfive"), hit("gone.cpp", 1, 1, "x")],
            &at(dir.path()),
            None,
            5,
        );
        assert_eq!(out.len(), 3);
        assert_eq!((out[0].start_line, out[0].end_line, out[0].outdated), (3, 4, false));
        assert!(out[1].outdated && out[1].text.contains("five"), "stored text is kept");
        assert!(out[2].outdated);
        // Both moved: merged at the new position.
        let out = merge_adjacent(vec![hit("a.cpp", 1, 2, "one\ntwo"), hit("a.cpp", 3, 4, "three\nfour")], &at(dir.path()), None, 5);
        assert_eq!((out.len(), out[0].start_line, out[0].end_line), (1, 3, 6));
        assert_eq!(out[0].text, "one\ntwo\nthree\nfour");
    }
}
