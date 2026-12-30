//! FastEmbed (ONNX Runtime) text embedding with GPU execution providers and
//! a process-wide model cache.

use std::collections::HashMap;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use anyhow::{anyhow, Context, Result};
use fastembed::{EmbeddingModel, TextEmbedding, TextInitOptions};
use serde::Serialize;

use crate::config::{ExecutionProvider, ModelVariant};
use crate::download::{self, OnDownload};
use crate::prepared::SavedModel;

/// Model description for the GUI dropdown / MCP output.
#[derive(Debug, Clone, Serialize)]
pub struct ModelSpec {
    /// Canonical id stored in config (HuggingFace repo id).
    pub id: String,
    pub dim: usize,
    pub max_context: usize,
    /// Largest chunk size (characters) that still fits the context window.
    pub max_chunk_chars: usize,
    pub description: String,
    /// Approximate FP32 ONNX download size.
    pub size_gb: f32,
    /// Approximate size of the FP16 / INT8 file; `None` = the model has none.
    pub fp16_gb: Option<f32>,
    pub int8_gb: Option<f32>,
    /// Shown first in the GUI.
    pub recommended: bool,
    /// Trained on many languages (the others: English, or English and code).
    pub multilingual: bool,
}

/// Aliases for upstream repo names that FastEmbed serves from mirror repos.
const ALIASES: &[(&str, EmbeddingModel)] = &[
    ("BAAI/bge-base-en-v1.5", EmbeddingModel::BGEBaseENV15),
    ("BAAI/bge-small-en-v1.5", EmbeddingModel::BGESmallENV15),
    ("BAAI/bge-large-en-v1.5", EmbeddingModel::BGELargeENV15),
    ("sentence-transformers/all-MiniLM-L6-v2", EmbeddingModel::AllMiniLML6V2),
];

/// Shown first, in this order (first = default for new indexes).
/// - jina v2 base code: trained on code + docstrings, 8k context. Default.
/// - bge-small-en-v1.5: ~5x faster, 512 ctx; for very large codebases / laptops.
/// - gte-base-en-v1.5: strong general retrieval, 8k context, no prefixes.
/// - modernbert-embed-large: best quality (code in pre-training), 8k, slowest.
/// - bge-m3: documents in any language, 8k context. Default for documents.
/// - multilingual-e5-small: the same for laptops; 512 ctx.
const RECOMMENDED: &[EmbeddingModel] = &[
    EmbeddingModel::JinaEmbeddingsV2BaseCode,
    EmbeddingModel::BGESmallENV15,
    EmbeddingModel::GTEBaseENV15,
    EmbeddingModel::ModernBertEmbedLarge,
    EmbeddingModel::BGEM3,
    EmbeddingModel::MultilingualE5Small,
];

fn is_multilingual(m: &EmbeddingModel) -> bool {
    use EmbeddingModel::*;
    matches!(
        m,
        BGEM3 | MultilingualE5Small | MultilingualE5Base | MultilingualE5Large | ParaphraseMLMiniLML12V2
            | ParaphraseMLMiniLML12V2Q | ParaphraseMLMpnetBaseV2 | EmbeddingGemma300M | EmbeddingGemma300MQ
            | EmbeddingGemma300MQ4
    )
}

/// Download size in GB. From FastEmbed's supported-models page where the repo
/// matches the one the Rust crate loads; otherwise ≈ FP32 parameters × 4 bytes.
fn size_gb(m: &EmbeddingModel) -> f32 {
    use EmbeddingModel::*;
    match m {
        AllMiniLML6V2 | AllMiniLML6V2Q | SnowflakeArcticEmbedXS | SnowflakeArcticEmbedXSQ | BGESmallZHV15 => 0.09,
        AllMiniLML12V2 | AllMiniLML12V2Q | BGESmallENV15 | BGESmallENV15Q | SnowflakeArcticEmbedS
        | SnowflakeArcticEmbedSQ => 0.13,
        ClipVitB32 => 0.25,
        SnowflakeArcticEmbedM | SnowflakeArcticEmbedMQ => 0.43,
        AllMpnetBaseV2 | BGEBaseENV15 | BGEBaseENV15Q => 0.44,
        ParaphraseMLMiniLML12V2 | ParaphraseMLMiniLML12V2Q | MultilingualE5Small => 0.47,
        NomicEmbedTextV1 | NomicEmbedTextV15 | NomicEmbedTextV15Q | JinaEmbeddingsV2BaseEN => 0.52,
        SnowflakeArcticEmbedMLong | SnowflakeArcticEmbedMLongQ => 0.54,
        GTEBaseENV15 | GTEBaseENV15Q => 0.55,
        JinaEmbeddingsV2BaseCode | MxbaiEmbedLargeV1 | MxbaiEmbedLargeV1Q => 0.64,
        ParaphraseMLMpnetBaseV2 => 1.00,
        SnowflakeArcticEmbedL | SnowflakeArcticEmbedLQ => 1.02,
        MultilingualE5Base => 1.11,
        EmbeddingGemma300M | EmbeddingGemma300MQ | EmbeddingGemma300MQ4 => 1.23,
        BGELargeZHV15 => 1.30,
        BGELargeENV15 | BGELargeENV15Q => 1.34,
        ModernBertEmbedLarge => 1.58,
        GTELargeENV15 | GTELargeENV15Q => 1.74,
        MultilingualE5Large => 2.24,
        BGEM3 => 2.27,
    }
}

/// Whether a usable file of this variant exists. (Checked on Hugging Face.)
fn has_variant(m: &EmbeddingModel, variant: ModelVariant) -> bool {
    match (m, variant) {
        // Google: its activations do not fit FP16.
        (EmbeddingModel::EmbeddingGemma300M, ModelVariant::Fp16) => false,
        // Conversions only exist for a different export of this model.
        (EmbeddingModel::ClipVitB32, ModelVariant::Fp16 | ModelVariant::Int8) => false,
        _ => true,
    }
}

fn variant_gb(m: &EmbeddingModel, variant: ModelVariant) -> Option<f32> {
    has_variant(m, variant).then(|| size_gb(m) * variant.size_factor())
}

/// (query prefix, document prefix) each model was trained with.
fn prefixes(m: &EmbeddingModel) -> (&'static str, &'static str) {
    use EmbeddingModel::*;
    const BGE_Q: &str = "Represent this sentence for searching relevant passages: ";
    match m {
        BGESmallENV15 | BGESmallENV15Q | BGEBaseENV15 | BGEBaseENV15Q | BGELargeENV15 | BGELargeENV15Q
        | MxbaiEmbedLargeV1 | MxbaiEmbedLargeV1Q | SnowflakeArcticEmbedXS | SnowflakeArcticEmbedXSQ
        | SnowflakeArcticEmbedS | SnowflakeArcticEmbedSQ | SnowflakeArcticEmbedM | SnowflakeArcticEmbedMQ
        | SnowflakeArcticEmbedMLong | SnowflakeArcticEmbedMLongQ | SnowflakeArcticEmbedL
        | SnowflakeArcticEmbedLQ => (BGE_Q, ""),
        BGESmallZHV15 | BGELargeZHV15 => ("为这个句子生成表示以用于检索相关文章：", ""),
        NomicEmbedTextV1 | NomicEmbedTextV15 | NomicEmbedTextV15Q | ModernBertEmbedLarge => {
            ("search_query: ", "search_document: ")
        }
        MultilingualE5Small | MultilingualE5Base | MultilingualE5Large => ("query: ", "passage: "),
        EmbeddingGemma300M | EmbeddingGemma300MQ | EmbeddingGemma300MQ4 => {
            ("task: code retrieval | query: ", "title: none | text: ")
        }
        _ => ("", ""),
    }
}

/// Document prefix changed in v3 for these models (was empty); their indexes
/// rebuild once. Used by `IndexConfig::fingerprint`.
pub(crate) fn has_v3_doc_prefix(model_name: &str) -> bool {
    use EmbeddingModel::*;
    matches!(
        resolve_model(model_name),
        Ok(ModernBertEmbedLarge
            | MultilingualE5Small
            | MultilingualE5Base
            | MultilingualE5Large
            | EmbeddingGemma300M
            | EmbeddingGemma300MQ
            | EmbeddingGemma300MQ4)
    )
}

/// Context length (tokens) each model was trained for.
fn max_context(m: &EmbeddingModel) -> usize {
    use EmbeddingModel::*;
    match m {
        JinaEmbeddingsV2BaseCode | JinaEmbeddingsV2BaseEN | NomicEmbedTextV1 | NomicEmbedTextV15
        | NomicEmbedTextV15Q | GTEBaseENV15 | GTEBaseENV15Q | GTELargeENV15 | GTELargeENV15Q
        | ModernBertEmbedLarge | BGEM3 => 8192,
        EmbeddingGemma300M | EmbeddingGemma300MQ | EmbeddingGemma300MQ4 | SnowflakeArcticEmbedMLong
        | SnowflakeArcticEmbedMLongQ => 2048,
        AllMpnetBaseV2 => 384,
        AllMiniLML6V2 | AllMiniLML6V2Q | AllMiniLML12V2 | AllMiniLML12V2Q => 256,
        ParaphraseMLMiniLML12V2 | ParaphraseMLMiniLML12V2Q | ParaphraseMLMpnetBaseV2 => 128,
        ClipVitB32 => 77,
        _ => 512,
    }
}

/// FastEmbed's pre-quantized duplicates (`...Q`, `...Q4`). They share their
/// repo id with the full-precision model, so they are hidden from the model
/// list; INT8 is chosen per index (Precision) instead.
fn is_builtin_quantized(m: &EmbeddingModel) -> bool {
    let n = format!("{m:?}");
    n.ends_with('Q') || n.ends_with("Q4")
}

fn display_id(m: &EmbeddingModel, code: &str) -> String {
    ALIASES
        .iter()
        .find(|(_, model)| model == m)
        .map(|(alias, _)| alias.to_string())
        .unwrap_or_else(|| code.to_string())
}

pub fn supported_models() -> Vec<ModelSpec> {
    let mut v: Vec<ModelSpec> = TextEmbedding::list_supported_models()
        .into_iter()
        .filter(|info| !is_builtin_quantized(&info.model))
        .map(|info| ModelSpec {
            id: display_id(&info.model, &info.model_code),
            dim: info.dim,
            max_context: max_context(&info.model),
            max_chunk_chars: max_chunk_chars(max_context(&info.model), is_multilingual(&info.model)),
            description: info.description.clone(),
            size_gb: size_gb(&info.model),
            fp16_gb: variant_gb(&info.model, ModelVariant::Fp16),
            int8_gb: variant_gb(&info.model, ModelVariant::Int8),
            recommended: RECOMMENDED.contains(&info.model),
            multilingual: is_multilingual(&info.model),
        })
        .collect();
    // Recommended first (fixed order), then by dimensions, context, size (ascending).
    v.sort_by(|a, b| {
        let rank = |s: &ModelSpec| {
            RECOMMENDED
                .iter()
                .position(|r| resolve_model(&s.id).ok().as_ref() == Some(r))
                .unwrap_or(usize::MAX)
        };
        rank(a)
            .cmp(&rank(b))
            .then(a.dim.cmp(&b.dim))
            .then(a.max_context.cmp(&b.max_context))
            .then(a.size_gb.total_cmp(&b.size_gb))
            .then_with(|| a.id.cmp(&b.id))
    });
    v
}

/// Map a config string (HF id, alias, or FastEmbed enum name) to a model.
pub fn resolve_model(name: &str) -> Result<EmbeddingModel> {
    let n = name.trim();
    if let Some((_, m)) = ALIASES.iter().find(|(a, _)| a.eq_ignore_ascii_case(n)) {
        return Ok(m.clone());
    }
    // Repo ids are shared by full-precision and pre-quantized variants: prefer
    // the full-precision one.
    let all = TextEmbedding::list_supported_models();
    if let Some(info) = all
        .iter()
        .filter(|i| !is_builtin_quantized(&i.model))
        .find(|i| i.model_code.eq_ignore_ascii_case(n))
    {
        return Ok(info.model.clone());
    }
    n.parse::<EmbeddingModel>()
        .map_err(|_| anyhow!("unsupported embedding model '{name}' (see supported_models())"))
}

pub fn model_spec(name: &str) -> Result<ModelSpec> {
    let model = resolve_model(name)?;
    let info = TextEmbedding::get_model_info(&model)?;
    Ok(ModelSpec {
        id: display_id(&model, &info.model_code),
        dim: info.dim,
        max_context: max_context(&model),
        max_chunk_chars: max_chunk_chars(max_context(&model), is_multilingual(&model)),
        description: info.description.clone(),
        size_gb: size_gb(&model),
        fp16_gb: variant_gb(&model, ModelVariant::Fp16),
        int8_gb: variant_gb(&model, ModelVariant::Int8),
        recommended: RECOMMENDED.contains(&model),
        multilingual: is_multilingual(&model),
    })
}

/// What a build is running on, for the progress display.
#[derive(Debug, Clone, Serialize)]
pub struct RunningModel {
    /// Without the publisher (`bge-m3`).
    pub name: String,
    pub variant: ModelVariant,
    /// `CPU`, `GPU` or `NPU`.
    pub device: &'static str,
    /// Copies of the model working in parallel.
    pub sessions: usize,
    /// Set when it does not run in the precision it should.
    pub warning: Option<String>,
    /// While embedding, if it can be measured.
    pub gpu_memory: Option<GpuUse>,
}

/// Video memory in bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct GpuUse {
    /// Held by All-Index.
    pub used: u64,
    /// Most it wants to hold right now.
    pub limit: u64,
    /// Taken by other programs.
    pub others: u64,
}

impl RunningModel {
    pub fn new(e: &Embedder, wanted: ModelVariant, ep: ExecutionProvider, sessions: usize) -> Self {
        let label = |v: ModelVariant| format!("{v:?}").to_uppercase();
        Self {
            name: e.spec.id.rsplit('/').next().unwrap_or(&e.spec.id).to_string(),
            variant: e.variant,
            device: crate::runtime::planned_device(ep),
            sessions,
            gpu_memory: None,
            warning: e
                .fallback
                .as_ref()
                .map(|why| format!("Running in {} instead of {}: {why}", label(e.variant), label(wanted))),
        }
    }
}

/// Room for the document prefix, which is added when embedding.
const PREFIX_TOKENS: usize = 8;

/// A loaded model. `embed` is CPU/GPU-bound and synchronous; call it from
/// `spawn_blocking`.
pub struct Embedder {
    model: TextEmbedding,
    pub spec: ModelSpec,
    /// The ONNX variant actually in use.
    pub variant: ModelVariant,
    /// Why it is not the requested one.
    pub fallback: Option<String>,
    query_prefix: &'static str,
    doc_prefix: &'static str,
}

impl Embedder {
    pub fn load(
        model_name: &str,
        ep: ExecutionProvider,
        cache_dir: &Path,
        max_length: usize,
    ) -> Result<Self> {
        Self::load_with(model_name, ep, cache_dir, max_length, ModelVariant::Fp32, None)
    }

    /// Load a specific ONNX variant (FP16 / INT8 file of the model repo);
    /// falls back to FP32 if the variant is missing or fails to load.
    pub fn load_with(
        model_name: &str,
        ep: ExecutionProvider,
        cache_dir: &Path,
        max_length: usize,
        variant: ModelVariant,
        threads: Option<usize>,
    ) -> Result<Self> {
        let model = resolve_model(model_name)?;
        let spec = model_spec(model_name)?;
        let max_length = max_length.clamp(spec.max_context.min(128), spec.max_context);
        tracing::info!(
            "loading embedding model {} (dim {}, max_length {max_length}, ep {ep:?})",
            spec.id,
            spec.dim
        );
        let (eps, policy) = crate::runtime::session_plan(ep);
        let mut opts = TextInitOptions::new(model.clone())
            .with_environment(crate::runtime::environment()?)
            .with_cache_dir(cache_dir.to_path_buf())
            .with_show_download_progress(false)
            .with_max_length(max_length)
            .with_execution_providers(eps);
        if let Some(p) = policy {
            opts = opts.with_auto_device(p);
        }
        if let Some(t) = threads {
            opts = opts.with_intra_threads(t);
        }
        // Loading for a search must not download the variant when the standard
        // files are there; builds fetch it first ([`ensure_model`]).
        let files = CachedFiles::of(&model, variant, cache_dir)?;
        let mut fallback = None;
        let source = match variant_source(&model, &files.repo, variant) {
            Some(s) if files.variant || !files.fp32 => Some(s),
            Some(_) => {
                fallback = Some("the file has not been downloaded".to_string());
                None
            }
            // No FP16 is expected for such a model; INT8 was the user's choice.
            None if variant == ModelVariant::Int8 => {
                fallback = Some("this model has no INT8 version".to_string());
                None
            }
            None => None,
        };
        let variant_model = match source {
            Some(source) => match load_variant_embedder(&model, &source, variant, ep, cache_dir, max_length, threads) {
                Ok(te) => {
                    tracing::info!("using {variant:?} variant of {}", spec.id);
                    Some(te)
                }
                Err(e) => {
                    tracing::warn!("{variant:?} variant of {} unavailable ({e:#}); using FP32", spec.id);
                    fallback = Some(format!("the file could not be loaded: {e:#}"));
                    None
                }
            },
            None => None,
        };
        let loaded = if variant_model.is_some() { variant } else { ModelVariant::Fp32 };
        let te = match variant_model {
            Some(te) => te,
            None => {
                let original = || {
                    TextEmbedding::try_new(opts).with_context(|| format!("initialising embedding model {}", spec.id))
                };
                // Quantized models hardly run on the GPU providers that compile.
                let info = TextEmbedding::get_model_info(&model)?;
                let on_disk = if files.fp32 && !is_builtin_quantized(&model) {
                    with_extra(&info.model_file, &info.additional_files)
                        .iter()
                        .map(|f| hf_file(cache_dir, &files.repo, f))
                        .collect::<Result<Vec<_>>>()?
                } else {
                    Vec::new()
                };
                load_saved_or(&model, &on_disk, ep, cache_dir, max_length, threads, original)?
            }
        };
        let (query_prefix, doc_prefix) = prefixes(&model);
        Ok(Self { model: te, spec, variant: loaded, fallback, query_prefix, doc_prefix })
    }

    /// Memory for the weights of one copy of the model.
    pub fn weight_bytes(&self) -> u64 {
        (self.spec.size_gb as f64 * 1e9 * self.variant.size_factor() as f64) as u64
    }

    /// Peak working memory of a batch of `n` texts padded to `len` tokens.
    pub fn batch_cost(&self) -> impl Fn(usize, usize) -> u64 + Copy + Send + 'static {
        let bytes = if self.variant == ModelVariant::Fp16 { 2 } else { 4 };
        let dim = self.spec.dim;
        move |n, len| crate::batching::batch_bytes(n, len, dim, bytes)
    }

    /// Counts the real tokens of texts (truncated to the model's max length),
    /// also while the model is busy.
    pub fn token_counter(&self) -> impl Fn(&[String]) -> Result<Vec<usize>> + Send + Sync + 'static {
        let mut tokenizer = self.model.tokenizer.clone();
        tokenizer.with_padding(None);
        move |texts| {
            let enc = tokenizer
                .encode_batch(texts.iter().map(|t| t.as_str()).collect::<Vec<_>>(), true)
                .map_err(|e| anyhow!("tokenizing: {e}"))?;
            Ok(enc.iter().map(|e| e.len() + PREFIX_TOKENS).collect())
        }
    }

    pub fn embed_documents(&mut self, texts: &[String], batch: usize) -> Result<Vec<Vec<f32>>> {
        let docs: Vec<String>;
        let input: &[String] = if !self.doc_prefix.is_empty() {
            docs = texts.iter().map(|t| format!("{}{t}", self.doc_prefix)).collect();
            &docs
        } else {
            texts
        };
        self.model.embed(input, Some(batch.max(1))).context("embedding batch")
    }

    pub fn embed_query(&mut self, query: &str) -> Result<Vec<f32>> {
        let q = format!("{}{}", self.query_prefix, query);
        let mut v = self.model.embed(vec![q], Some(1)).context("embedding query")?;
        v.pop().ok_or_else(|| anyhow!("model returned no embedding"))
    }
}

pub type SharedEmbedder = Arc<Mutex<Embedder>>;

/// Loaded models by key. Each key has its own lock, so parallel first uses of
/// a model load it once while other models stay usable.
struct ModelCache<T>(OnceLock<Mutex<HashMap<String, Slot<T>>>>);
type Slot<T> = Arc<Mutex<Option<T>>>;

impl<T: Clone> ModelCache<T> {
    fn map(&self) -> std::sync::MutexGuard<'_, HashMap<String, Slot<T>>> {
        self.0.get_or_init(Default::default).lock().unwrap()
    }

    fn get_or_load(&self, key: String, load: impl FnOnce() -> Result<T>) -> Result<T> {
        let slot = self.map().entry(key).or_default().clone();
        // A panic while loading leaves the slot empty, which is still valid.
        let mut loaded = slot.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(m) = &*loaded {
            return Ok(m.clone());
        }
        let m = load()?;
        *loaded = Some(m.clone());
        Ok(m)
    }
}

static EMBEDDERS: ModelCache<SharedEmbedder> = ModelCache(OnceLock::new());
static RERANKERS: ModelCache<SharedReranker> = ModelCache(OnceLock::new());

/// Drop all loaded ONNX sessions (e.g. after new execution providers were
/// installed); they are recreated lazily on next use.
pub fn clear_caches() {
    EMBEDDERS.map().clear();
    RERANKERS.map().clear();
}

static LAST_USE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn now_secs() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

fn touch() {
    LAST_USE.store(now_secs(), std::sync::atomic::Ordering::Relaxed);
}

/// Drop the extra per-worker sessions (worker > 0) after a sync; worker 0
/// stays loaded for searches.
pub fn drop_worker_sessions() {
    EMBEDDERS.map().retain(|k, _| k.ends_with("|w0"));
}

/// Unload these sessions, except where a search is using one.
pub fn unload(sessions: Vec<SharedEmbedder>) {
    EMBEDDERS.map().retain(|_, slot| match slot.try_lock() {
        Ok(e) => !e.as_ref().is_some_and(|e| sessions.iter().any(|s| Arc::ptr_eq(s, e))),
        Err(_) => true, // still loading: not one of these
    });
}

/// Unload every model if none was used for `idle`. Sessions still held by a
/// running sync stay alive until it finishes. Returns true if anything was unloaded.
pub fn unload_if_idle(idle: std::time::Duration) -> bool {
    let empty = EMBEDDERS.map().is_empty() && RERANKERS.map().is_empty();
    if empty || now_secs().saturating_sub(LAST_USE.load(std::sync::atomic::Ordering::Relaxed)) < idle.as_secs() {
        return false;
    }
    clear_caches();
    true
}

/// Process-wide cache so the MCP server does not reload ONNX sessions per call.
pub fn cached(
    model_name: &str,
    ep: ExecutionProvider,
    cache_dir: &Path,
    max_length: usize,
    variant: ModelVariant,
    threads: Option<usize>,
) -> Result<SharedEmbedder> {
    cached_worker(model_name, ep, cache_dir, max_length, variant, threads, 0)
}

/// Like [`cached`], but `worker` selects an independent session of the same
/// model (used to run several batches concurrently on a GPU).
pub fn cached_worker(
    model_name: &str,
    ep: ExecutionProvider,
    cache_dir: &Path,
    max_length: usize,
    variant: ModelVariant,
    threads: Option<usize>,
    worker: usize,
) -> Result<SharedEmbedder> {
    touch();
    // A search may have loaded FP32 before the variant was downloaded: that
    // session is replaced once the variant is there.
    let on_disk = CachedFiles::of(&resolve_model(model_name)?, variant, cache_dir)?.variant;
    let key = |on_disk: bool| {
        format!(
            "{}|{ep:?}|{max_length}|{variant:?}|{on_disk}|t{threads:?}|w{worker}",
            model_name.to_ascii_lowercase()
        )
    };
    if on_disk {
        EMBEDDERS.map().remove(&key(false));
    }
    EMBEDDERS.get_or_load(key(on_disk), || {
        Ok(Arc::new(Mutex::new(Embedder::load_with(model_name, ep, cache_dir, max_length, variant, threads)?)))
    })
}

/// Where a variant is downloaded from. `files` holds the graph, then its
/// external weights if they are a file of their own.
struct VariantSource {
    repo: String,
    files: Vec<String>,
}

/// Models whose own repo lacks the variant, and a repo with the same weights
/// converted to it.
fn converted_repo(model: &EmbeddingModel, variant: ModelVariant) -> Option<&'static str> {
    use EmbeddingModel::*;
    match (model, variant) {
        (BGEM3, _) => Some("Xenova/bge-m3"),
        (MultilingualE5Small, _) => Some("Xenova/multilingual-e5-small"),
        (MultilingualE5Base, _) => Some("Xenova/multilingual-e5-base"),
        (MultilingualE5Large, _) => Some("Xenova/multilingual-e5-large"),
        (JinaEmbeddingsV2BaseEN, _) => Some("Xenova/jina-embeddings-v2-base-en"),
        (AllMiniLML6V2, _) => Some("Xenova/all-MiniLM-L6-v2"),
        (NomicEmbedTextV1, ModelVariant::Fp16) => Some("Xenova/nomic-embed-text-v1"),
        _ => None,
    }
}

/// `None` = the model's standard files.
fn variant_source(model: &EmbeddingModel, repo: &str, variant: ModelVariant) -> Option<VariantSource> {
    let file = variant.onnx_file().filter(|_| has_variant(model, variant))?;
    let mut files = vec![file.to_string()];
    if *model == EmbeddingModel::EmbeddingGemma300M {
        files.push(format!("{file}_data"));
    }
    Some(VariantSource { repo: converted_repo(model, variant).unwrap_or(repo).to_string(), files })
}

/// Indexes built with INT8 before 0.4.2 really hold FP32 vectors for these
/// models, because the INT8 file could not be loaded.
pub(crate) fn int8_was_fp32(model_name: &str) -> bool {
    resolve_model(model_name).is_ok_and(|m| {
        converted_repo(&m, ModelVariant::Int8).is_some() || m == EmbeddingModel::EmbeddingGemma300M
    })
}

/// Which files of a model are on disk.
struct CachedFiles {
    repo: String,
    variant: bool,
    fp32: bool,
}

impl CachedFiles {
    fn of(model: &EmbeddingModel, variant: ModelVariant, cache_dir: &Path) -> Result<Self> {
        let info = TextEmbedding::get_model_info(model)?;
        let repo = info.model_code.clone();
        let cached = |repo: &str, f: &str| download::cache(cache_dir).model(repo.to_string()).get(f).is_some();
        let tokenizer = cached(&repo, "tokenizer.json");
        Ok(Self {
            variant: tokenizer && variant_source(model, &repo, variant).is_some_and(|s| s.files.iter().all(|f| cached(&s.repo, f))),
            // Some models keep their weights in a second file.
            fp32: tokenizer && with_extra(&info.model_file, &info.additional_files).iter().all(|f| cached(&repo, f)),
            repo,
        })
    }
}

/// Download the model file [`Embedder::load_with`] will use, if it is missing.
pub async fn ensure_model(
    model_name: &str,
    variant: ModelVariant,
    cache_dir: &Path,
    cancel: &std::sync::atomic::AtomicBool,
    on_progress: OnDownload<'_>,
) -> Result<()> {
    let model = resolve_model(model_name)?;
    let (repo, files) = {
        let info = TextEmbedding::get_model_info(&model)?;
        (info.model_code.clone(), with_extra(&info.model_file, &info.additional_files))
    };
    ensure_files(cache_dir, &repo, variant_source(&model, &repo, variant), files, cancel, on_progress).await
}

/// Whether [`Embedder::load_with`] can load this model without a download.
pub fn is_downloaded(model_name: &str, variant: ModelVariant, cache_dir: &Path) -> bool {
    let Ok(model) = resolve_model(model_name) else { return false };
    // Repos without the variant are loaded as FP32.
    CachedFiles::of(&model, variant, cache_dir).is_ok_and(|f| f.variant || f.fp32)
}

/// [`ensure_model`] for the reranker, so the first search does not have to wait for it.
pub async fn ensure_reranker(
    name: &str,
    fp16: bool,
    cache_dir: &Path,
    cancel: &std::sync::atomic::AtomicBool,
    on_progress: OnDownload<'_>,
) -> Result<()> {
    let model = resolve_reranker(name)?;
    let info = TextRerank::get_model_info(&model);
    let files = with_extra(&info.model_file, &info.additional_files);
    ensure_files(cache_dir, &info.model_code, fp16.then(|| reranker_fp16(&model)), files, cancel, on_progress).await
}

fn with_extra(file: &str, extra: &[String]) -> Vec<String> {
    std::iter::once(file.to_string()).chain(extra.iter().cloned()).collect()
}

/// The variant file when the repo has it, else the standard files (the same
/// fallback as when loading).
async fn ensure_files(
    cache_dir: &Path,
    repo: &str,
    variant: Option<VariantSource>,
    files: Vec<String>,
    cancel: &std::sync::atomic::AtomicBool,
    on_progress: OnDownload<'_>,
) -> Result<()> {
    if let Some(v) = variant {
        match download::fetch(cache_dir, &v.repo, &v.files, cancel, &mut *on_progress).await {
            Err(e) if !e.is::<crate::Cancelled>() => tracing::warn!("{e:#}; using FP32"),
            r => return r,
        }
    }
    download::fetch(cache_dir, repo, &files, cancel, on_progress).await
}

/// Chunk size (characters) that fits a model's context: ~2.75 chars/token
/// for code (identifiers and symbols split into many tokens), minus room for
/// the `// File:` / `// In:` header lines and special tokens, rounded down to 100.
/// 512-token models -> 1100 chars; 8192-token models -> 22300 chars.
/// Multilingual models also read languages without spaces, with about
/// 1.4 chars/token (Chinese): 512 tokens -> 600 chars.
pub fn max_chunk_chars(max_context_tokens: usize, multilingual: bool) -> usize {
    let tokens = max_context_tokens.saturating_sub(80);
    let chars = if multilingual { tokens * 7 / 5 } else { tokens * 11 / 4 };
    (chars / 100 * 100).max(200)
}

/// Token budget derived from chunk size (~3 chars/token for code, plus headroom).
/// Languages without spaces need more (measured: Chinese 1.34-1.41 chars/token).
pub fn max_length_for_chunk_size(chunk_size: usize, multilingual: bool) -> usize {
    let tokens = if multilingual { chunk_size * 3 / 4 } else { chunk_size / 3 };
    (tokens + 96).next_power_of_two().clamp(256, 8192)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Downloads a model (or set RAG_TEST_MODELS).
    #[test]
    #[ignore]
    fn compiled_models_embed_like_the_original() {
        let tmp = tempfile::tempdir().unwrap();
        let cache = std::env::var("RAG_TEST_MODELS").map(Into::into).unwrap_or(tmp.path().to_path_buf());
        let ep = ExecutionProvider::Cpu;
        let model = resolve_model("BAAI/bge-small-en-v1.5").unwrap();
        let texts = ["void ApplyDamage(float Amount)", "A longer text, so that one of the two is padded."];
        for variant in [ModelVariant::Fp32, ModelVariant::Fp16] {
            let mut original = Embedder::load_with("BAAI/bge-small-en-v1.5", ep, &cache, 256, variant, None).unwrap();
            let info = TextEmbedding::get_model_info(&model).unwrap();
            let file = match variant_source(&model, &info.model_code, variant) {
                Some(s) => hf_file(&cache, &s.repo, &s.files[0]).unwrap(),
                None => hf_file(&cache, &info.model_code, &info.model_file).unwrap(),
            };
            let onnx = SavedModel::for_test(tmp.path(), &file, ep).read_or_create().expect("compiles");
            let mut compiled = load_onnx(&model, onnx, Vec::new(), ep, &cache, 256, None).unwrap();
            let a = original.model.embed(texts, None).unwrap();
            let b = compiled.embed(texts, None).unwrap();
            for (a, b) in a.iter().zip(&b) {
                let cos: f32 = a.iter().zip(b).map(|(x, y)| x * y).sum();
                assert!(cos > 0.9999, "{variant:?}: {cos}");
            }
        }
    }

    #[test]
    fn resolves_aliases_and_codes() {
        assert_eq!(resolve_model("BAAI/bge-base-en-v1.5").unwrap(), EmbeddingModel::BGEBaseENV15);
        assert_eq!(
            resolve_model("jinaai/jina-embeddings-v2-base-code").unwrap(),
            EmbeddingModel::JinaEmbeddingsV2BaseCode
        );
        assert_eq!(resolve_model("BGESmallENV15").unwrap(), EmbeddingModel::BGESmallENV15);
        assert!(resolve_model("nope/nope").is_err());
        let specs = supported_models();
        assert_eq!(specs[0].id, "jinaai/jina-embeddings-v2-base-code");
        assert_eq!(specs[0].max_context, 8192);
        let m3 = model_spec("BAAI/bge-m3").unwrap();
        assert!((m3.fp16_gb.unwrap() - 1.13).abs() < 0.01 && (m3.int8_gb.unwrap() - 0.57).abs() < 0.01);
        let missing = |v: fn(&ModelSpec) -> Option<f32>| specs.iter().filter(|s| v(s).is_none()).count();
        assert_eq!((missing(|s| s.fp16_gb), missing(|s| s.int8_gb)), (2, 1));
        assert_eq!(model_spec("BAAI/bge-small-en-v1.5").unwrap().max_chunk_chars, 1100);
        assert_eq!(model_spec("intfloat/multilingual-e5-small").unwrap().max_chunk_chars, 600);
        // Chinese text of the chunk size still fits.
        assert!([600, 2000, 3900].iter().all(|c| max_length_for_chunk_size(*c, true) as f32 > *c as f32 / 1.34 + 40.0));
        // No duplicate ids in the list (pre-quantized variants hidden).
        let mut ids: Vec<_> = specs.iter().map(|s| s.id.to_ascii_lowercase()).collect();
        let n = ids.len();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), n, "duplicate model ids in list");
        // Shared repo id resolves to the full-precision model.
        assert_eq!(resolve_model("Xenova/all-MiniLM-L12-v2").unwrap(), EmbeddingModel::AllMiniLML12V2);
        assert_eq!(resolve_model("Alibaba-NLP/gte-base-en-v1.5").unwrap(), EmbeddingModel::GTEBaseENV15);
        // Corrected context lengths.
        assert_eq!(model_spec("Alibaba-NLP/gte-base-en-v1.5").unwrap().max_context, 8192);
        assert_eq!(model_spec("snowflake/snowflake-arctic-embed-m-long").unwrap().max_context, 2048);
        assert_eq!(model_spec("Xenova/all-MiniLM-L12-v2").unwrap().max_context, 256);
        // Non-recommended: dims, then context, then size (ascending).
        let rest: Vec<_> = specs.iter().filter(|s| !s.recommended).collect();
        let key = |s: &ModelSpec| (s.dim, s.max_context, s.size_gb);
        assert!(rest.windows(2).all(|w| key(w[0]) <= key(w[1])));
        assert_eq!(specs.iter().filter(|s| s.recommended).count(), 6);
        assert!(model_spec(crate::config::DEFAULT_DOCUMENT_MODEL).unwrap().multilingual);
    }
}

// --- reranking ---------------------------------------------------------------

use fastembed::{RerankInitOptions, RerankerModel, TextRerank};

pub fn supported_rerankers() -> Vec<String> {
    TextRerank::list_supported_models().into_iter().map(|m| m.model_code).collect()
}

pub fn resolve_reranker(name: &str) -> Result<RerankerModel> {
    name.trim()
        .parse::<RerankerModel>()
        .map_err(|_| anyhow!("unsupported reranker '{name}'; supported: {}", supported_rerankers().join(", ")))
}

pub type SharedReranker = Arc<Mutex<TextRerank>>;

fn reranker_fp16(model: &RerankerModel) -> VariantSource {
    let repo = match model {
        RerankerModel::BGERerankerBase => "Xenova/bge-reranker-base".to_string(),
        RerankerModel::BGERerankerV2M3 => "onnx-community/bge-reranker-v2-m3-ONNX".to_string(),
        m => TextRerank::get_model_info(m).model_code,
    };
    VariantSource { repo, files: vec![FP16_FILE.to_string()] }
}

pub fn cached_reranker(name: &str, ep: ExecutionProvider, cache_dir: &Path, fp16: bool) -> Result<SharedReranker> {
    touch();
    let model = resolve_reranker(name)?;
    let cached = |repo: &str, f: &str| download::cache(cache_dir).model(repo.to_string()).get(f).is_some();
    let (info, source) = (TextRerank::get_model_info(&model), reranker_fp16(&model));
    // As for embedding models: a search uses the FP32 files that are there
    // until the FP16 file has been downloaded by [`ensure_reranker`].
    let on_disk = source.files.iter().all(|f| cached(&source.repo, f));
    let fp32 = with_extra(&info.model_file, &info.additional_files).iter().all(|f| cached(&info.model_code, f));
    let use_fp16 = fp16 && (on_disk || !fp32);
    let key = |fp16: bool| format!("{}|{ep:?}|fp16={fp16}", name.to_ascii_lowercase());
    if use_fp16 {
        RERANKERS.map().remove(&key(false));
    }
    RERANKERS.get_or_load(key(use_fp16), || load_reranker(name, ep, cache_dir, use_fp16))
}

fn load_reranker(name: &str, ep: ExecutionProvider, cache_dir: &Path, fp16: bool) -> Result<SharedReranker> {
    let model = resolve_reranker(name)?;
    tracing::info!("loading reranker {name} (ep {ep:?}, fp16 {fp16})");
    let (eps, policy) = crate::runtime::session_plan(ep);
    let mut opts = RerankInitOptions::new(model.clone())
        .with_environment(crate::runtime::environment()?)
        .with_cache_dir(cache_dir.to_path_buf())
        .with_show_download_progress(false)
        .with_max_length(1024)
        .with_execution_providers(eps);
    if let Some(p) = policy {
        opts = opts.with_auto_device(p);
    }
    let fp16_model = if fp16 {
        match load_fp16_reranker(&model, ep, cache_dir) {
            Ok(r) => {
                tracing::info!("using FP16 variant of reranker {name}");
                Some(r)
            }
            Err(e) => {
                tracing::warn!("FP16 variant of reranker {name} unavailable ({e:#}); using FP32");
                None
            }
        }
    } else {
        None
    };
    Ok(Arc::new(Mutex::new(match fp16_model {
        Some(r) => r,
        None => TextRerank::try_new(opts).with_context(|| format!("initialising reranker {name}"))?,
    })))
}

// --- FP16 variants ------------------------------------------------------------

/// Downloads (or reuses from the model cache) a file of a Hugging Face repo.
fn hf_file(cache_dir: &Path, repo: &str, file: &str) -> Result<std::path::PathBuf> {
    if let Some(p) = download::cache(cache_dir).model(repo.to_string()).get(file) {
        return Ok(p);
    }
    download::api(cache_dir)?.model(repo.to_string()).get(file).with_context(|| format!("downloading {repo}/{file}"))
}

fn tokenizer_files(cache_dir: &Path, repo: &str) -> Result<fastembed::TokenizerFiles> {
    let read = |f: &str| -> Result<Vec<u8>> { Ok(std::fs::read(hf_file(cache_dir, repo, f)?)?) };
    Ok(fastembed::TokenizerFiles {
        tokenizer_file: read("tokenizer.json")?,
        config_file: read("config.json")?,
        special_tokens_map_file: read("special_tokens_map.json")?,
        tokenizer_config_file: read("tokenizer_config.json")?,
    })
}

const FP16_FILE: &str = "onnx/model_fp16.onnx";

/// Loads the version compiled for the GPU, if the provider can save one and it
/// works; otherwise `original`. `files` holds the graph, then its weights.
fn load_saved_or(
    model: &EmbeddingModel,
    files: &[std::path::PathBuf],
    ep: ExecutionProvider,
    cache_dir: &Path,
    max_length: usize,
    threads: Option<usize>,
    original: impl FnOnce() -> Result<TextEmbedding>,
) -> Result<TextEmbedding> {
    let Some(saved) = SavedModel::new(cache_dir, files, ep) else { return original() };
    let Some(onnx) = saved.read_or_create() else { return original() };
    match load_onnx(model, onnx, Vec::new(), ep, cache_dir, max_length, threads) {
        Ok(te) => Ok(te),
        Err(e) => {
            // If the original fails as well, the saved model is not to blame.
            let te = original()?;
            saved.reject(&format!("{e:#}"));
            Ok(te)
        }
    }
}

fn load_variant_embedder(
    model: &EmbeddingModel,
    source: &VariantSource,
    variant: ModelVariant,
    ep: ExecutionProvider,
    cache_dir: &Path,
    max_length: usize,
    threads: Option<usize>,
) -> Result<TextEmbedding> {
    let files =
        source.files.iter().map(|f| hf_file(cache_dir, &source.repo, f)).collect::<Result<Vec<_>>>()?;
    let original = || {
        let mut weights = Vec::new();
        for (name, path) in source.files.iter().zip(&files).skip(1) {
            // The graph names the file without its folder.
            weights.push((name.rsplit('/').next().unwrap_or(name).to_string(), std::fs::read(path)?));
        }
        load_onnx(model, std::fs::read(&files[0])?, weights, ep, cache_dir, max_length, threads)
    };
    // Quantized models hardly run on the GPU providers that compile.
    if variant == ModelVariant::Int8 {
        return original();
    }
    load_saved_or(model, &files, ep, cache_dir, max_length, threads, original)
}

/// A session for `onnx`, used like `model`.
fn load_onnx(
    model: &EmbeddingModel,
    onnx: Vec<u8>,
    weights: Vec<(String, Vec<u8>)>,
    ep: ExecutionProvider,
    cache_dir: &Path,
    max_length: usize,
    threads: Option<usize>,
) -> Result<TextEmbedding> {
    // The tokenizer always comes from the model's own repo.
    let info = TextEmbedding::get_model_info(model)?;
    let mut user = fastembed::UserDefinedEmbeddingModel::new(onnx, tokenizer_files(cache_dir, &info.model_code)?);
    for (name, bytes) in weights {
        user = user.with_external_initializer(name, bytes);
    }
    user.output_key = info.output_key.clone();
    if let Some(p) = TextEmbedding::get_default_pooling_method(model) {
        user = user.with_pooling(p);
    }
    let (eps, policy) = crate::runtime::session_plan(ep);
    let mut opts = fastembed::InitOptionsUserDefined::new()
        .with_environment(crate::runtime::environment()?)
        .with_max_length(max_length)
        .with_execution_providers(eps);
    if let Some(p) = policy {
        opts = opts.with_auto_device(p);
    }
    if let Some(t) = threads {
        opts = opts.with_intra_threads(t);
    }
    Ok(TextEmbedding::try_new_from_user_defined(user, opts)?)
}

fn load_fp16_reranker(model: &RerankerModel, ep: ExecutionProvider, cache_dir: &Path) -> Result<TextRerank> {
    let info = TextRerank::get_model_info(model);
    let repo = info.model_code.clone();
    let source = reranker_fp16(model);
    let onnx = hf_file(cache_dir, &source.repo, &source.files[0])?;
    let user = fastembed::UserDefinedRerankingModel::new(onnx, tokenizer_files(cache_dir, &repo)?);
    let (eps, policy) = crate::runtime::session_plan(ep);
    let mut opts = fastembed::RerankInitOptionsUserDefined::new()
        .with_environment(crate::runtime::environment()?)
        .with_max_length(1024)
        .with_execution_providers(eps);
    if let Some(p) = policy {
        opts = opts.with_auto_device(p);
    }
    Ok(TextRerank::try_new_from_user_defined(user, opts)?)
}
