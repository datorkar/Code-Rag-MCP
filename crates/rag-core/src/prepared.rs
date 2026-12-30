//! Models as compiled for the GPU, saved to disk.
//!
//! NVIDIA's provider builds an engine from the ONNX graph on every load, which
//! takes seconds. ONNX Runtime can save the result ("EPContext" model), so only
//! the first load after a download or a provider update has to build it.
//!
//! A saved model is an optimisation only: whatever goes wrong with it, the
//! caller loads the original instead.

use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime};

use anyhow::{bail, Context, Result};
use ort::compiler::ModelCompiler;
use ort::session::Session;

use crate::config::ExecutionProvider;

/// Set to `0` to always load the original model.
const ENV: &str = "ALL_INDEX_SAVED_MODELS";
/// A saved model is one protobuf message, which can't exceed 2 GB.
const MAX_BYTES: u64 = 1_900_000_000;
/// How long to load the original after a failure. It can be temporary (GPU
/// memory full), but trying costs seconds.
const RETRY_AFTER: Duration = Duration::from_secs(24 * 3600);
/// Unfinished files older than this were left by a program that was closed.
const STALE: Duration = Duration::from_secs(3600);

/// Two copies of a model loading at once compile it once.
static COMPILING: Mutex<()> = Mutex::new(());

/// Where the compiled form of one model file is kept.
pub(crate) struct SavedModel {
    /// The original graph; external weights lie next to it.
    source: PathBuf,
    /// Holds this model only.
    dir: PathBuf,
    /// Changes with everything the compiled form depends on.
    key: String,
    ep: ExecutionProvider,
    /// The provider must have compiled (part of) the model. Off in tests,
    /// which run on the CPU.
    must_compile: bool,
}

impl SavedModel {
    /// `None` if saving brings nothing for this device or can't work for this
    /// model. `files` holds the graph, then its external weights.
    pub fn new(cache_dir: &Path, files: &[PathBuf], ep: ExecutionProvider) -> Option<Self> {
        if std::env::var(ENV).is_ok_and(|v| v == "0") {
            return None;
        }
        Self::with_provider(cache_dir, files, ep, &crate::runtime::compiling_provider(ep)?, true)
    }

    fn with_provider(
        cache_dir: &Path,
        files: &[PathBuf],
        ep: ExecutionProvider,
        provider: &str,
        must_compile: bool,
    ) -> Option<Self> {
        let source = files.first()?.clone();
        let mut hash = blake3::Hasher::new();
        let mut add = |part: &str| {
            hash.update(&(part.len() as u64).to_le_bytes());
            hash.update(part.as_bytes());
        };
        add(ort::info());
        add(provider);
        let mut total = 0;
        for f in files {
            // The path holds the revision of the downloaded model.
            let size = std::fs::metadata(f).ok()?.len();
            add(&f.to_string_lossy());
            add(&size.to_string());
            total += size;
        }
        if total > MAX_BYTES {
            return None;
        }
        let name = blake3::hash(source.to_string_lossy().as_bytes()).to_hex();
        Some(Self {
            source,
            dir: cache_dir.join("prepared").join(&name[..16]),
            key: hash.finalize().to_hex()[..16].to_string(),
            ep,
            must_compile,
        })
    }

    /// On the CPU, where nothing is really compiled.
    #[cfg(test)]
    pub fn for_test(cache_dir: &Path, file: &Path, ep: ExecutionProvider) -> Self {
        Self::with_provider(cache_dir, &[file.to_path_buf()], ep, "test", false).unwrap()
    }

    fn file(&self) -> PathBuf {
        self.dir.join(format!("{}.onnx", self.key))
    }

    fn failed_marker(&self) -> PathBuf {
        self.dir.join(format!("{}.failed", self.key))
    }

    /// The compiled model; compiles and saves it if that hasn't been done yet.
    pub fn read_or_create(&self) -> Option<Vec<u8>> {
        let _one = COMPILING.lock().unwrap_or_else(|e| e.into_inner());
        if older_than(&self.failed_marker(), RETRY_AFTER) == Some(false) {
            return None;
        }
        if let Ok(bytes) = std::fs::read(self.file()) {
            tracing::info!("using the saved GPU version of {}", self.source.display());
            return Some(bytes);
        }
        let started = std::time::Instant::now();
        let bytes = match self.compile() {
            Ok(b) => b,
            Err(e) => {
                self.reject(&format!("{e:#}"));
                return None;
            }
        };
        tracing::info!("prepared {} for the GPU in {:.1?}", self.source.display(), started.elapsed());
        // It works without the file, just not faster next time.
        if let Err(e) = self.save(&bytes) {
            tracing::warn!("could not save the GPU version of {}: {e:#}", self.source.display());
        }
        Some(bytes)
    }

    /// Don't use the compiled model for a while.
    pub fn reject(&self, why: &str) {
        tracing::warn!("not using a saved GPU version of {}: {why}", self.source.display());
        let _ = std::fs::remove_file(self.file());
        let _ = std::fs::create_dir_all(&self.dir);
        let _ = std::fs::write(self.failed_marker(), why);
    }

    fn compile(&self) -> Result<Vec<u8>> {
        let (eps, policy) = crate::runtime::session_plan(self.ep);
        let mut options = Session::builder(&crate::runtime::environment()?)?
            .with_execution_providers(eps)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        if let Some(p) = policy {
            options = options.with_auto_device(p).map_err(|e| anyhow::anyhow!("{e}"))?;
        }
        let compiled = ModelCompiler::new(options)?
            .with_embed_ep_context()?
            .with_model_from_file(&self.source)?
            .compile_to_buffer()
            .context("compiling")?;
        if self.must_compile && memchr::memmem::find(&compiled, b"EPContext").is_none() {
            bail!("the GPU provider can't save this model");
        }
        Ok(compiled.to_vec())
    }

    /// Other processes only ever see the complete file.
    fn save(&self, bytes: &[u8]) -> Result<()> {
        std::fs::create_dir_all(&self.dir)?;
        let tmp = self.dir.join(format!("{}.{}.tmp", self.key, std::process::id()));
        let write = || -> Result<()> {
            let mut f = std::fs::File::create(&tmp)?;
            std::io::Write::write_all(&mut f, bytes)?;
            f.sync_all()?;
            drop(f);
            Ok(std::fs::rename(&tmp, self.file())?)
        };
        let result = write();
        if result.is_err() {
            let _ = std::fs::remove_file(&tmp);
        }
        self.remove_outdated();
        result
    }

    /// Versions for an older provider or runtime, and unfinished files.
    fn remove_outdated(&self) {
        for entry in std::fs::read_dir(&self.dir).into_iter().flatten().flatten() {
            let path = entry.path();
            let unfinished = path.extension().is_some_and(|e| e == "tmp");
            let current = entry.file_name().to_string_lossy().starts_with(&self.key);
            let remove = if unfinished { older_than(&path, STALE) == Some(true) } else { !current };
            // The marker of an earlier failure is obsolete now, too.
            if remove || path == self.failed_marker() {
                let _ = std::fs::remove_file(path);
            }
        }
    }
}

/// `None` if there is no such file.
fn older_than(path: &Path, age: Duration) -> Option<bool> {
    let modified = std::fs::metadata(path).ok()?.modified().ok()?;
    Some(SystemTime::now().duration_since(modified).unwrap_or_default() > age)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `y = Relu(x)` over a float tensor of shape [4].
    fn relu() -> Vec<u8> {
        fn field(n: u8, payload: &[u8]) -> Vec<u8> {
            [&[(n << 3) | 2, payload.len() as u8], payload].concat()
        }
        let value = |name: &str| {
            let shape = field(2, &field(1, &[0x08, 4]));
            let tensor = field(1, &[&[0x08, 1][..], &shape].concat());
            [field(1, name.as_bytes()), field(2, &tensor)].concat()
        };
        let node = [field(1, b"x"), field(2, b"y"), field(3, b"relu"), field(4, b"Relu")].concat();
        let graph = [field(1, &node), field(2, b"g"), field(11, &value("x")), field(12, &value("y"))].concat();
        [vec![0x08, 0x08], field(7, &graph), field(8, &[0x10, 0x11])].concat()
    }

    fn setup(must_compile: bool) -> (tempfile::TempDir, impl Fn(&str) -> SavedModel) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.onnx");
        std::fs::write(&model, relu()).unwrap();
        let root = dir.path().to_path_buf();
        (dir, move |p: &str| {
            SavedModel::with_provider(&root, &[model.clone()], ExecutionProvider::Cpu, p, must_compile).unwrap()
        })
    }

    fn files(s: &SavedModel) -> Vec<String> {
        let mut v: Vec<_> =
            std::fs::read_dir(&s.dir).unwrap().map(|e| e.unwrap().file_name().into_string().unwrap()).collect();
        v.sort();
        v
    }

    #[test]
    fn compiles_once_and_replaces_outdated_versions() {
        let (_dir, saved) = setup(false);
        let v1 = saved("v1");
        let bytes = v1.read_or_create().expect("compiles");
        Session::builder(&crate::runtime::environment().unwrap())
            .unwrap()
            .commit_from_memory(&bytes)
            .expect("the result is a model");
        assert_eq!(files(&v1), [format!("{}.onnx", v1.key)]);

        // The second time it comes from the file.
        std::fs::write(v1.file(), b"from disk").unwrap();
        assert_eq!(saved("v1").read_or_create().unwrap(), b"from disk");

        // Another provider version needs its own.
        let v2 = saved("v2");
        assert_eq!(v2.read_or_create().unwrap(), bytes);
        assert_eq!(files(&v2), [format!("{}.onnx", v2.key)]);
    }

    #[test]
    fn failures_are_not_repeated() {
        // The CPU has nothing to compile.
        let (_dir, saved) = setup(true);
        let s = saved("v1");
        assert!(s.read_or_create().is_none());
        assert_eq!(files(&s), [format!("{}.failed", s.key)]);
        std::fs::write(s.file(), b"ignored while the failure is recent").unwrap();
        assert!(s.read_or_create().is_none());

        // A saved model that turns out not to load is dropped.
        s.reject("test");
        assert_eq!(files(&s), [format!("{}.failed", s.key)]);
    }
}
