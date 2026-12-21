//! On-disk layout of the application data directory.
//!
//! ```text
//! <root>/config.json
//! <root>/manifests/<index_id>.json
//! <root>/locks/<index_id>.lock
//! <root>/lancedb/idx_<index_id>.lance
//! <root>/models/            (FastEmbed ONNX cache)
//! ```
//!
//! `<root>` is `%APPDATA%\local-code-rag` on Windows, `~/.local/share/local-code-rag`
//! on Linux and `~/Library/Application Support/local-code-rag` on macOS. It can be
//! overridden with the `LOCAL_CODE_RAG_HOME` environment variable.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};

pub const APP_DIR_NAME: &str = "local-code-rag";
pub const HOME_ENV: &str = "LOCAL_CODE_RAG_HOME";

#[derive(Debug, Clone)]
pub struct Paths {
    root: PathBuf,
}

impl Paths {
    /// Resolve the default data root (env override, then OS data dir).
    pub fn resolve() -> Result<Self> {
        if let Some(p) = std::env::var_os(HOME_ENV).filter(|p| !p.is_empty()) {
            return Self::at(PathBuf::from(p));
        }
        let base = dirs::data_dir().context("could not determine the OS data directory")?;
        Self::at(base.join(APP_DIR_NAME))
    }

    /// Use an explicit root directory (created if missing).
    pub fn at(root: impl Into<PathBuf>) -> Result<Self> {
        let root = root.into();
        for sub in ["manifests", "locks", "lancedb", "models"] {
            std::fs::create_dir_all(root.join(sub))
                .with_context(|| format!("creating {}", root.join(sub).display()))?;
        }
        Ok(Self { root })
    }

    pub fn root(&self) -> &Path {
        &self.root
    }
    pub fn config_file(&self) -> PathBuf {
        self.root.join("config.json")
    }
    pub fn manifest_file(&self, index_id: &str) -> PathBuf {
        self.root.join("manifests").join(format!("{index_id}.json"))
    }
    /// Lock of one index. An index may be called `config`; its lock must not be
    /// the config file's (ids cannot contain a dot, so this name is free).
    pub fn lock_file(&self, index_id: &str) -> PathBuf {
        let name = if index_id.eq_ignore_ascii_case("config") { "index.config" } else { index_id };
        self.root.join("locks").join(format!("{name}.lock"))
    }
    /// Lock guarding `config.json`.
    pub fn config_lock(&self) -> PathBuf {
        self.root.join("locks").join("config.lock")
    }
    pub fn lancedb_dir(&self) -> PathBuf {
        self.root.join("lancedb")
    }
    pub fn models_dir(&self) -> PathBuf {
        self.root.join("models")
    }
}

/// Write a file atomically (write to a sibling temp file, then rename over).
/// The data is flushed to disk first: after a power loss a renamed but
/// unwritten file would be empty.
pub(crate) fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let tmp = path.with_extension("tmp");
    std::fs::File::create(&tmp)
        .and_then(|mut f| {
            f.write_all(bytes)?;
            f.sync_all()
        })
        .with_context(|| format!("writing {}", tmp.display()))?;
    std::fs::rename(&tmp, path).with_context(|| format!("replacing {}", path.display()))?;
    Ok(())
}
