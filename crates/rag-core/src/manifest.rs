//! Per-index file manifest: `relative_path -> blake3 hash` (+ size/mtime so
//! unchanged files are not re-hashed on every incremental sync).

use std::collections::BTreeMap;

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

use crate::paths::{write_atomic, Paths};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct FileEntry {
    pub hash: String,
    pub size: u64,
    /// Modification time, nanoseconds since UNIX epoch (0 if unknown).
    pub mtime_ns: u128,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Manifest {
    /// `IndexConfig::fingerprint()` the stored chunks were built with.
    pub fingerprint: String,
    pub files: BTreeMap<String, FileEntry>,
    /// Hashes of licence headers shared by many files (see `boilerplate`);
    /// detected on full rebuilds, reused by incremental syncs.
    pub boilerplate: Vec<String>,
    /// A full build started but has not finished (cancelled, failed or killed):
    /// the table only holds part of the files. The next sync resumes it.
    pub building: bool,
}

/// The small part of a manifest that status checks need.
#[derive(Debug, Clone, Default, Deserialize, PartialEq, Eq)]
#[serde(default)]
pub struct ManifestState {
    pub fingerprint: String,
    pub building: bool,
}

impl Manifest {
    pub fn load(paths: &Paths, index_id: &str) -> Result<Self> {
        let file = paths.manifest_file(index_id);
        match std::fs::read(&file) {
            Ok(b) => {
                serde_json::from_slice(&b).with_context(|| format!("parsing {}", file.display()))
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", file.display())),
        }
    }

    /// Only the stored state (status checks poll this). Cached by file
    /// size + mtime so large manifests are not re-parsed every poll.
    pub fn load_state(paths: &Paths, index_id: &str) -> ManifestState {
        use std::sync::{Mutex, OnceLock};
        type Key = (std::time::SystemTime, u64);
        static CACHE: OnceLock<Mutex<std::collections::HashMap<std::path::PathBuf, (Key, ManifestState)>>> = OnceLock::new();
        let file = paths.manifest_file(index_id);
        let Ok(meta) = std::fs::metadata(&file) else { return ManifestState::default() };
        let key = (meta.modified().unwrap_or(std::time::UNIX_EPOCH), meta.len());
        let cache = CACHE.get_or_init(Default::default);
        if let Some((k, state)) = cache.lock().unwrap().get(&file) {
            if *k == key {
                return state.clone();
            }
        }
        let state = std::fs::read(&file)
            .ok()
            .and_then(|b| serde_json::from_slice::<ManifestState>(&b).ok())
            .unwrap_or_default();
        cache.lock().unwrap().insert(file, (key, state.clone()));
        state
    }

    /// Read-only copy for searches, kept in memory until the file changes.
    pub fn load_cached(paths: &Paths, index_id: &str) -> Option<std::sync::Arc<Manifest>> {
        use std::sync::{Arc, Mutex};
        type Entry = (std::path::PathBuf, std::time::SystemTime, u64, Arc<Manifest>);
        // The last one is enough: searches go to one index at a time.
        static CACHE: Mutex<Option<Entry>> = Mutex::new(None);
        let file = paths.manifest_file(index_id);
        let meta = std::fs::metadata(&file).ok()?;
        let (mtime, len) = (meta.modified().ok()?, meta.len());
        if let Some((f, t, l, m)) = &*CACHE.lock().unwrap() {
            if (f, *t, *l) == (&file, mtime, len) {
                return Some(m.clone());
            }
        }
        let m = Arc::new(Self::load(paths, index_id).ok()?);
        *CACHE.lock().unwrap() = Some((file, mtime, len, m.clone()));
        Some(m)
    }

    /// Whether a file is still the one that was indexed.
    pub fn is_current(&self, root: &std::path::Path, rel: &str) -> bool {
        let path = root.join(rel);
        let (Some(e), Ok(meta)) = (self.files.get(rel), std::fs::metadata(&path)) else { return false };
        let mtime = meta.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map_or(0, |d| d.as_nanos());
        e.size == meta.len()
            && ((mtime != 0 && e.mtime_ns == mtime) || crate::walker::hash_file(&path).is_ok_and(|h| h == e.hash))
    }

    pub fn save(&self, paths: &Paths, index_id: &str) -> Result<()> {
        write_atomic(&paths.manifest_file(index_id), &serde_json::to_vec(self)?)
    }

    pub fn delete(paths: &Paths, index_id: &str) -> Result<()> {
        match std::fs::remove_file(paths.manifest_file(index_id)) {
            Err(e) if e.kind() != std::io::ErrorKind::NotFound => Err(e.into()),
            _ => Ok(()),
        }
    }
}

/// Result of comparing the current file set with the manifest.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct Diff {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub removed: Vec<String>,
    pub unchanged: usize,
}

impl Diff {
    pub fn is_empty(&self) -> bool {
        self.added.is_empty() && self.modified.is_empty() && self.removed.is_empty()
    }
    /// Paths that need (re-)chunking.
    pub fn changed(&self) -> impl Iterator<Item = &String> {
        self.added.iter().chain(self.modified.iter())
    }
}

pub fn diff(old: &BTreeMap<String, FileEntry>, new: &BTreeMap<String, FileEntry>) -> Diff {
    let mut d = Diff::default();
    for (path, entry) in new {
        match old.get(path) {
            None => d.added.push(path.clone()),
            Some(o) if o.hash != entry.hash => d.modified.push(path.clone()),
            Some(_) => d.unchanged += 1,
        }
    }
    for path in old.keys() {
        if !new.contains_key(path) {
            d.removed.push(path.clone());
        }
    }
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    fn e(h: &str) -> FileEntry {
        FileEntry { hash: h.into(), size: 1, mtime_ns: 0 }
    }

    #[test]
    fn diff_detects_changes() {
        let old: BTreeMap<_, _> =
            [("a".to_string(), e("1")), ("b".into(), e("2")), ("c".into(), e("3"))].into();
        let new: BTreeMap<_, _> =
            [("a".to_string(), e("1")), ("b".into(), e("X")), ("d".into(), e("4"))].into();
        let d = diff(&old, &new);
        assert_eq!(d.added, vec!["d"]);
        assert_eq!(d.modified, vec!["b"]);
        assert_eq!(d.removed, vec!["c"]);
        assert_eq!(d.unchanged, 1);
    }
}
