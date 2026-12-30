//! Gitignore-aware file walking + blake3 hashing.

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::UNIX_EPOCH;

use anyhow::{bail, Result};
use ignore::WalkBuilder;

use crate::config::IndexConfig;
use crate::manifest::FileEntry;

#[derive(Debug, Clone)]
pub struct WalkedFile {
    /// Forward-slash relative path (stable across OSes; used as the DB key).
    pub rel_path: String,
    pub abs_path: PathBuf,
    pub size: u64,
    pub mtime_ns: u128,
}

/// List every file under `root_path` that matches the index filters.
pub fn walk(cfg: &IndexConfig, cancel: &AtomicBool) -> Result<Vec<WalkedFile>> {
    let root = PathBuf::from(&cfg.root_path);
    if !root.is_dir() {
        bail!("root_path '{}' is not a directory", cfg.root_path);
    }
    let ignore_dirs: HashSet<String> =
        cfg.ignore_dirs.iter().map(|d| d.to_ascii_lowercase()).collect();
    let exts: HashSet<String> =
        cfg.allowed_extensions.iter().map(|e| e.trim_start_matches('.').to_ascii_lowercase()).collect();
    let include = IncludeFilter::new(&cfg.include_dirs);
    let include_dirs = include.clone();
    let root_for_filter = root.clone();

    let walker = WalkBuilder::new(&root)
        .hidden(true)
        .git_ignore(true)
        .git_global(false)
        .git_exclude(true)
        .require_git(false)
        .follow_links(false)
        .filter_entry(move |e| {
            let is_dir = e.file_type().is_some_and(|t| t.is_dir());
            if !is_dir || e.depth() == 0 {
                return true;
            }
            let name = e.file_name().to_string_lossy().to_ascii_lowercase();
            if ignore_dirs.contains(&name) {
                return false;
            }
            // Skip whole subtrees that can't contain an included folder.
            include_dirs.is_empty() || include_dirs.may_contain(&rel_path(&root_for_filter, e.path()))
        })
        .build();

    let mut out = Vec::new();
    for entry in walker {
        if cancel.load(Ordering::Relaxed) {
            bail!(crate::Cancelled);
        }
        let entry = match entry {
            Ok(e) => e,
            Err(err) => {
                tracing::warn!("walk error: {err}");
                continue;
            }
        };
        if !entry.file_type().is_some_and(|t| t.is_file()) {
            continue;
        }
        let path = entry.path();
        // Lock files of documents that are open in Office.
        if entry.file_name().to_string_lossy().starts_with("~$") {
            continue;
        }
        let ext_ok = path
            .extension()
            .map(|x| exts.contains(&x.to_string_lossy().to_ascii_lowercase()))
            .unwrap_or(false);
        if !ext_ok {
            continue;
        }
        let rel = rel_path(&root, path);
        if !include.is_empty() && !include.includes(&rel) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        let max = if cfg.format(&rel).is_document() {
            cfg.max_file_bytes.max(crate::extract::MAX_DOCUMENT_BYTES)
        } else {
            cfg.max_file_bytes
        };
        if meta.len() > max || meta.len() == 0 {
            continue;
        }
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        out.push(WalkedFile {
            rel_path: rel,
            abs_path: path.to_path_buf(),
            size: meta.len(),
            mtime_ns,
        });
    }
    out.sort_by(|a, b| a.rel_path.cmp(&b.rel_path));
    Ok(out)
}

/// What an index would contain, shown while its settings are edited.
#[derive(Debug, Clone, Default, serde::Serialize)]
pub struct Preview {
    pub files: usize,
    pub bytes: u64,
    /// Folders with the most matching files, largest first.
    pub folders: Vec<PreviewFolder>,
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct PreviewFolder {
    /// Relative to the root; `.` = files directly in it.
    pub path: String,
    pub files: usize,
    pub bytes: u64,
}

const PREVIEW_FOLDERS: usize = 6;

/// Count the files an index with these settings would contain (nothing is read).
pub fn preview(cfg: &IndexConfig, cancel: &AtomicBool) -> Result<Preview> {
    let files = walk(cfg, cancel)?;
    // Group below the folders all files share (`Engine/Source`), so the list says something.
    let mut depth = 1;
    let mut groups: BTreeMap<String, (usize, u64)>;
    loop {
        groups = BTreeMap::new();
        for f in &files {
            let dir = f.rel_path.rsplit_once('/').map_or("", |(d, _)| d);
            let key = dir.split('/').take(depth).collect::<Vec<_>>().join("/");
            let g = groups.entry(key).or_default();
            g.0 += 1;
            g.1 += f.size;
        }
        // One group that did not get deeper: all files are in one folder.
        let deeper = groups.len() == 1 && groups.keys().all(|k| !k.is_empty() && k.split('/').count() == depth);
        if !deeper || depth >= 12 {
            break;
        }
        depth += 1;
    }
    let mut folders: Vec<PreviewFolder> = groups
        .into_iter()
        .map(|(p, (files, bytes))| PreviewFolder { path: if p.is_empty() { ".".into() } else { p }, files, bytes })
        .collect();
    folders.sort_by(|a, b| b.files.cmp(&a.files).then_with(|| a.path.cmp(&b.path)));
    folders.truncate(PREVIEW_FOLDERS);
    Ok(Preview { files: files.len(), bytes: files.iter().map(|f| f.size).sum(), folders })
}

/// Include folders: paths relative to the root, `/`-separated, case-insensitive;
/// `*` / `?` match within one folder name, `**` matches any number of folders.
/// A matching folder includes everything below it.
#[derive(Clone, Default)]
struct IncludeFilter {
    patterns: Vec<Vec<String>>,
}

impl IncludeFilter {
    fn new(dirs: &[String]) -> Self {
        Self {
            patterns: dirs
                .iter()
                .map(|d| d.to_ascii_lowercase().split('/').filter(|s| !s.is_empty()).map(String::from).collect())
                .filter(|p: &Vec<String>| !p.is_empty())
                .collect(),
        }
    }

    fn is_empty(&self) -> bool {
        self.patterns.is_empty()
    }

    /// `rel` (file or folder) lies in an included folder.
    fn includes(&self, rel: &str) -> bool {
        let segs: Vec<String> = rel.to_ascii_lowercase().split('/').map(String::from).collect();
        let segs: Vec<&str> = segs.iter().map(|s| s.as_str()).collect();
        (1..=segs.len()).any(|k| self.patterns.iter().any(|p| seg_match(p, &segs[..k], false)))
    }

    /// Folder `rel` is included, or an included folder may lie below it.
    fn may_contain(&self, rel: &str) -> bool {
        let segs: Vec<String> = rel.to_ascii_lowercase().split('/').map(String::from).collect();
        let segs: Vec<&str> = segs.iter().map(|s| s.as_str()).collect();
        self.includes(rel) || self.patterns.iter().any(|p| seg_match(p, &segs, true))
    }
}

/// Match path segments against pattern segments. With `prefix`, a path that
/// runs out while pattern segments remain still matches (a possible ancestor).
fn seg_match(pat: &[String], path: &[&str], prefix: bool) -> bool {
    match (pat.first(), path.first()) {
        (None, None) => true,
        (None, Some(_)) => false,
        (Some(_), None) => prefix || pat.iter().all(|p| p == "**"),
        (Some(p), Some(_)) if p == "**" => seg_match(&pat[1..], path, prefix) || seg_match(pat, &path[1..], prefix),
        (Some(p), Some(s)) => wildcard(p, s) && seg_match(&pat[1..], &path[1..], prefix),
    }
}

/// `*` and `?` within one name.
fn wildcard(p: &str, s: &str) -> bool {
    let (p, s): (Vec<char>, Vec<char>) = (p.chars().collect(), s.chars().collect());
    let (mut pi, mut si, mut star, mut mark) = (0usize, 0usize, None::<usize>, 0usize);
    while si < s.len() {
        if pi < p.len() && (p[pi] == '?' || p[pi] == s[si]) {
            pi += 1;
            si += 1;
        } else if pi < p.len() && p[pi] == '*' {
            star = Some(pi);
            mark = si;
            pi += 1;
        } else if let Some(st) = star {
            pi = st + 1;
            mark += 1;
            si = mark;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == '*' {
        pi += 1;
    }
    pi == p.len()
}

fn rel_path(root: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(root).unwrap_or(path);
    rel.components()
        .map(|c| c.as_os_str().to_string_lossy())
        .collect::<Vec<_>>()
        .join("/")
}

pub fn hash_bytes(bytes: &[u8]) -> String {
    blake3::hash(bytes).to_hex().to_string()
}

pub fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut hasher = blake3::Hasher::new();
    hasher.update_mmap(path)?;
    Ok(hasher.finalize().to_hex().to_string())
}

/// Build the new manifest file map, reusing hashes for files whose size and
/// mtime are unchanged. Hashing runs on all CPU cores; `on_file` receives the
/// running count (from worker threads).
pub fn hash_all(
    files: &[WalkedFile],
    previous: &BTreeMap<String, FileEntry>,
    cancel: &AtomicBool,
    on_file: impl Fn(usize) + Sync,
) -> Result<BTreeMap<String, FileEntry>> {
    use rayon::prelude::*;
    let done = std::sync::atomic::AtomicUsize::new(0);
    let entries: Vec<Option<(String, FileEntry)>> = files
        .par_iter()
        // Small shares: a started share can't be split among idle cores.
        .with_max_len(16)
        .map(|f| {
            if cancel.load(Ordering::Relaxed) {
                return None;
            }
            let reuse = previous
                .get(&f.rel_path)
                .filter(|p| p.size == f.size && p.mtime_ns == f.mtime_ns && f.mtime_ns != 0);
            let hash = match reuse {
                Some(p) => p.hash.clone(),
                None => match hash_file(&f.abs_path) {
                    Ok(h) => h,
                    Err(e) => {
                        tracing::warn!("cannot hash {}: {e}", f.abs_path.display());
                        // Locked by another program: keep what is indexed (not
                        // "deleted"); the next sync looks at it again.
                        return previous.get(&f.rel_path).map(|p| (f.rel_path.clone(), p.clone()));
                    }
                },
            };
            let n = done.fetch_add(1, Ordering::Relaxed) + 1;
            if n % 256 == 0 {
                on_file(n);
            }
            Some((f.rel_path.clone(), FileEntry { hash, size: f.size, mtime_ns: f.mtime_ns }))
        })
        .collect();
    if cancel.load(Ordering::Relaxed) {
        bail!(crate::Cancelled);
    }
    on_file(files.len());
    Ok(entries.into_iter().flatten().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_respects_filters() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        std::fs::create_dir_all(r.join("Source/Private")).unwrap();
        std::fs::create_dir_all(r.join("Intermediate")).unwrap();
        std::fs::create_dir_all(r.join("Source/Linux")).unwrap();
        std::fs::write(r.join("Source/Private/A.cpp"), "int a;").unwrap();
        std::fs::write(r.join("Source/Private/A.H"), "int a;").unwrap();
        std::fs::write(r.join("Source/readme.md"), "x").unwrap();
        std::fs::write(r.join("Intermediate/Gen.cpp"), "int g;").unwrap();
        std::fs::write(r.join("Source/Linux/L.cpp"), "int l;").unwrap();
        std::fs::write(r.join(".gitignore"), "ignored.cpp\n").unwrap();
        std::fs::write(r.join("ignored.cpp"), "int i;").unwrap();

        let cfg = IndexConfig {
            root_path: r.to_string_lossy().into(),
            allowed_extensions: vec![".cpp".into(), ".h".into()],
            ignore_dirs: vec!["Intermediate".into(), "linux".into()],
            ..Default::default()
        };
        let files = walk(&cfg, &AtomicBool::new(false)).unwrap();
        let names: Vec<_> = files.iter().map(|f| f.rel_path.as_str()).collect();
        assert_eq!(names, vec!["Source/Private/A.H", "Source/Private/A.cpp"]);
    }

    #[test]
    fn include_dirs_limit_the_walk() {
        let dir = tempfile::tempdir().unwrap();
        let r = dir.path();
        for p in [
            "Source/Runtime/Engine/Private/A.cpp",
            "Source/Editor/UnrealEd/B.cpp",
            "Source/Programs/Tool/C.cpp",
            "Source/ThirdParty/Lib/D.cpp",
            "Plugins/Runtime/Foo/Source/Foo/E.cpp",
            "Plugins/Runtime/Foo/Content/F.cpp",
            "Plugins/Bar/Source/Bar/Linux/G.cpp",
            "Shaders/Private/H.usf",
        ] {
            let f = r.join(p);
            std::fs::create_dir_all(f.parent().unwrap()).unwrap();
            std::fs::write(f, "x").unwrap();
        }
        let cfg = IndexConfig {
            root_path: r.to_string_lossy().into(),
            allowed_extensions: vec![".cpp".into(), ".usf".into()],
            include_dirs: vec!["source/runtime".into(), "Source/Editor".into(), "Plugins/**/Source".into(), "Shaders".into()],
            ignore_dirs: vec!["Linux".into()],
            ..Default::default()
        };
        let files = walk(&cfg, &AtomicBool::new(false)).unwrap();
        let names: Vec<_> = files.iter().map(|f| f.rel_path.as_str()).collect();
        assert_eq!(
            names,
            vec![
                "Plugins/Runtime/Foo/Source/Foo/E.cpp",
                "Shaders/Private/H.usf",
                "Source/Editor/UnrealEd/B.cpp",
                "Source/Runtime/Engine/Private/A.cpp",
            ]
        );
    }

    #[test]
    fn include_filter_matching() {
        let f = IncludeFilter::new(&["Plugins/*/Source".into(), "Source/Run*".into()]);
        assert!(f.includes("plugins/Foo/Source/X.cpp"));
        assert!(!f.includes("Plugins/A/B/Source/X.cpp"));
        assert!(f.may_contain("Plugins"));
        assert!(f.may_contain("Plugins/Foo"));
        assert!(!f.may_contain("Content"));
        assert!(f.includes("Source/Runtime/A.h"));
        assert!(!f.may_contain("Source/Editor"));
    }
}
