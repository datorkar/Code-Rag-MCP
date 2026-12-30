//! End-to-end: index a tiny tree with a small model, search, then sync changes.
//! Downloads `bge-small-en-v1.5` (~130 MB) on first run, hence `#[ignore]`.

use std::sync::{Arc, Mutex};

use rag_core::{Engine, IndexConfig, Paths, Phase, SyncOptions};

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn index_search_and_incremental_sync() {
    let data = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let engine = Engine::with_paths(Paths::at(data.path()).unwrap());
    #[cfg(unix)]
    if let Ok(m) = std::env::var("RAG_TEST_MODELS") {
        // Reuse a model cache across test runs.
        std::fs::remove_dir_all(engine.paths.models_dir()).ok();
        std::os::unix::fs::symlink(m, engine.paths.models_dir()).unwrap();
    }

    let s = src.path();
    std::fs::create_dir_all(s.join("Source/Player")).unwrap();
    std::fs::create_dir_all(s.join("Intermediate")).unwrap();
    std::fs::write(
        s.join("Source/Player/HealthComponent.cpp"),
        "#include \"HealthComponent.h\"\n\nvoid UHealthComponent::ApplyDamage(float Amount)\n{\n    Health = FMath::Max(0.f, Health - Amount);\n    if (Health <= 0.f) { OnDeath.Broadcast(); }\n}\n\nvoid UHealthComponent::Heal(float Amount)\n{\n    Health = FMath::Min(MaxHealth, Health + Amount);\n}\n",
    )
    .unwrap();
    std::fs::write(
        s.join("Source/Player/Inventory.cpp"),
        "void UInventory::AddItem(const FItem& Item)\n{\n    Items.Add(Item);\n    OnInventoryChanged.Broadcast();\n}\n",
    )
    .unwrap();
    std::fs::write(s.join("Intermediate/Gen.cpp"), "void Generated() {}\n").unwrap();

    engine
        .save_index(
            IndexConfig {
                id: "test".into(),
                name: "Test".into(),
                root_path: s.to_string_lossy().into(),
                embed_model: "BAAI/bge-small-en-v1.5".into(),
                allowed_extensions: vec![".cpp".into(), ".h".into()],
                ignore_dirs: vec!["Intermediate".into()],
                chunk_size: 400,
                chunk_overlap: 40,
                auto_update_cooldown_hours: 0.0,
                ..Default::default()
            },
            None,
        )
        .unwrap();

    // Exercise concurrent embedding sessions (default on GPU) and small batches.
    engine.update_settings(|c| { c.embed_workers = 2; c.embed_token_budget = 600; }).unwrap();
    let phases = Arc::new(Mutex::new(Vec::new()));
    let ph = phases.clone();
    let r = engine
        .sync(
            "test",
            SyncOptions {
                progress: Some(Arc::new(move |p| ph.lock().unwrap().push(p.phase))),
                ..Default::default()
            },
        )
        .await
        .unwrap();
    assert_eq!(r.files_added, 2);
    assert!(r.total_chunks >= 2);
    assert!(r.timings.embed > 0.0 && r.timings.scan > 0.0, "{:?}", r.timings);
    assert!(phases.lock().unwrap().contains(&Phase::Embedding));

    let out = engine.search("test", "take damage and die", 3, false).await.unwrap();
    assert_eq!(out.hits[0].path, "Source/Player/HealthComponent.cpp", "{:#?}", out.hits);
    assert!(out.hits[0].start_line >= 1);
    assert!(out.notes.iter().all(|n| !n.contains("reranker")), "{:?}", out.notes);

    // No changes -> nothing embedded.
    let r = engine.sync("test", SyncOptions::default()).await.unwrap();
    assert_eq!(r.chunks_embedded, 0);

    // Modify + delete; a search starts a background sync that picks it up (cooldown 0).
    std::fs::remove_file(s.join("Source/Player/Inventory.cpp")).unwrap();
    std::fs::write(
        s.join("Source/Player/HealthComponent.cpp"),
        "void UHealthComponent::Regenerate(float DeltaTime)\n{\n    Health += RegenRate * DeltaTime;\n}\n",
    )
    .unwrap();
    let out = engine.search("test", "health regeneration over time", 5, true).await.unwrap();
    assert!(out.auto_sync.is_none(), "answered from the index as it was");
    assert!(out.hits.iter().all(|h| h.outdated), "changed / deleted files are flagged: {:?}", out.hits);
    engine.wait_for_auto_sync("test").await;
    let out = engine.search("test", "health regeneration over time", 5, true).await.unwrap();
    let r = out.auto_sync.expect("auto sync ran");
    assert_eq!((r.files_modified, r.files_removed), (1, 1));
    assert!(out.hits.iter().all(|h| h.path != "Source/Player/Inventory.cpp"));
    assert!(out.hits[0].text.contains("Regenerate"));

    let cfg = engine.config().unwrap();
    assert_eq!(cfg.index("test").unwrap().chunk_count as usize, r.total_chunks);
    assert!(cfg.reranker_model.is_some(), "reranker on by default");

    // Capped auto-sync: over the limit -> no sync, a note, stale-but-valid results.
    engine.wait_for_auto_sync("test").await;
    engine.update_settings(|c| c.auto_sync_max_files = 0).unwrap();
    std::fs::write(s.join("Source/Player/New.cpp"), "void UNew::Spawn() {}\n").unwrap();
    engine.search("test", "regenerate health", 5, true).await.unwrap();
    engine.wait_for_auto_sync("test").await;
    let t = std::time::Instant::now();
    let out = engine.search("test", "regenerate health", 5, true).await.unwrap();
    assert!(t.elapsed().as_secs() < 3, "no waiting for a sync that is backed off");
    assert!(out.auto_sync.is_none());
    assert!(out.notes.iter().any(|n| n.contains("not auto-updated")), "{:?}", out.notes);
    assert!(!out.hits.is_empty());

    // Trimming: long chunk -> window around the matching line.
    engine.update_settings(|c| c.snippet_max_lines = 5).unwrap();
    let mut long = String::new();
    for i in 0..60 {
        long.push_str(&format!("    int Unrelated{i} = {i};\n"));
    }
    long.push_str("    float StaminaDrainPerSecond = 12.f;\n");
    std::fs::write(s.join("Source/Player/Stamina.cpp"), format!("void UStamina::Init()\n{{\n{long}}}\n")).unwrap();
    let first = engine.sync("test", SyncOptions::default()).await.unwrap();
    assert!(first.chunks_embedded >= 3, "Stamina.cpp spans several chunks: {first:?}");

    // Edit one line at the end of the long file: only the affected chunk(s)
    // are re-embedded, the rest reuse their cached vectors.
    let long2 = long.replace("    float StaminaDrainPerSecond = 12.f;\n", "    float StaminaDrainPerSecond = 15.f; // tuned\n");
    std::fs::write(s.join("Source/Player/Stamina.cpp"), format!("void UStamina::Init()\n{{\n{long2}}}\n")).unwrap();
    let r = engine.sync("test", SyncOptions::default()).await.unwrap();
    assert_eq!(r.files_modified, 1);
    assert!(r.chunks_reused > 0, "unchanged chunks reused: {r:?}");
    assert!(r.chunks_embedded < first.chunks_embedded, "fewer chunks embedded: {r:?}");
    let out = engine.search("test", "StaminaDrainPerSecond tuned", 1, false).await.unwrap();
    assert!(out.hits[0].text.contains("15.f"), "search sees the edit: {}", out.hits[0].text);

    let out = engine.search("test", "StaminaDrainPerSecond", 1, false).await.unwrap();
    let h = &out.hits[0];
    assert_eq!(h.path, "Source/Player/Stamina.cpp");
    assert!(h.text.lines().count() <= 5, "{}", h.text);
    assert!(h.text.contains("StaminaDrainPerSecond"));

    engine.delete_index("test").await.unwrap();
    assert!(engine.config().unwrap().indexes.is_empty());
}

/// FP16 model variant loads and produces the same embeddings as FP32.
#[test]
#[ignore]
fn fp16_variant_matches_fp32() {
    use rag_core::embedder::Embedder;
    use rag_core::ExecutionProvider;
    let cache = std::env::var("RAG_TEST_MODELS").map(std::path::PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let texts = vec![
        "void UHealthComponent::ApplyDamage(float Amount) { Health -= Amount; }".to_string(),
        "fn chunk_text(rel_path: &str, text: &str) -> Vec<Chunk> { todo!() }".to_string(),
    ];
    use rag_core::ModelVariant;
    let mut a = Embedder::load_with("BAAI/bge-small-en-v1.5", ExecutionProvider::Auto, &cache, 256, ModelVariant::Fp32, None).unwrap();
    let mut b = Embedder::load_with("BAAI/bge-small-en-v1.5", ExecutionProvider::Auto, &cache, 256, ModelVariant::Fp16, None).unwrap();
    assert!(a.variant == ModelVariant::Fp32 && b.variant == ModelVariant::Fp16, "FP16 variant actually loaded");
    let (va, vb) = (a.embed_documents(&texts, 2).unwrap(), b.embed_documents(&texts, 2).unwrap());
    for (x, y) in va.iter().zip(&vb) {
        let cos: f32 = x.iter().zip(y).map(|(p, q)| p * q).sum::<f32>()
            / (x.iter().map(|p| p * p).sum::<f32>().sqrt() * y.iter().map(|q| q * q).sum::<f32>().sqrt());
        assert!(cos > 0.999, "fp16 vs fp32 cosine {cos}");
    }
}

/// INT8 index: builds with the quantized model, search still finds the right file,
/// and switching precision to INT8 marks the index for a full rebuild.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn int8_index_builds_and_searches() {
    use rag_core::{ModelVariant, Precision};
    let data = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let engine = Engine::with_paths(Paths::at(data.path()).unwrap());
    #[cfg(unix)]
    if let Ok(m) = std::env::var("RAG_TEST_MODELS") {
        std::fs::remove_dir_all(engine.paths.models_dir()).ok();
        std::os::unix::fs::symlink(m, engine.paths.models_dir()).unwrap();
    }
    engine.update_settings(|c| c.reranker_model = None).unwrap();
    std::fs::write(src.path().join("Health.cpp"), "void UHealthComponent::ApplyDamage(float Amount)\n{\n    Health -= Amount;\n    if (Health <= 0.f) Die();\n}\n").unwrap();
    std::fs::write(src.path().join("Inventory.cpp"), "void UInventory::AddItem(const FItem& Item)\n{\n    Items.Add(Item);\n}\n").unwrap();
    let mut ix = IndexConfig {
        id: "q".into(),
        name: "q".into(),
        root_path: src.path().to_string_lossy().into(),
        embed_model: "BAAI/bge-small-en-v1.5".into(),
        allowed_extensions: vec![".cpp".into()],
        chunk_size: 400,
        chunk_overlap: 40,
        ..Default::default()
    };
    engine.save_index(ix.clone(), None).unwrap();
    engine.sync("q", SyncOptions::default()).await.unwrap();

    ix.precision = Precision::Int8;
    let saved = engine.save_index(ix, Some("q")).unwrap();
    assert!(saved.needs_rebuild, "switching to INT8 requires a rebuild");
    let r = engine.sync("q", SyncOptions::default()).await.unwrap();
    assert!(r.full_rebuild && r.files_added == 2, "{r:?}");
    let app = engine.config().unwrap();
    assert_eq!(app.index("q").unwrap().model_variant(&app), ModelVariant::Int8);
    let out = engine.search("q", "take damage and die", 1, false).await.unwrap();
    assert_eq!(out.hits[0].path, "Health.cpp", "{:#?}", out.hits);
}

/// Export an index, import it elsewhere against a slightly different copy of
/// the source: matching files are reused, the changed file is rejected and
/// re-embedded, the deleted file is dropped.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn export_import_roundtrip() {
    use rag_core::share;
    let link_models = |e: &Engine| {
        #[cfg(unix)]
        if let Ok(m) = std::env::var("RAG_TEST_MODELS") {
            std::fs::remove_dir_all(e.paths.models_dir()).ok();
            std::os::unix::fs::symlink(m, e.paths.models_dir()).unwrap();
        }
    };
    let (data_a, data_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let (src_a, src_b) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let a = Engine::with_paths(Paths::at(data_a.path()).unwrap());
    let b = Engine::with_paths(Paths::at(data_b.path()).unwrap());
    link_models(&a);
    link_models(&b);
    for e in [&a, &b] {
        e.update_settings(|c| c.reranker_model = None).unwrap();
    }
    let files = [
        ("Health.cpp", "void UHealthComponent::ApplyDamage(float Amount)\n{\n    Health -= Amount;\n}\n"),
        ("Inventory.cpp", "void UInventory::AddItem(const FItem& Item)\n{\n    Items.Add(Item);\n}\n"),
        ("Stamina.cpp", "void UStamina::Drain(float Dt)\n{\n    Stamina -= DrainRate * Dt;\n}\n"),
    ];
    for (n, t) in files {
        std::fs::write(src_a.path().join(n), t).unwrap();
        std::fs::write(src_b.path().join(n), t).unwrap();
    }
    a.save_index(
        IndexConfig {
            id: "src".into(),
            name: "Source".into(),
            root_path: src_a.path().to_string_lossy().into(),
            embed_model: "BAAI/bge-small-en-v1.5".into(),
            allowed_extensions: vec![".cpp".into()],
            chunk_size: 400,
            chunk_overlap: 40,
            ..Default::default()
        },
        None,
    )
    .unwrap();
    a.sync("src", SyncOptions::default()).await.unwrap();

    let out = data_a.path().join("src.allindex");
    let rep = share::export_index(&a.paths, "src", &out, Some("test source v1".into())).await.unwrap();
    assert_eq!(rep.chunks, 3);
    let meta = share::inspect(&out).unwrap();
    assert_eq!(meta.label.as_deref(), Some("test source v1"));
    assert!(meta.index.root_path.is_empty());

    // A damaged export fails without leaving a table or manifest behind.
    let raw = zstd::decode_all(std::fs::File::open(&out).unwrap()).unwrap();
    let cut = data_a.path().join("cut.allindex");
    std::fs::write(&cut, zstd::encode_all(&raw[..raw.len() - 1500], 3).unwrap()).unwrap();
    assert!(share::inspect(&cut).is_ok(), "only the chunk data is damaged");
    assert!(share::import_index(&b.paths, &cut, &src_b.path().to_string_lossy(), "shared", None).await.is_err());
    let conn = rag_core::store::connect(&b.paths).await.unwrap();
    assert!(rag_core::store::ChunkStore::open(&conn, "shared").await.unwrap().is_none(), "table removed");
    assert!(b.config().unwrap().indexes.is_empty());

    // Importer's copy differs: one file edited, one deleted.
    std::fs::write(src_b.path().join("Stamina.cpp"), "void UStamina::Regen(float Dt)\n{\n    Stamina += RegenRate * Dt;\n}\n").unwrap();
    std::fs::remove_file(src_b.path().join("Inventory.cpp")).unwrap();
    let imp = share::import_index(&b.paths, &out, &src_b.path().to_string_lossy(), "shared", None).await.unwrap();
    assert_eq!(imp.files_rejected, 2, "{imp:?}"); // edited + deleted
    assert_eq!(imp.chunks, 1);

    // Normal sync: only the edited file is embedded, Health.cpp is reused as-is.
    let r = b.sync("shared", SyncOptions::default()).await.unwrap();
    assert!(!r.full_rebuild, "{r:?}");
    assert_eq!(r.files_added, 1, "{r:?}"); // Stamina.cpp (rejected on import)
    assert_eq!(r.chunks_embedded, 1, "{r:?}");
    let hits = b.search("shared", "take damage", 1, false).await.unwrap().hits;
    assert_eq!(hits[0].path, "Health.cpp");
    let hits = b.search("shared", "stamina regeneration", 1, false).await.unwrap().hits;
    assert_eq!(hits[0].path, "Stamina.cpp");
    assert!(hits[0].text.contains("Regen"));
}

/// Small-context models get their chunk size clamped on save (no model download).
#[test]
fn chunk_size_clamped_to_model_context() {
    let data = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let engine = Engine::with_paths(Paths::at(data.path()).unwrap());
    let r = engine
        .save_index(
            IndexConfig {
                id: "small".into(),
                root_path: src.path().to_string_lossy().into(),
                embed_model: "BAAI/bge-small-en-v1.5".into(),
                chunk_size: 3000,
                chunk_overlap: 1500,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    assert_eq!(r.index.chunk_size, 1100);
    assert!(r.index.chunk_overlap < 1100);
    assert!(r.note.as_deref().unwrap_or("").contains("1100"), "{:?}", r.note);
    // Large-context default keeps its chunk size.
    let r = engine
        .save_index(
            IndexConfig { id: "big".into(), root_path: src.path().to_string_lossy().into(), chunk_size: 3000, ..Default::default() },
            None,
        )
        .unwrap();
    assert_eq!(r.index.chunk_size, 3000);
    assert!(r.note.is_none());
}

#[test]
fn save_rejects_missing_root() {
    let data = tempfile::tempdir().unwrap();
    let engine = Engine::with_paths(Paths::at(data.path()).unwrap());
    let err = engine
        .save_index(IndexConfig { id: "x".into(), root_path: "/definitely/not/here".into(), ..Default::default() }, None)
        .unwrap_err();
    assert!(err.to_string().contains("does not exist"), "{err}");
}

/// An empty scan of a previously indexed folder (unplugged drive, emptied
/// workspace) must not wipe the index; a full rebuild still may.
#[tokio::test(flavor = "multi_thread")]
async fn empty_scan_keeps_existing_index() {
    use rag_core::manifest::{FileEntry, Manifest};
    let data = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let engine = Engine::with_paths(Paths::at(data.path()).unwrap());
    let r = engine
        .save_index(IndexConfig { id: "e".into(), root_path: src.path().to_string_lossy().into(), ..Default::default() }, None)
        .unwrap();
    // First sync of the empty folder creates the (empty) table.
    engine.sync("e", SyncOptions::default()).await.unwrap();
    let mut files = std::collections::BTreeMap::new();
    files.insert("a.cpp".to_string(), FileEntry { hash: "h".into(), size: 1, mtime_ns: 0 });
    Manifest { fingerprint: r.index.fingerprint(), files, ..Default::default() }.save(&engine.paths, "e").unwrap();
    let err = engine.sync("e", SyncOptions::default()).await.unwrap_err();
    assert!(format!("{err:#}").contains("no matching files"), "{err:#}");
    assert_eq!(Manifest::load(&engine.paths, "e").unwrap().files.len(), 1, "manifest untouched");
}

/// Scope context, licence-header skipping, split-identifier keyword search,
/// path/extension filters and merging of adjacent hits.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn quality_features() {
    use rag_core::SearchFilter;
    let data = tempfile::tempdir().unwrap();
    let src = tempfile::tempdir().unwrap();
    let engine = Engine::with_paths(Paths::at(data.path()).unwrap());
    #[cfg(unix)]
    if let Ok(m) = std::env::var("RAG_TEST_MODELS") {
        std::fs::remove_dir_all(engine.paths.models_dir()).ok();
        std::os::unix::fs::symlink(m, engine.paths.models_dir()).unwrap();
    }
    let s = src.path();
    std::fs::create_dir_all(s.join("Runtime/Movement")).unwrap();
    std::fs::create_dir_all(s.join("Editor")).unwrap();
    let lic = "// Copyright 1998-2024 Acme Games, Inc. All Rights Reserved.\n\n";
    // 25 files share the licence header -> boilerplate.
    for i in 0..25 {
        std::fs::write(s.join(format!("Editor/Tool{i}.cpp")), format!("{lic}void UTool{i}::Run() {{ Execute({i}); }}\n")).unwrap();
    }
    std::fs::write(
        s.join("Runtime/Movement/CharacterMovementComponent.cpp"),
        format!(
            "{lic}#include \"CharacterMovementComponent.h\"\n\nvoid UCharacterMovementComponent::PhysWalking(float DeltaTime, int32 Iterations)\n{{\n    const FVector OldLocation = UpdatedComponent->GetComponentLocation();\n    ApplyGravityAndFriction(DeltaTime);\n    MoveAlongFloor(Velocity, DeltaTime);\n    if (IsFalling()) {{ StartFalling(Iterations, DeltaTime); }}\n}}\n"
        ),
    )
    .unwrap();
    std::fs::write(
        s.join("Runtime/Movement/CharacterMovementComponent.h"),
        format!("{lic}class UCharacterMovementComponent : public UPawnMovementComponent\n{{\npublic:\n    void PhysWalking(float DeltaTime, int32 Iterations);\n}};\n"),
    )
    .unwrap();
    engine
        .save_index(
            IndexConfig {
                id: "q".into(),
                root_path: s.to_string_lossy().into(),
                embed_model: "BAAI/bge-small-en-v1.5".into(),
                allowed_extensions: vec![".cpp".into(), ".h".into()],
                chunk_size: 300,
                chunk_overlap: 30,
                auto_update_on_search: false,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    engine.sync("q", SyncOptions::default()).await.unwrap();
    let m = rag_core::manifest::Manifest::load(&engine.paths, "q").unwrap();
    assert_eq!(m.boilerplate.len(), 1, "licence header detected");

    // Licence text is not indexed.
    let r = engine.search("q", "Copyright Acme Games All Rights Reserved", 50, false).await.unwrap();
    assert!(r.hits.iter().all(|h| !h.text.contains("Copyright")), "{:#?}", r.hits);

    // Natural-language words find the compound identifier; context names the function.
    let r = engine.search("q", "phys walking movement", 3, false).await.unwrap();
    let top = &r.hits[0];
    assert!(top.path.contains("CharacterMovementComponent"), "{:#?}", r.hits);
    let walk = r.hits.iter().find(|h| h.path.ends_with(".cpp")).expect("cpp hit");
    assert!(walk.context.contains("UCharacterMovementComponent::PhysWalking"), "{:?}", walk.context);
    assert!(walk.start_line >= 3, "lines stay file-relative after header skip");

    // Filters.
    let only_h = SearchFilter { extensions: vec![".h".into()], ..Default::default() };
    let r = engine.search_filtered("q", "PhysWalking", 5, false, &only_h).await.unwrap();
    assert!(!r.hits.is_empty() && r.hits.iter().all(|h| h.path.ends_with(".h")), "{:#?}", r.hits);
    let editor = SearchFilter { path_glob: Some("Editor/**".into()), ..Default::default() };
    let r = engine.search_filtered("q", "PhysWalking", 5, false, &editor).await.unwrap();
    assert!(r.hits.iter().all(|h| h.path.starts_with("Editor/")), "{:#?}", r.hits);

    // No two results overlap within a file.
    let r = engine.search("q", "UCharacterMovementComponent PhysWalking DeltaTime", 10, false).await.unwrap();
    for (i, a) in r.hits.iter().enumerate() {
        for b in &r.hits[i + 1..] {
            let lines = |h: &rag_core::SearchHit| h.chunk_lines.unwrap_or((h.start_line, h.end_line));
            let (a0, a1) = lines(a);
            let (b0, b1) = lines(b);
            assert!(a.path != b.path || b0 > a1 + 1 || a0 > b1 + 1, "overlap: {a:?} {b:?}");
        }
    }
}

// --- regressions fixed in 0.1.5 -----------------------------------------------

use rag_core::{lock::FileLock, manifest::{FileEntry, Manifest}, store, ExecutionProvider, IndexStatus, ModelVariant, SearchFilter};
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

const SMALL: &str = "BAAI/bge-small-en-v1.5";

fn fixture(id: &str, files: usize) -> (tempfile::TempDir, tempfile::TempDir, Engine) {
    let (data, src) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
    let engine = Engine::with_paths(Paths::at(data.path()).unwrap());
    #[cfg(unix)]
    if let Ok(m) = std::env::var("RAG_TEST_MODELS") {
        std::fs::remove_dir_all(engine.paths.models_dir()).ok();
        std::os::unix::fs::symlink(m, engine.paths.models_dir()).unwrap();
    }
    for i in 0..files {
        std::fs::write(
            src.path().join(format!("F{i}.cpp")),
            format!("void UThing{i}::DoWork{i}(int Value)\n{{\n    Counter{i} += Value * {i};\n}}\n"),
        )
        .unwrap();
    }
    engine.update_settings(|c| c.reranker_model = None).unwrap();
    let ix = IndexConfig {
        id: id.into(),
        root_path: src.path().to_string_lossy().into(),
        embed_model: SMALL.into(),
        allowed_extensions: vec![".cpp".into()],
        chunk_size: 500,
        chunk_overlap: 0,
        ..Default::default()
    };
    engine.save_index(ix, None).unwrap();
    (data, src, engine)
}

/// An index called `config` used to share its lock with config.json and hang.
#[tokio::test(flavor = "multi_thread")]
async fn index_named_config_does_not_deadlock() {
    let (_d, _s, engine) = fixture("config", 0);
    assert_ne!(engine.paths.lock_file("config"), engine.paths.config_lock());
    assert_ne!(engine.paths.lock_file("Config"), engine.paths.config_lock());
    let r = tokio::spawn(async move { engine.sync("config", SyncOptions::default()).await });
    tokio::time::timeout(Duration::from_secs(20), r).await.expect("no deadlock").unwrap().unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn ids_differing_in_case_and_device_names_are_rejected() {
    let (_d, _s, engine) = fixture("game", 0);
    let mut ix = engine.config().unwrap().index("game").unwrap().clone();
    for bad in ["Game", "nul", "COM1"] {
        ix.id = bad.into();
        assert!(engine.save_index(ix.clone(), None).is_err(), "{bad}");
    }
}

/// A rebuild (settings changed, or forced) must not drop the index before the
/// source folder has been scanned.
#[tokio::test(flavor = "multi_thread")]
async fn rebuild_with_missing_root_keeps_index() {
    let (_d, src, engine) = fixture("a", 0);
    let mut m = Manifest { fingerprint: "v3|other|500|0".into(), ..Default::default() };
    m.files.insert("A.cpp".into(), FileEntry { hash: "x".into(), size: 1, mtime_ns: 1 });
    m.save(&engine.paths, "a").unwrap();
    let conn = store::connect(&engine.paths).await.unwrap();
    store::ChunkStore::open_or_create(&conn, "a", 384).await.unwrap();
    // Folder there but empty (unsynced workspace), then gone (drive offline).
    assert!(engine.sync("a", SyncOptions::default()).await.is_err());
    std::fs::remove_dir_all(src.path()).unwrap();
    for force_full in [false, true] {
        assert!(engine.sync("a", SyncOptions { force_full, ..Default::default() }).await.is_err());
    }
    assert!(store::ChunkStore::open(&conn, "a").await.unwrap().is_some(), "table kept");
    let kept = Manifest::load(&engine.paths, "a").unwrap();
    assert_eq!((kept.files.len(), kept.building), (1, false));
}

#[tokio::test(flavor = "multi_thread")]
async fn cancel_works_while_waiting_and_search_lock_is_not_indexing() {
    let (_d, _s, engine) = fixture("a", 0);
    let lock = engine.paths.lock_file("a");
    let held = FileLock::try_exclusive(&lock).unwrap().unwrap();
    assert_eq!(engine.list().unwrap()[0].status, IndexStatus::Indexing);
    let cancel = Arc::new(AtomicBool::new(false));
    let (c, e) = (cancel.clone(), engine.clone());
    let job = tokio::spawn(async move { e.sync("a", SyncOptions { cancel: c, ..Default::default() }).await });
    tokio::time::sleep(Duration::from_millis(300)).await;
    cancel.store(true, Ordering::Relaxed);
    let r = tokio::time::timeout(Duration::from_secs(5), job).await.expect("cancel is noticed").unwrap();
    assert!(r.unwrap_err().is::<rag_core::Cancelled>());
    drop(held);
    let _search = FileLock::try_shared(&lock).unwrap().unwrap();
    assert_ne!(engine.list().unwrap()[0].status, IndexStatus::Indexing);
}

#[tokio::test(flavor = "multi_thread")]
async fn deny_full_refuses_builds() {
    let (_d, _s, engine) = fixture("a", 1);
    let e = engine.sync("a", SyncOptions { deny_full: true, ..Default::default() }).await.unwrap_err();
    assert!(e.is::<rag_core::SyncTooLarge>(), "{e:#}");
}

/// A cancelled rebuild is reported as unfinished and resumed by the next sync.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn cancelled_rebuild_is_incomplete_until_resumed() {
    let (_d, _s, engine) = fixture("a", 1200);
    engine.update_settings(|c| c.embed_token_budget = 1024).unwrap();
    engine.sync("a", SyncOptions::default()).await.unwrap();
    assert!(!engine.list().unwrap()[0].incomplete);
    let cancel = Arc::new(AtomicBool::new(false));
    let c = cancel.clone();
    let progress: rag_core::ProgressFn = Arc::new(move |p| {
        if p.chunks_embedded > 100 {
            c.store(true, Ordering::Relaxed)
        }
    });
    let r = engine.sync("a", SyncOptions { force_full: true, cancel, progress: Some(progress), ..Default::default() }).await;
    assert!(r.unwrap_err().is::<rag_core::Cancelled>());
    let info = engine.list().unwrap().remove(0);
    assert_eq!((info.status, info.incomplete, info.needs_rebuild), (IndexStatus::Stale, true, false));
    let out = engine.search("a", "DoWork5", 3, false).await.unwrap();
    assert!(out.notes.iter().any(|n| n.contains("incomplete")), "{:?}", out.notes);
    let r = engine.sync("a", SyncOptions::default()).await.unwrap();
    assert!(!r.full_rebuild && r.files_added < 1200, "resumed: {r:?}");
    assert_eq!(r.total_chunks, 1200);
    assert!(!engine.list().unwrap()[0].incomplete);
    let out = engine.search("a", "DoWork1199", 3, false).await.unwrap();
    // Near-identical files tie on the vector side; the exact name must be found.
    assert!(out.hits.iter().any(|h| h.path == "F1199.cpp"), "{:?}", out.hits);
    let conn = store::connect(&engine.paths).await.unwrap();
    assert!(store::ChunkStore::open(&conn, "a").await.unwrap().unwrap().has_fts_index().await);
    assert!(out.notes.is_empty(), "{:?}", out.notes);
}

/// The model loads while files are scanned and chunked: a slow scan leaves
/// nothing to wait for. Also for the search window's preload.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn model_loads_during_the_scan() {
    let (_d, _s, engine) = fixture("a", 20);
    engine.preload("a").await.unwrap(); // not built: nothing to load
    engine.sync("a", SyncOptions::default()).await.unwrap(); // downloads the model
    let phases = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen = phases.clone();
    let progress: rag_core::ProgressFn = Arc::new(move |p| {
        if p.phase == rag_core::Phase::Scanning {
            // Stands in for a large folder.
            std::thread::sleep(std::time::Duration::from_secs(15));
        }
        seen.lock().unwrap().push(p.phase);
    });
    rag_core::embedder::clear_caches();
    let r = engine
        .sync("a", SyncOptions { force_full: true, progress: Some(progress), ..Default::default() })
        .await
        .unwrap();
    let phases = phases.lock().unwrap();
    assert!(r.chunks_embedded > 0 && phases.contains(&rag_core::Phase::Embedding));
    assert!(!phases.contains(&rag_core::Phase::LoadingModel), "waited for the model: {phases:?}");
    assert_eq!(r.timings.load_model, 0.0);
    engine.preload("a").await.unwrap();
}

/// An interrupted download (weights still missing) does not count as downloaded.
#[test]
fn partly_downloaded_model_is_not_ready() {
    use rag_core::embedder::is_downloaded;
    if std::env::var_os("HF_HOME").is_some() {
        return; // the cache is elsewhere
    }
    let dir = tempfile::tempdir().unwrap();
    let repo = dir.path().join("models--BAAI--bge-m3");
    let snap = repo.join("snapshots/x");
    std::fs::create_dir_all(snap.join("onnx")).unwrap();
    std::fs::create_dir_all(repo.join("refs")).unwrap();
    std::fs::write(repo.join("refs/main"), "x").unwrap();
    for f in ["onnx/model.onnx", "tokenizer.json", "config.json", "special_tokens_map.json", "tokenizer_config.json"] {
        std::fs::write(snap.join(f), "x").unwrap();
    }
    assert!(!is_downloaded("BAAI/bge-m3", ModelVariant::Fp32, dir.path()));
    for e in ["onnx/model.onnx_data", "onnx/Constant_7_attr__value"] {
        std::fs::write(snap.join(e), "x").unwrap();
    }
    assert!(is_downloaded("BAAI/bge-m3", ModelVariant::Fp32, dir.path()));
    assert!(is_downloaded("BAAI/bge-m3", ModelVariant::Fp16, dir.path()), "falls back to FP32");
}

/// "Save only" after a model change: searches use the model of the stored vectors.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn changed_model_searches_old_index() {
    let (_d, _s, engine) = fixture("a", 30);
    engine.sync("a", SyncOptions::default()).await.unwrap();
    let mut ix = engine.config().unwrap().index("a").unwrap().clone();
    for model in ["sentence-transformers/all-MiniLM-L6-v2", "jinaai/jina-embeddings-v2-base-code"] {
        ix.embed_model = model.into();
        assert!(engine.save_index(ix.clone(), Some("a")).unwrap().needs_rebuild);
        let out = engine.search("a", "DoWork7", 3, false).await.unwrap();
        assert_eq!(out.hits[0].path, "F7.cpp");
        assert!(out.notes.iter().any(|n| n.contains("settings changed")), "{:?}", out.notes);
    }
}

#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn path_filters_ignore_case_and_may_match_nothing() {
    let (_d, src, engine) = fixture("a", 0);
    for d in ["Runtime/My_Dir", "Runtime/MyXDir"] {
        std::fs::create_dir_all(src.path().join(d)).unwrap();
        std::fs::write(src.path().join(d).join("A.cpp"), "void Alpha() { int a; }\n").unwrap();
    }
    engine.sync("a", SyncOptions::default()).await.unwrap();
    let abs = format!("{}/Runtime/My_Dir/**", src.path().display());
    for (glob, exts, n) in [
        ("Runtime/My_Dir/**", vec![], 1),
        ("runtime/my_dir", vec![], 1),
        (abs.as_str(), vec![], 1),
        ("Runtime", vec![], 2),
        ("Nope/**", vec![], 0),
        ("", vec![".h".to_string()], 0),
    ] {
        let f = SearchFilter { path_glob: Some(glob.into()), extensions: exts };
        assert_eq!(engine.search_filtered("a", "Alpha", 5, false, &f).await.unwrap().hits.len(), n, "{glob}");
    }
}

/// Many small syncs must not pile up data files.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn small_syncs_are_compacted_and_pruned() {
    fn files(p: &std::path::Path) -> usize {
        std::fs::read_dir(p).into_iter().flatten().flatten().map(|e| if e.path().is_dir() { files(&e.path()) } else { 1 }).sum()
    }
    let (_d, src, engine) = fixture("a", 400);
    engine.sync("a", SyncOptions::default()).await.unwrap();
    for k in 0..40 {
        std::fs::write(src.path().join(format!("F{k}.cpp")), format!("void Edited{k}() {{ int v = {k}; }}\n")).unwrap();
        engine.sync("a", SyncOptions::default()).await.unwrap();
    }
    let conn = store::connect(&engine.paths).await.unwrap();
    let st = store::ChunkStore::open(&conn, "a").await.unwrap().unwrap();
    let frags = st.table.stats().await.unwrap().fragment_stats.num_fragments;
    assert!(frags <= 26, "{frags} fragments");
    // Old versions are only kept for a few minutes; drop them now to see what remains.
    st.prune(chrono::Duration::zero()).await;
    let n = files(&engine.paths.lancedb_dir());
    assert!(n < 200, "{n} files left");
    assert_eq!(st.count().await.unwrap(), 400);
    let out = engine.search("a", "Edited39", 3, false).await.unwrap();
    assert_eq!(out.hits[0].path, "F39.cpp");
}

/// The file count shown while an index is being set up.
#[test]
fn preview_counts_matching_files() {
    let src = tempfile::tempdir().unwrap();
    for f in ["Engine/Source/Runtime/A.cpp", "Engine/Source/Runtime/B.cpp", "Engine/Source/Editor/C.cpp", "Engine/Source/Intermediate/D.cpp", "Engine/Source/R.txt"] {
        let p = src.path().join(f);
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, "x").unwrap();
    }
    let mut ix = IndexConfig {
        root_path: src.path().to_string_lossy().into(),
        allowed_extensions: vec![".cpp".into()],
        ignore_dirs: vec!["Intermediate".into()],
        ..Default::default()
    };
    let go = std::sync::atomic::AtomicBool::new(false);
    let p = rag_core::walker::preview(&ix, &go).unwrap();
    assert_eq!((p.files, p.bytes), (3, 3));
    let folders: Vec<_> = p.folders.iter().map(|f| (f.path.as_str(), f.files)).collect();
    assert_eq!(folders, [("Engine/Source/Runtime", 2), ("Engine/Source/Editor", 1)]);
    // All files in one folder; no files at all.
    ix.include_dirs = vec!["Engine/Source/Editor".into()];
    assert_eq!(rag_core::walker::preview(&ix, &go).unwrap().folders[0].path, "Engine/Source/Editor");
    ix.allowed_extensions = vec![".rs".into()];
    let p = rag_core::walker::preview(&ix, &go).unwrap();
    assert!(p.files == 0 && p.folders.is_empty());
    let stop = std::sync::atomic::AtomicBool::new(true);
    assert!(rag_core::walker::preview(&ix, &stop).unwrap_err().is::<rag_core::Cancelled>());
}

/// Parallel first uses share one loaded model.
#[test]
#[ignore]
fn parallel_loads_share_one_model() {
    use rag_core::embedder;
    let (_d, _s, engine) = fixture("a", 0);
    let dir = engine.paths.models_dir();
    let load = || embedder::cached(SMALL, ExecutionProvider::Cpu, &dir, 384, ModelVariant::Fp32, Some(3)).unwrap();
    let all: Vec<_> = std::thread::scope(|s| {
        let h: Vec<_> = (0..4).map(|_| s.spawn(load)).collect();
        h.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(all.windows(2).all(|w| Arc::ptr_eq(&w[0], &w[1])));
}

/// Downloads report bytes, can be left by one waiter and joined by another.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn model_download_reports_progress() {
    use rag_core::embedder::ensure_model;
    let dir = tempfile::tempdir().unwrap();
    let (go, stop) = (std::sync::atomic::AtomicBool::new(false), std::sync::atomic::AtomicBool::new(false));
    let left = ensure_model(SMALL, ModelVariant::Fp32, dir.path(), &stop, &mut |_, _, _| {
        stop.store(true, std::sync::atomic::Ordering::Relaxed);
    })
    .await;
    assert!(left.unwrap_err().is::<rag_core::Cancelled>());
    let mut last = (0, 0);
    ensure_model(SMALL, ModelVariant::Fp32, dir.path(), &go, &mut |_, done, total| last = (done, total)).await.unwrap();
    assert!(last.1 > 50_000_000 && last.0 == last.1, "{last:?}");
    // Cached now: nothing is reported.
    ensure_model(SMALL, ModelVariant::Fp32, dir.path(), &go, &mut |_, _, _| panic!("already there")).await.unwrap();
}

/// PDF, Word, PowerPoint, Excel, HTML and Markdown in one index, searched in
/// another language than the text. Uses `multilingual-e5-small`.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn documents_are_searchable() {
    let src = tempfile::tempdir().unwrap();
    let s = src.path();
    let data = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/data");
    for f in ["Combat.docx", "Kickoff.pptx", "Lighting.pdf", "Scan.pdf", "Balance.xlsx"] {
        std::fs::copy(data.join(f), s.join(f)).unwrap();
    }
    std::fs::write(s.join("~$Combat.docx"), "lock file").unwrap();
    std::fs::write(
        s.join("wiki.html"),
        "<html><body><nav>Home</nav><h1>Build farm</h1><h2>Nightly</h2><p>The nightly build starts at 02:00 and uploads the symbols.</p></body></html>",
    )
    .unwrap();
    std::fs::write(s.join("notes.md"), "# Notizen\n\n## Wald\n\nDas Volumenlicht im Wald wird nachts deaktiviert.\n").unwrap();

    let app = tempfile::tempdir().unwrap();
    let engine = Engine::with_paths(Paths::at(app.path()).unwrap());
    #[cfg(unix)]
    if let Ok(m) = std::env::var("RAG_TEST_MODELS") {
        std::fs::remove_dir_all(engine.paths.models_dir()).ok();
        std::os::unix::fs::symlink(m, engine.paths.models_dir()).unwrap();
    }
    let model = std::env::var("RAG_TEST_DOC_MODEL").unwrap_or("intfloat/multilingual-e5-small".into());
    engine
        .save_index(
            IndexConfig {
                id: "docs".into(),
                root_path: s.to_string_lossy().into(),
                embed_model: model,
                allowed_extensions: ["md", "pdf", "docx", "pptx", "xlsx", "html"].map(String::from).to_vec(),
                chunk_size: 1000,
                chunk_overlap: 100,
                ..Default::default()
            },
            None,
        )
        .unwrap();
    let r = engine.sync("docs", SyncOptions::default()).await.unwrap();
    assert_eq!((r.files_added, r.files_no_text, r.files_unreadable), (7, 1, 0), "the scan has no text");

    // (query, file, place)
    for (q, file, place) in [
        ("how much does armor reduce damage", "Combat.docx", "Combat design"),
        ("belichting limiet binnen", "Lighting.pdf", "Page 2"),
        ("budget for foliage with Nanite", "Kickoff.pptx", "Slide 2: Art pipeline"),
        ("damage of Sword 85", "Balance.xlsx", "Sheet Weapons, rows 81-91"),
        ("when does the nightly build run", "wiki.html", "Build farm"),
        ("volumetric light in the forest at night", "notes.md", "Notizen"),
    ] {
        let out = engine.search("docs", q, 3, false).await.unwrap();
        let h = &out.hits[0];
        assert_eq!((h.path.as_str(), h.context.as_str()), (file, place), "{q}: {:#?}", out.hits);
        assert!(!h.outdated, "{q}");
        assert_eq!(h.document, file != "notes.md");
    }

    // The scan is not looked at again; a changed document is flagged, then updated.
    let r = engine.sync("docs", SyncOptions::default()).await.unwrap();
    assert_eq!((r.files_added + r.files_modified, r.chunks_embedded), (0, 0));
    let file = app.path().join("docs.allindex");
    rag_core::share::export_index(&engine.paths, "docs", &file, None).await.unwrap();
    let imp = rag_core::share::import_index(&engine.paths, &file, &s.to_string_lossy(), "copy", None).await.unwrap();
    assert_eq!(imp.files_rejected, 0, "converted text is verified against the local documents");
    std::fs::copy(data.join("Scan.pdf"), s.join("Lighting.pdf")).unwrap();
    let out = engine.search("docs", "auto exposure clamped in interiors", 3, false).await.unwrap();
    assert!(out.hits.iter().any(|h| h.path == "Lighting.pdf" && h.outdated), "{:#?}", out.hits);
    engine.sync("docs", SyncOptions::default()).await.unwrap();
    let out = engine.search("docs", "auto exposure clamped in interiors", 3, false).await.unwrap();
    assert!(out.hits.iter().all(|h| h.path != "Lighting.pdf"));
}

/// Several models get FP16 and INT8 files from another repo: FP16 must give the
/// same vectors as the original. `RAG_VARIANT_MODELS` (comma-separated) selects
/// the models; all of them need about 11 GB of downloads.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn converted_variants_match_the_original() {
    use rag_core::config::{ExecutionProvider, ModelVariant};
    use rag_core::embedder::{ensure_model, Embedder};
    let cache = std::env::var("RAG_TEST_MODELS").map(std::path::PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let models = std::env::var("RAG_VARIANT_MODELS").unwrap_or_else(|_| "sentence-transformers/all-MiniLM-L6-v2".into());
    let texts: Vec<String> = [
        "void UHealthComponent::ApplyDamage(float Amount) { Health = FMath::Max(0.f, Health - Amount); }".to_string(),
        "Lumen is the dynamic global illumination and reflections system.".to_string(),
        "Lumen は動的なグローバル イルミネーションとリフレクションのシステムです。".to_string(),
        (0..330).map(|i| format!("0x{:02X}, ", i * 37 % 256)).collect(),
    ]
    .into();
    for model in models.split(',') {
        let mut base: Vec<Vec<f32>> = Vec::new();
        for variant in [ModelVariant::Fp32, ModelVariant::Fp16, ModelVariant::Int8] {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            ensure_model(model, variant, &cache, &cancel, &mut |_, _, _| {}).await.unwrap();
            let mut e = Embedder::load_with(model, ExecutionProvider::Cpu, &cache, 2048, variant, None).unwrap();
            if model.contains("embeddinggemma") && variant == ModelVariant::Fp16 {
                assert_eq!(e.variant, ModelVariant::Fp32, "no FP16 for this model");
                continue;
            }
            assert_eq!(e.variant, variant, "{model}: fell back");
            let tokens = e.token_counter()(&texts).unwrap();
            assert!(tokens[3] >= e.spec.max_context.min(500), "tables have far more tokens than chars / 3: {tokens:?}");
            assert!(tokens[1] < 40, "padding is not counted: {tokens:?}");
            let v = e.embed_documents(&texts, texts.len()).unwrap();
            if variant == ModelVariant::Fp32 {
                base = v;
                continue;
            }
            let cos: Vec<f32> =
                base.iter().zip(&v).map(|(a, b)| a.iter().zip(b).map(|(x, y)| x * y).sum()).collect();
            println!("{model} {variant:?}: cosine {cos:?}, tokens {tokens:?}");
            let min = if variant == ModelVariant::Fp16 { 0.999 } else { 0.85 };
            assert!(cos.iter().all(|c| *c > min), "{model} {variant:?}: {cos:?}");
        }
    }
}

/// FP16 rerankers from other repos score like the originals.
/// `RAG_RERANKERS` (comma-separated) selects them.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn converted_rerankers_match_the_original() {
    use rag_core::config::ExecutionProvider;
    use rag_core::embedder::{cached_reranker, ensure_reranker};
    let cache = std::env::var("RAG_TEST_MODELS").map(std::path::PathBuf::from).unwrap_or_else(|_| std::env::temp_dir());
    let names = std::env::var("RAG_RERANKERS").unwrap_or_else(|_| "jinaai/jina-reranker-v2-base-multilingual".into());
    for name in names.split(',') {
        let mut scores: Vec<Vec<f32>> = Vec::new();
        for fp16 in [false, true] {
            let cancel = std::sync::atomic::AtomicBool::new(false);
            ensure_reranker(name, fp16, &cache, &cancel, &mut |_, _, _| {}).await.unwrap();
            let r = cached_reranker(name, ExecutionProvider::Cpu, &cache, fp16).unwrap();
            let docs = vec!["void Heal(float Amount) { Health += Amount; }", "Lumen is a lighting system.", "Bananas are yellow."];
            let mut res = r.lock().unwrap().rerank("How does Lumen lighting work?", docs, false, None).unwrap();
            assert_eq!(res[0].index, 1, "{name}: {res:?}");
            res.sort_by_key(|r| r.index);
            scores.push(res.iter().map(|r| r.score).collect());
        }
        println!("{name}: FP32 {:?}, FP16 {:?}", scores[0], scores[1]);
        assert!(scores[0].iter().zip(&scores[1]).all(|(a, b)| (a - b).abs() < 0.05), "{name}: {scores:?}");
    }
}

/// Builds say what they ran on, and why it is not what was asked for.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn builds_report_the_model_version() {
    use rag_core::{ModelVariant, Precision};
    let (_d, _s, engine) = fixture("a", 3);
    let mut ix = engine.config().unwrap().index("a").unwrap().clone();
    for (model, precision, variant, warns) in [
        ("BAAI/bge-small-en-v1.5", Precision::Standard, ModelVariant::Fp32, false),
        ("BAAI/bge-small-en-v1.5", Precision::Int8, ModelVariant::Int8, false),
        ("Qdrant/clip-ViT-B-32-text", Precision::Int8, ModelVariant::Fp32, true),
    ] {
        (ix.embed_model, ix.precision, ix.chunk_size, ix.chunk_overlap) = (model.into(), precision, 200, 20);
        engine.save_index(ix.clone(), Some("a")).unwrap();
        let shown = Arc::new(Mutex::new(None));
        let s = shown.clone();
        let progress: rag_core::ProgressFn = Arc::new(move |p| *s.lock().unwrap() = p.model.clone());
        engine.update_settings(|c| c.execution_provider = rag_core::ExecutionProvider::Cpu).unwrap();
        let r = engine
            .sync("a", SyncOptions { force_full: true, progress: Some(progress), ..Default::default() })
            .await
            .unwrap();
        let m = r.model.expect("something was embedded");
        assert_eq!((m.variant, m.device, m.warning.is_some()), (variant, "CPU", warns), "{m:?}");
        assert!(model.ends_with(&m.name), "{m:?}");
        assert_eq!(shown.lock().unwrap().as_ref().unwrap().variant, variant, "shown in the progress");
    }
}

/// With a simulated GPU: batches use what is free, and when another program
/// takes the memory the model is reloaded once and the build still completes.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn batches_make_room_for_other_programs() {
    use rag_core::vram::Reading;
    const GB: u64 = 1 << 30;
    let (_d, src, engine) = fixture("a", 3);
    for i in 0..30 {
        let body: String = (0..120).map(|n| format!("int32 Value{i}_{n} = Compute{i}({n}, {});\n", n * i)).collect();
        std::fs::write(src.path().join(format!("Gen{i}.cpp")), format!("void Gen{i}() {{\n{body}}}\n")).unwrap();
    }
    engine.update_settings(|c| {
        c.resource_mode = rag_core::ResourceMode::Max;
        c.embed_token_budget = 1024;
    })
    .unwrap();
    let seen: Arc<Mutex<Vec<(usize, u64, u64)>>> = Default::default();
    let s = seen.clone();
    let freed = Arc::new(std::sync::atomic::AtomicBool::new(false));
    let f = freed.clone();
    let progress: rag_core::ProgressFn = Arc::new(move |p| {
        if p.phase == rag_core::Phase::LoadingModel && !s.lock().unwrap().is_empty() {
            f.store(true, std::sync::atomic::Ordering::Relaxed);
        }
        if let Some((n, m)) = p.model.as_ref().and_then(|m| Some((m.sessions, m.gpu_memory?))) {
            s.lock().unwrap().push((n, m.limit, m.others));
        }
    });
    // After a few batches another program takes 12 of the 16 GB.
    let s = seen.clone();
    let gpu: rag_core::sync::SimulatedGpu = Arc::new(move || {
        let others = if s.lock().unwrap().len() > 3 { 12 * GB } else { GB };
        let own = if freed.load(std::sync::atomic::Ordering::Relaxed) { GB } else { 6 * GB };
        Reading { total: 16 * GB, own, others }
    });
    let opts = SyncOptions { force_full: true, progress: Some(progress), simulated_gpu: Some(gpu), ..Default::default() };
    let r = engine.sync("a", opts).await.unwrap();
    assert_eq!(r.reloads, 1);
    assert_eq!(r.chunks_embedded, r.total_chunks);
    let seen = seen.lock().unwrap();
    let (first, last) = (seen[0], seen.last().unwrap());
    assert!(first.1 > 10 * GB && last.1 < 4 * GB, "{first:?} {last:?}");
}

/// Every file is read once: hashes, chunks and what can't be read must come
/// out the same as when an update looks at the files again.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn full_builds_store_the_hashes_updates_compare() {
    let (_d, src, engine) = fixture("a", 150);
    std::fs::write(src.path().join("Binary.cpp"), [0u8, 1, 2, 3]).unwrap();
    std::fs::write(src.path().join("Empty.cpp"), "").unwrap();
    std::fs::write(src.path().join("Large.cpp"), "int Value = Compute(1);\n".repeat(13_000)).unwrap();
    let full = engine.sync("a", SyncOptions::default()).await.unwrap();
    assert_eq!((full.files_added, full.files_no_text, full.files_unreadable), (152, 1, 0), "empty files are skipped");
    // New times, same content: compared by hash.
    for f in std::fs::read_dir(src.path()).unwrap() {
        let f = std::fs::File::options().append(true).open(f.unwrap().path()).unwrap();
        f.set_modified(std::time::SystemTime::now() + std::time::Duration::from_secs(60)).unwrap();
    }
    let again = engine.sync("a", SyncOptions::default()).await.unwrap();
    assert_eq!((again.files_added, again.files_modified, again.files_removed), (0, 0, 0));
    assert_eq!(again.total_chunks, full.total_chunks);
}

/// The second copy of the model joins a large build that has already started;
/// a small one is done with the first.
#[tokio::test(flavor = "multi_thread")]
#[ignore]
async fn second_model_copy_joins_large_builds() {
    const GB: u64 = 1 << 30;
    let (_d, src, engine) = fixture("a", 3);
    engine.update_settings(|c| c.resource_mode = rag_core::ResourceMode::Max).unwrap();
    let mut ix = engine.config().unwrap().index("a").unwrap().clone();
    ix.chunk_size = 100;
    engine.save_index(ix, Some("a")).unwrap();
    let sessions: Arc<Mutex<Vec<usize>>> = Default::default();
    let s = sessions.clone();
    let progress: rag_core::ProgressFn = Arc::new(move |p| {
        if let (rag_core::Phase::Embedding, Some(m)) = (p.phase, &p.model) {
            s.lock().unwrap().push(m.sessions);
        }
    });
    let gpu: rag_core::sync::SimulatedGpu =
        Arc::new(|| rag_core::vram::Reading { total: 16 * GB, own: GB, others: GB });
    let opts = || SyncOptions {
        force_full: true,
        progress: Some(progress.clone()),
        simulated_gpu: Some(gpu.clone()),
        ..Default::default()
    };
    engine.sync("a", opts()).await.unwrap();
    assert!(sessions.lock().unwrap().iter().all(|&n| n == 1));
    let body: String = (0..2500).map(|i| format!("int32 Value{i} = Compute{i}(Seed, {i}, Scale{i}, Offset{i}, Bias{i});\n")).collect();
    std::fs::write(src.path().join("Many.cpp"), body).unwrap();
    sessions.lock().unwrap().clear();
    let r = engine.sync("a", opts()).await.unwrap();
    assert!(r.chunks_embedded >= 2000 && r.chunks_embedded == r.total_chunks, "{}", r.chunks_embedded);
    let sessions = sessions.lock().unwrap();
    assert_eq!((sessions.first(), sessions.last()), (Some(&1), Some(&2)));
}
