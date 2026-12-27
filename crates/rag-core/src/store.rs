//! LanceDB storage: one table per index with a native BM25 full-text index on
//! `fts_text` (code + scopes + split identifiers) and exact vector search.

use std::collections::HashMap;
use std::sync::Arc;

use anyhow::{Context, Result};
use lancedb::arrow::arrow_array::{
    self, cast::AsArray, types::Float32Type, Array, FixedSizeListArray, RecordBatch, StringArray,
    UInt32Array,
};
use lancedb::arrow::arrow_schema::{DataType, Field, Schema, SchemaRef};
use futures::TryStreamExt;
use lancedb::index::scalar::{FtsIndexBuilder, FullTextSearchQuery};
use lancedb::index::Index;
use lancedb::query::{ExecutableQuery, QueryBase};
use lancedb::{Connection, Table};
use serde::Serialize;

use crate::chunker::Chunk;
use crate::paths::Paths;

pub fn table_name(index_id: &str) -> String {
    format!("idx_{index_id}")
}

fn schema(dim: usize) -> SchemaRef {
    Arc::new(Schema::new(vec![
        Field::new("path", DataType::Utf8, false),
        Field::new("start_line", DataType::UInt32, false),
        Field::new("end_line", DataType::UInt32, false),
        Field::new("text", DataType::Utf8, false),
        // Enclosing scopes (class / function signature) at the chunk start.
        Field::new("context", DataType::Utf8, false),
        // Keyword-index input: text + context + split identifiers.
        Field::new("fts_text", DataType::Utf8, false),
        // blake3 of the exact embedding input; lets unchanged chunks reuse
        // their vector when a file is re-synced.
        Field::new("text_hash", DataType::Utf8, false),
        Field::new(
            "vector",
            DataType::FixedSizeList(Arc::new(Field::new("item", DataType::Float32, true)), dim as i32),
            false,
        ),
    ]))
}

#[derive(Debug, Clone, Serialize)]
pub struct SearchHit {
    pub path: String,
    pub start_line: u32,
    pub end_line: u32,
    pub score: f32,
    pub text: String,
    /// Enclosing scopes, e.g. `class UFoo > void UFoo::Tick(float)`.
    #[serde(skip_serializing_if = "String::is_empty")]
    pub context: String,
    /// Full line range of the stored chunk when `text` was trimmed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub chunk_lines: Option<(u32, u32)>,
    /// The file changed since it was indexed and no longer contains this text.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub outdated: bool,
    /// Converted document: `context` says where the text is (page, slide,
    /// headings); the lines are those of the converted text.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub document: bool,
}

pub async fn connect(paths: &Paths) -> Result<Connection> {
    let uri = paths.lancedb_dir();
    lancedb::connect(&uri.to_string_lossy())
        .execute()
        .await
        .with_context(|| format!("opening LanceDB at {}", uri.display()))
}

/// Small data files tolerated before an incremental sync merges them.
const MAX_SMALL_FRAGMENTS: usize = 24;

/// Old table versions are kept this long: a search in another process may
/// still be reading one.
fn prune_age() -> chrono::Duration {
    chrono::Duration::minutes(10)
}

/// Index phase progress: `(completed_step, total_steps, label)`.
pub type IndexProgress<'a> = dyn FnMut(usize, usize, &str) + Send + 'a;

pub struct ChunkStore {
    pub table: Table,
}

impl ChunkStore {
    pub async fn open(conn: &Connection, index_id: &str) -> Result<Option<Self>> {
        match conn.open_table(table_name(index_id)).execute().await {
            Ok(table) => Ok(Some(Self { table })),
            Err(lancedb::Error::TableNotFound { .. }) => Ok(None),
            Err(e) => Err(e).context("opening table"),
        }
    }

    pub async fn open_or_create(conn: &Connection, index_id: &str, dim: usize) -> Result<Self> {
        if let Some(s) = Self::open(conn, index_id).await? {
            return Ok(s);
        }
        let table = conn
            .create_empty_table(table_name(index_id), schema(dim))
            .execute()
            .await
            .context("creating table")?;
        Ok(Self { table })
    }

    pub async fn drop(conn: &Connection, index_id: &str) -> Result<()> {
        match conn.drop_table(table_name(index_id), &[]).await {
            Ok(()) | Err(lancedb::Error::TableNotFound { .. }) => Ok(()),
            Err(e) => Err(e).context("dropping table"),
        }
    }

    pub async fn count(&self) -> Result<usize> {
        Ok(self.table.count_rows(None).await?)
    }

    /// Delete all chunks belonging to the given relative paths.
    pub async fn delete_paths(&self, paths: &[String]) -> Result<()> {
        for batch in paths.chunks(256) {
            let list = batch
                .iter()
                .map(|p| format!("'{}'", p.replace('\'', "''")))
                .collect::<Vec<_>>()
                .join(",");
            self.table
                .delete(format!("path IN ({list})").as_str())
                .await
                .context("deleting stale chunks")?;
        }
        Ok(())
    }

    pub async fn add(
        &self,
        chunks: &[Chunk],
        hashes: &[String],
        vectors: Vec<Vec<f32>>,
        dim: usize,
    ) -> Result<()> {
        if chunks.is_empty() {
            return Ok(());
        }
        let text_hash = StringArray::from_iter_values(hashes.iter().map(|h| h.as_str()));
        let path = StringArray::from_iter_values(chunks.iter().map(|c| c.rel_path.as_str()));
        let start = UInt32Array::from_iter_values(chunks.iter().map(|c| c.start_line));
        let end = UInt32Array::from_iter_values(chunks.iter().map(|c| c.end_line));
        let text = StringArray::from_iter_values(chunks.iter().map(|c| c.text.as_str()));
        let context = StringArray::from_iter_values(chunks.iter().map(|c| c.context.as_str()));
        let fts = StringArray::from_iter_values(chunks.iter().map(|c| c.fts_input()));
        let vector = FixedSizeListArray::from_iter_primitive::<Float32Type, _, _>(
            vectors.into_iter().map(|v| Some(v.into_iter().map(Some))),
            dim as i32,
        );
        let batch = RecordBatch::try_new(
            schema(dim),
            vec![
                Arc::new(path),
                Arc::new(start),
                Arc::new(end),
                Arc::new(text),
                Arc::new(context),
                Arc::new(fts),
                Arc::new(text_hash),
                Arc::new(vector),
            ],
        )?;
        self.table.add(batch).execute().await.context("adding chunks")?;
        Ok(())
    }

    /// `text_hash -> vector` for every stored chunk of the given paths
    /// (read before those paths are deleted and re-chunked).
    pub async fn cached_vectors(&self, paths: &[String]) -> Result<HashMap<String, Vec<f32>>> {
        let mut out = HashMap::new();
        for batch in paths.chunks(256) {
            let list = batch
                .iter()
                .map(|p| format!("'{}'", p.replace('\'', "''")))
                .collect::<Vec<_>>()
                .join(",");
            let batches: Vec<RecordBatch> = self
                .table
                .query()
                .only_if(format!("path IN ({list})"))
                .select(lancedb::query::Select::columns(&["text_hash", "vector"]))
                .execute()
                .await?
                .try_collect()
                .await?;
            for b in &batches {
                let hashes = b.column_by_name("text_hash").context("text_hash")?.as_string::<i32>();
                let vecs = b.column_by_name("vector").context("vector")?.as_fixed_size_list();
                for i in 0..b.num_rows() {
                    let v = vecs.value(i);
                    let v = v.as_primitive::<Float32Type>().values().to_vec();
                    out.insert(hashes.value(i).to_string(), v);
                }
            }
        }
        Ok(out)
    }

    /// After a sync: full rebuild of indices (+ compaction) for large changes,
    /// otherwise an incremental index update that only covers new rows.
    pub async fn update_indices(&self, changed_rows: usize, progress: &mut IndexProgress<'_>) -> Result<[f64; 4]> {
        let total = self.count().await?;
        if total == 0 {
            return Ok([0.0; 4]);
        }
        let large = changed_rows * 10 >= total; // >= 10% of the table
        if large || !self.has_fts_index().await {
            return self.rebuild_indices(progress).await;
        }
        progress(0, 1, "updating keyword index");
        self.drop_vector_index().await;
        // Every sync adds small data files; merge them before they pile up.
        let small = self.table.stats().await.map(|s| s.fragment_stats.num_small_fragments).unwrap_or(0);
        if small >= MAX_SMALL_FRAGMENTS {
            self.compact().await;
        }
        if let Err(e) = self
            .table
            .optimize(lancedb::table::OptimizeAction::Index(lancedb::table::OptimizeOptions::default()))
            .await
        {
            tracing::warn!("incremental index update failed ({e}); rebuilding");
            return self.rebuild_indices(progress).await;
        }
        self.prune(prune_age()).await;
        progress(1, 1, "indexes ready");
        Ok([0.0; 4])
    }

    pub async fn has_fts_index(&self) -> bool {
        self.table
            .list_indices()
            .await
            .map(|ix| ix.iter().any(|i| i.columns.iter().any(|c| c == "fts_text")))
            .unwrap_or(false)
    }

    /// Drop any ANN vector index. Exact vector search is used instead: an
    /// IVF_PQ index matched only ~76% of exact top-30 results on real code
    /// embeddings, while exact search over ~200k chunks stays well under a second.
    pub async fn drop_vector_index(&self) {
        if let Ok(ix) = self.table.list_indices().await {
            for i in ix.iter().filter(|i| i.columns.iter().any(|c| c == "vector")) {
                match self.table.drop_index(&i.name).await {
                    Ok(()) => tracing::info!("dropped vector index {} (exact search is used)", i.name),
                    Err(e) => tracing::warn!("could not drop vector index {}: {e}", i.name),
                }
            }
        }
    }

    /// Compact, then (re)build the BM25 index on `text` and a BTree on `path`,
    /// then clean up old versions. Reports progress per step and returns
    /// per-step seconds `[compact, keyword, path, cleanup]`.
    pub async fn rebuild_indices(&self, progress: &mut IndexProgress<'_>) -> Result<[f64; 4]> {
        let mut secs = [0.0; 4];
        let rows = self.count().await?;
        if rows == 0 {
            return Ok(secs);
        }
        const STEPS: usize = 4;
        self.drop_vector_index().await;

        // Compact first: indexing compacted data avoids remapping the index
        // afterwards (measured ~17% faster on 205k chunks).
        progress(0, STEPS, "compacting");
        let t = std::time::Instant::now();
        self.compact().await;
        secs[0] = t.elapsed().as_secs_f64();

        progress(1, STEPS, "building keyword index");
        let t = std::time::Instant::now();
        // Code-friendly tokenisation: no stemming / stop-word removal; no word
        // positions (phrase queries are not used; ~25% less work).
        let fts = FtsIndexBuilder::default().stem(false).remove_stop_words(false).with_position(false);
        self.table
            .create_index(&["fts_text"], Index::FTS(fts))
            .replace(true)
            .execute()
            .await
            .context("building full-text index")?;
        secs[1] = t.elapsed().as_secs_f64();

        progress(2, STEPS, "building path index");
        let t = std::time::Instant::now();
        let has_path_ix = self
            .table
            .list_indices()
            .await
            .map(|ix| ix.iter().any(|i| i.columns.iter().any(|c| c == "path")))
            .unwrap_or(false);
        if !has_path_ix {
            if let Err(e) = self.table.create_index(&["path"], Index::Auto).execute().await {
                tracing::warn!("could not create path index: {e}");
            }
        }
        secs[2] = t.elapsed().as_secs_f64();

        progress(3, STEPS, "cleaning up old versions");
        let t = std::time::Instant::now();
        self.prune(prune_age()).await;
        secs[3] = t.elapsed().as_secs_f64();
        progress(STEPS, STEPS, "indexes ready");
        Ok(secs)
    }

    async fn compact(&self) {
        if let Err(e) = self
            .table
            .optimize(lancedb::table::OptimizeAction::Compact { options: Default::default(), remap_options: None })
            .await
        {
            tracing::warn!("compaction failed: {e}");
        }
    }

    /// Delete table versions (and the files only they use) older than `age`.
    pub async fn prune(&self, age: chrono::Duration) {
        if let Err(e) = self
            .table
            .optimize(lancedb::table::OptimizeAction::Prune {
                older_than: Some(age),
                delete_unverified: Some(false),
                error_if_tagged_old_versions: Some(false),
            })
            .await
        {
            tracing::warn!("cleanup failed: {e}");
        }
    }

    /// Hybrid search: vector similarity + BM25, fused with Reciprocal Rank Fusion.
    /// Falls back to pure vector search if no FTS index exists yet.
    pub async fn search(
        &self,
        query: &str,
        vector: &[f32],
        limit: usize,
        filter: Option<&str>,
    ) -> Result<Vec<SearchHit>> {
        let cols = ["path", "start_line", "end_line", "text", "context"];
        let select = lancedb::query::Select::columns(&cols);
        let mut q = self.table.query().select(select).limit(limit);
        if let Some(f) = filter {
            q = q.only_if(f);
        }
        let batches: Vec<RecordBatch> = if self.has_fts_index().await && !query.trim().is_empty() {
            // Query words plus their identifier parts (`PhysWalking` -> `phys walking`).
            let split = crate::idents::split_terms(query);
            let fts_query = if split.is_empty() { query.to_string() } else { format!("{query} {split}") };
            q.full_text_search(FullTextSearchQuery::new(fts_query).with_column("fts_text".to_string())?)
                .nearest_to(vector)?
                .execute()
                .await?
                .try_collect()
                .await?
        } else {
            q.nearest_to(vector)?.execute().await?.try_collect().await?
        };

        let mut hits = Vec::new();
        // A search without matches yields batches that lack the selected columns.
        for b in batches.iter().filter(|b| b.num_rows() > 0) {
            let col = |n: &str| b.column_by_name(n).with_context(|| format!("missing column {n}"));
            let path = col("path")?.as_string::<i32>().clone();
            let start = col("start_line")?.as_primitive::<arrow_array::types::UInt32Type>().clone();
            let end = col("end_line")?.as_primitive::<arrow_array::types::UInt32Type>().clone();
            let text = col("text")?.as_string::<i32>().clone();
            let context = col("context")?.as_string::<i32>().clone();
            let score: Vec<f32> = if let Some(s) = b.column_by_name("_relevance_score") {
                s.as_primitive::<Float32Type>().values().to_vec()
            } else if let Some(d) = b.column_by_name("_distance") {
                d.as_primitive::<Float32Type>().values().iter().map(|d| 1.0 / (1.0 + d)).collect()
            } else {
                vec![0.0; b.num_rows()]
            };
            for i in 0..b.num_rows() {
                if path.is_null(i) {
                    continue;
                }
                hits.push(SearchHit {
                    path: path.value(i).to_string(),
                    start_line: start.value(i),
                    end_line: end.value(i),
                    score: score[i],
                    text: text.value(i).to_string(),
                    context: context.value(i).to_string(),
                    chunk_lines: None,
                    outdated: false,
                    document: crate::extract::is_document(path.value(i)),
                });
            }
        }
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(limit);
        Ok(hits)
    }
}
