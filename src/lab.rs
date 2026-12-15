use chrono::NaiveDateTime;
use std::path::Path;

use crate::engine::Evaluator;
use crate::error::Result;
use crate::model::*;
use crate::service::{
    CreatedStatement, KnowledgePatch, KnowledgeService, StatementService, UpdatedKnowledge,
};
use crate::storage::{ShelfManager, Storage};

/// Statistics returned by backfill operation.
#[derive(Debug)]
pub struct BackfillStats {
    pub created: usize,
    pub skipped: usize,
    pub errors: usize,
    /// Vectors dropped because the shelf no longer embeds those entries.
    pub cleared: usize,
}

/// What pointing a shelf at a local model did.
#[derive(Debug, PartialEq)]
pub enum Attached {
    /// shelf.toml now names the model, and the shelf was opened again with it. `kept` lists
    /// model settings shelf.toml already had, which may have been meant for another model.
    Configured {
        config: std::path::PathBuf,
        kept: Vec<String>,
    },
    /// The shelf already names the model.
    AlreadyConfigured,
    /// The shelf holds vectors of another model, which switching would strand; unchanged.
    HasVectors { config: std::path::PathBuf },
    /// The shelf embeds through a remote API; unchanged.
    Remote { config: std::path::PathBuf },
}

/// What works on a shelf, as `hypatia init` reports it.
#[derive(Debug)]
pub struct ShelfStatus {
    pub name: String,
    pub path: std::path::PathBuf,
    pub postgres: bool,
    /// What embeds the shelf's entries: a model name, shelf-directory files, or a remote API.
    pub embedder: String,
    /// Why semantic search is off, and how to turn it on; `None` when it is on.
    pub semantic_search_off: Option<String>,
    /// What stops vectors from being written although a model is there, and what to do.
    pub attention: Option<String>,
    pub debt: crate::storage::flush::EmbeddingDebt,
}

pub struct Lab {
    shelf_manager: ShelfManager,
}

impl Lab {
    pub fn new() -> Result<Self> {
        let shelf_manager = ShelfManager::new()?;
        Ok(Self { shelf_manager })
    }

    /// A lab over a given manager, so tests stay out of the real home directory.
    #[cfg(test)]
    pub(crate) fn from_manager(shelf_manager: ShelfManager) -> Self {
        Self { shelf_manager }
    }

    // --- Shelf operations ---

    pub fn connect_shelf(&mut self, path: &Path, name: Option<&str>) -> Result<String> {
        self.shelf_manager.connect(path, name)
    }

    pub fn disconnect_shelf(&mut self, name: &str) -> Result<()> {
        self.shelf_manager.disconnect(name)
    }

    /// Opens a registered shelf again; the error says why it cannot be opened.
    pub fn reopen_shelf(&mut self, name: &str) -> Result<()> {
        self.shelf_manager.reopen(name)
    }

    pub fn list_shelves(&self) -> Vec<(&str, &std::path::PathBuf, bool)> {
        self.shelf_manager.list()
    }

    pub fn export_shelf(&self, name: &str, dest: &Path) -> Result<()> {
        self.shelf_manager.export(name, dest)
    }

    pub fn import_shelf(&mut self, name: &str, source: &Path, reembed: bool) -> Result<()> {
        self.shelf_manager.import(name, source, reembed)
    }

    // --- JSE Query ---

    pub fn query(&mut self, shelf_name: &str, jse: &serde_json::Value) -> Result<QueryResult> {
        let shelf = self.shelf_manager.get_mut(shelf_name).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf_name}' is not connected"))
        })?;
        if uses_similar(jse) {
            shelf.flush_before_similar();
        }
        Evaluator::execute(jse, &*shelf)
    }

    // --- Knowledge CRUD ---

    pub fn create_knowledge(
        &mut self,
        shelf: &str,
        name: &str,
        content: Content,
    ) -> Result<Knowledge> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        let mut svc = KnowledgeService::new(shelf_ref);
        svc.create(name, content)
    }

    pub fn get_knowledge(&self, shelf: &str, name: &str) -> Result<Option<Knowledge>> {
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.backend.get_knowledge(name)
    }

    pub fn update_knowledge(
        &mut self,
        shelf: &str,
        name: &str,
        content: Content,
    ) -> Result<Knowledge> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        let mut svc = KnowledgeService::new(shelf_ref);
        svc.update(name, content)
    }

    /// Change only the fields a patch names; see [`KnowledgeService::patch`].
    pub fn patch_knowledge(
        &mut self,
        shelf: &str,
        name: &str,
        patch: &KnowledgePatch,
    ) -> Result<UpdatedKnowledge> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        KnowledgeService::new(shelf_ref).patch(name, patch)
    }

    pub fn delete_knowledge(&mut self, shelf: &str, name: &str) -> Result<()> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        let mut svc = KnowledgeService::new(shelf_ref);
        svc.delete(name)
    }

    // --- Statement CRUD ---

    /// Idempotent: an existing triple comes back unchanged with `created: false`.
    pub fn create_statement(
        &mut self,
        shelf: &str,
        key: &StatementKey,
        content: Content,
        tr_start: Option<NaiveDateTime>,
        tr_end: Option<NaiveDateTime>,
    ) -> Result<CreatedStatement> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        let mut svc = StatementService::new(shelf_ref);
        svc.create(key, content, tr_start, tr_end)
    }

    pub fn get_statement(&self, shelf: &str, key: &StatementKey) -> Result<Option<Statement>> {
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.backend.get_statement(key)
    }

    pub fn delete_statement(&mut self, shelf: &str, key: &StatementKey) -> Result<()> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        let mut svc = StatementService::new(shelf_ref);
        svc.delete(key)
    }

    // --- Search ---

    pub fn search(&self, shelf: &str, query: &str, opts: SearchOpts) -> Result<QueryResult> {
        if let Some(catalog) = opts.catalog.as_deref() {
            if catalog != "knowledge" && catalog != "statement" {
                return Err(crate::error::HypatiaError::Validation(format!(
                    "invalid catalog '{catalog}': must be 'knowledge', 'statement', or omitted for both"
                )));
            }
        }
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.execute_search(query, &opts)
    }

    // --- Content value enumeration ---

    /// Distinct values of an array content field (`scopes`, `tags`, …) on the
    /// shelf, with the number of entries carrying each, ordered by value.
    pub fn field_values(&self, shelf: &str, field: &str) -> Result<Vec<(String, i64)>> {
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.backend.field_values(field)
    }

    /// Whether any entry on the shelf carries `value` in `field`.
    pub fn field_value_exists(&self, shelf: &str, field: &str, value: &str) -> Result<bool> {
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.backend.field_value_exists(field, value)
    }

    // --- Similarity search ---

    pub fn similar(
        &mut self,
        shelf: &str,
        query: &str,
        target: &str,
        limit: i64,
    ) -> Result<QueryResult> {
        self.similar_where(shelf, query, target, limit, None)
    }

    /// [`similar`](Self::similar) among the entries that satisfy `condition`, a JSE
    /// filter applied to each target before it is ranked; see
    /// [`crate::engine::filter::similar_filter`] for the one the CLI builds.
    pub fn similar_where(
        &mut self,
        shelf: &str,
        query: &str,
        target: &str,
        limit: i64,
        condition: Option<&serde_json::Value>,
    ) -> Result<QueryResult> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.flush_before_similar();

        let opts = SearchOpts {
            catalog: None,
            offset: 0,
            limit,
            scope: None,
        };

        match target {
            "knowledge" => shelf_ref.similar_where(query, &opts, QueryTarget::Knowledge, condition),
            "statement" => shelf_ref.similar_where(query, &opts, QueryTarget::Statement, condition),
            "both" => {
                // Each search embeds the query, so check the filter against both
                // catalogs before either one runs.
                if let Some(condition) = condition {
                    for t in [QueryTarget::Knowledge, QueryTarget::Statement] {
                        shelf_ref.compile_filter(t, condition)?;
                    }
                }
                let mut knowledge_rows = shelf_ref
                    .similar_where(query, &opts, QueryTarget::Knowledge, condition)?
                    .rows;
                let mut statement_rows = shelf_ref
                    .similar_where(query, &opts, QueryTarget::Statement, condition)?
                    .rows;

                for row in &mut knowledge_rows {
                    row.insert(
                        "catalog".to_string(),
                        serde_json::Value::String("knowledge".to_string()),
                    );
                }
                for row in &mut statement_rows {
                    row.insert(
                        "catalog".to_string(),
                        serde_json::Value::String("statement".to_string()),
                    );
                }

                let mut all_rows = knowledge_rows;
                all_rows.extend(statement_rows);
                all_rows.sort_by(|a, b| {
                    let da = a
                        .get("distance")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(f64::MAX);
                    let db = b
                        .get("distance")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(f64::MAX);
                    da.partial_cmp(&db).unwrap_or(std::cmp::Ordering::Equal)
                });
                all_rows.truncate(limit as usize);
                Ok(QueryResult::new(all_rows))
            }
            _ => Err(crate::error::HypatiaError::Validation(format!(
                "invalid target '{target}': must be 'knowledge', 'statement', or 'both'"
            ))),
        }
    }

    /// The shelf's embedding debt: what is pending, since when, and why it may be stuck.
    pub fn embedding_debt(&self, shelf: &str) -> Result<crate::storage::flush::EmbeddingDebt> {
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.embedding_debt()
    }

    /// When a command on `shelf` begins: pays embedding debt that has waited too long.
    pub fn flush_if_overdue(&mut self, shelf: &str) -> Result<()> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        shelf_ref.flush_if_overdue()
    }

    /// Points `shelf` at the local model `model` by naming it in the shelf's shelf.toml, and
    /// opens the shelf again so it takes effect. A shelf holding vectors of another model, or
    /// embedding through a remote API, is only reported on. Comments and other settings in
    /// shelf.toml are kept.
    pub fn attach_model(&mut self, shelf: &str, model: &str) -> Result<Attached> {
        let dir = self
            .shelf_manager
            .list()
            .into_iter()
            .find(|(name, _, _)| *name == shelf)
            .map(|(_, path, _)| path.clone())
            .ok_or_else(|| {
                crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not registered"))
            })?;
        let config = dir.join("shelf.toml");
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        if shelf_ref.settings.embedding.provider == crate::embedding::config::ProviderKind::Remote {
            return Ok(Attached::Remote { config });
        }
        let original = match std::fs::read_to_string(&config) {
            Ok(text) => Some(text),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e.into()),
        };
        // Never echo the file: it may hold a PostgreSQL connection string.
        let mut document: toml_edit::DocumentMut = original
            .as_deref()
            .unwrap_or_default()
            .parse()
            .map_err(|e: toml_edit::TomlError| {
                crate::error::HypatiaError::Config(format!("invalid shelf.toml: {}", e.message()))
            })?;
        let current = document
            .get("embedding")
            .and_then(|embedding| embedding.get("model"))
            .and_then(|model| model.as_str());
        if current == Some(model) {
            return Ok(Attached::AlreadyConfigured);
        }
        let backend = &shelf_ref.backend;
        if backend.embedding_row_count("knowledge")? + backend.embedding_row_count("statement")? > 0
        {
            return Ok(Attached::HasVectors { config });
        }
        if document
            .get("embedding")
            .is_some_and(|embedding| !embedding.is_table_like())
        {
            return Err(crate::error::HypatiaError::Config(
                "shelf.toml: embedding must be a table".into(),
            ));
        }
        if document.get("embedding").is_none() {
            // A section of its own, where instructions tell users to add settings.
            document["embedding"] = toml_edit::table();
        }
        document["embedding"]["model"] = toml_edit::value(model);
        if let Some(embedding) = document["embedding"].as_table_like_mut() {
            // `model` takes their place; left behind they would still change the identity.
            embedding.remove("model_path");
            embedding.remove("tokenizer_path");
        }
        let kept: Vec<String> = ["dimensions", "pooling", "max_seq_length"]
            .into_iter()
            .filter(|key| document["embedding"].get(key).is_some())
            .map(String::from)
            .collect();
        write_atomically(&config, &document.to_string())?;
        if let Err(e) = self.shelf_manager.reopen(shelf) {
            // Put the shelf back as it was, and say so if even that fails.
            let restored = match &original {
                Some(text) => write_atomically(&config, text),
                None => std::fs::remove_file(&config).map_err(Into::into),
            }
            .and_then(|()| self.shelf_manager.reopen(shelf));
            return Err(match restored {
                Ok(()) => e,
                Err(restore) => crate::error::HypatiaError::Config(format!(
                    "{e}; restoring {} failed too: {restore}",
                    config.display()
                )),
            });
        }
        Ok(Attached::Configured { config, kept })
    }

    /// What works on `shelf`, for `hypatia init`.
    pub fn shelf_status(&self, shelf: &str) -> Result<ShelfStatus> {
        let shelf_ref = self.shelf_manager.get(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        let embedding = &shelf_ref.settings.embedding;
        let embedder = match embedding.provider {
            crate::embedding::config::ProviderKind::Remote => {
                format!("the remote API model {}", embedding.remote.api_model)
            }
            crate::embedding::config::ProviderKind::Local => {
                embedding.model.clone().unwrap_or_else(|| {
                    format!("the model at {}", embedding.local.model_path.display())
                })
            }
        };
        let debt = shelf_ref.embedding_debt()?;
        // Only reported once semantic search is on; until then the way to turn it on comes first.
        let attention = match shelf_ref.backend.identity_mismatch() {
            // Its message already ends with the command that recovers the shelf.
            Some(mismatch) => Some(mismatch.to_string()),
            None => debt.blocked.as_ref().map(|blocked| blocked.message.clone()),
        };
        Ok(ShelfStatus {
            name: shelf.to_string(),
            path: shelf_ref.id.path.clone(),
            postgres: shelf_ref.settings.storage.backend
                == crate::storage::settings::BackendKind::Pgvector,
            embedder,
            semantic_search_off: shelf_ref.semantic_search_off(),
            attention,
            debt,
        })
    }

    // --- Archive files ---

    /// Store a file in the shelf's archives/ directory.
    /// `dest_relative` is the target path relative to archives/ (e.g., "euclid/fig1.png").
    /// Returns the absolute path of the stored file.
    pub fn store_archive(
        &self,
        shelf: &str,
        src: &Path,
        dest_relative: &str,
    ) -> Result<std::path::PathBuf> {
        let archives_dir = self.shelf_manager.archives_path(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        let dest = archives_dir.join(checked_archive_path(dest_relative)?);
        if let Some(parent) = dest.parent() {
            std::fs::create_dir_all(parent)?;
            // The name is clean, but a symlink already inside the archives could still lead out.
            let outside = !parent
                .canonicalize()?
                .starts_with(archives_dir.canonicalize()?)
                || dest
                    .symlink_metadata()
                    .is_ok_and(|m| m.file_type().is_symlink());
            if outside {
                return Err(crate::error::HypatiaError::Validation(format!(
                    "archive name leads outside the shelf's archives: '{dest_relative}'"
                )));
            }
        }
        std::fs::copy(src, &dest)?;
        Ok(dest)
    }

    /// Get the absolute path for an archive file by its relative path.
    pub fn get_archive_path(&self, shelf: &str, relative_path: &str) -> Option<std::path::PathBuf> {
        let archives_dir = self.shelf_manager.archives_path(shelf)?;
        let full = archives_dir.join(checked_archive_path(relative_path).ok()?);
        let inside = full
            .canonicalize()
            .ok()?
            .starts_with(archives_dir.canonicalize().ok()?);
        inside.then_some(full)
    }

    /// List all archive files in the shelf's archives/ directory (relative paths).
    pub fn list_archives(&self, shelf: &str) -> Result<Vec<String>> {
        let archives_dir = self.shelf_manager.archives_path(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        if !archives_dir.exists() {
            return Ok(Vec::new());
        }
        let mut results = Vec::new();
        list_archives_recursive(&archives_dir, &archives_dir, &mut results)?;
        results.sort();
        Ok(results)
    }

    // --- Backfill ---

    /// Generate embedding vectors for all entries that don't have one yet.
    /// Idempotent: entries that already have vectors are skipped.
    pub fn backfill_vectors(&mut self, shelf: &str) -> Result<BackfillStats> {
        self.backfill_vectors_with_reembed(shelf, false)
    }

    /// Embeds at most `limit` pending entries of a shelf, newest first, for callers that must
    /// not hold the process for a whole backfill: the MCP server answers one request at a
    /// time. Checks what `backfill` checks first, and records the attempt as it does.
    pub fn backfill_batch(
        &mut self,
        shelf: &str,
        limit: usize,
    ) -> Result<crate::storage::flush::FlushStats> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;
        if let Some(off) = shelf_ref.semantic_search_off_error() {
            return Err(off);
        }
        if let Some(mismatch) = shelf_ref.backend.identity_mismatch() {
            return Err(mismatch.to_error());
        }
        // `flush_pending` returns empty stats while vectors are blocked. Say why instead: a caller
        // told to call again while debt remains would otherwise loop.
        if !shelf_ref.embedder.is_available() {
            // The model is there but failed to load earlier in this process: embedding says why.
            return Err(shelf_ref.embedder.embed("").err().unwrap_or_else(|| {
                crate::error::HypatiaError::ModelUnavailable(
                    "the embedding model is unavailable".to_string(),
                )
            }));
        }
        if let Some(blocked) = shelf_ref.vectors_blocked()? {
            return Err(crate::error::HypatiaError::Config(blocked.message));
        }
        let stats = shelf_ref.flush_pending(limit)?;
        if stats.installed + stats.skipped + stats.failed > 0 {
            // Bookkeeping only: the vectors are in, so a failure here must not fail the batch.
            if let Err(e) = shelf_ref.record_backfill(stats.installed, stats.failed) {
                eprintln!("warning: backfill bookkeeping failed: {e}");
            }
        }
        Ok(stats)
    }

    /// Drops every loaded local model, so a long-lived process holds none between requests.
    pub fn release_embedders(&mut self) {
        for shelf in self.shelf_manager.open_shelves_mut() {
            shelf.embedder.release();
        }
    }

    pub fn backfill_vectors_with_reembed(
        &mut self,
        shelf: &str,
        reembed: bool,
    ) -> Result<BackfillStats> {
        let shelf_ref = self.shelf_manager.get_mut(shelf).ok_or_else(|| {
            crate::error::HypatiaError::Shelf(format!("shelf '{shelf}' is not connected"))
        })?;

        // Before the model guards, because taking entries out of the vector index needs no
        // model: a shelf whose `skip_tags` grew after its model went away would otherwise
        // have no way to drop the vectors the old rule left behind. What it settles stands
        // even when a guard below then refuses the embedding half of the job.
        let cleared = shelf_ref.backend.clear_skipped_embeddings()?;

        // Without a usable model nothing below can run, re-embedding included: say how to
        // set one up first.
        if let Some(off) = shelf_ref.semantic_search_off_error() {
            return Err(off);
        }
        if !reembed && let Some(m) = shelf_ref.backend.identity_mismatch() {
            return Err(m.to_error());
        }
        if !shelf_ref.embedder.is_available() {
            // The model is there but failed to load earlier in this process: embedding says why.
            return Err(shelf_ref.embedder.embed("").err().unwrap_or_else(|| {
                crate::error::HypatiaError::ModelUnavailable(
                    "the embedding model is unavailable".to_string(),
                )
            }));
        }

        if !reembed
            && !shelf_ref.backend.embeddings_identified()?
            && shelf_ref.backend.embedding_row_count("knowledge")?
                + shelf_ref.backend.embedding_row_count("statement")?
                > 0
        {
            return Err(crate::error::HypatiaError::Config(format!(
                "legacy vector identity is unknown; run `hypatia backfill --reembed -s {shelf}` explicitly"
            )));
        }
        if reembed {
            if !shelf_ref.settings.embedding.model_identity_trusted {
                return Err(crate::error::HypatiaError::Config(
                    "re-embedding requires an identifiable configured model".into(),
                ));
            }
            let metadata = crate::storage::transfer::EmbeddingMetadata {
                model: shelf_ref.settings.embedding.model_identity().into(),
                dimensions: shelf_ref.settings.embedding.dimensions(),
                metric: "cosine".into(),
            };
            shelf_ref.backend.reset_embeddings(&metadata)?;
        }
        let mut stats = BackfillStats {
            created: 0,
            skipped: 0,
            errors: 0,
            cleared,
        };

        for catalog in ["knowledge", "statement"] {
            stats.skipped += shelf_ref.backend.embedding_row_count(catalog)?;
            let mut after: Option<String> = None;
            loop {
                let page = shelf_ref
                    .backend
                    .missing_embeddings(catalog, after.as_deref(), 128)?;
                let Some((last, _, _)) = page.last() else {
                    break;
                };
                after = Some(last.clone());
                // One batch per page: a single request (remote) or a few forward passes (local).
                let texts: Vec<String> = page
                    .iter()
                    .map(|(key, content, _)| content.embedding_text(key))
                    .collect();
                let texts: Vec<&str> = texts.iter().map(String::as_str).collect();
                let mut vectors = shelf_ref.embedder.embed_batch(&texts).into_iter();
                for (key, _, version) in page {
                    // A provider returning too few results must not silently drop rows.
                    let vector = vectors.next().unwrap_or_else(|| {
                        Err(crate::error::HypatiaError::Embedding(
                            "provider returned too few vectors".into(),
                        ))
                    });
                    match vector.and_then(|v| {
                        shelf_ref
                            .backend
                            .install_embedding(catalog, &key, version, &v)
                    }) {
                        Ok(true) => stats.created += 1,
                        Ok(false) => stats.skipped += 1,
                        Err(e) => {
                            eprintln!("backfill {catalog}/{key}: {e}");
                            stats.errors += 1;
                        }
                    }
                }
            }
        }
        shelf_ref.rebuild_vector_indexes()?;
        // Bookkeeping only: the vectors are in, so a failure here must not fail the backfill.
        if let Err(e) = shelf_ref
            .settle_pending()
            .and_then(|_| shelf_ref.record_backfill(stats.created, stats.errors))
        {
            eprintln!("warning: could not update embedding bookkeeping: {e}");
        }

        Ok(stats)
    }
}

/// Replaces a file in one step, so a crash never leaves it half written or empty. Its
/// permissions are kept (shelf.toml may hold a database password), and a symbolic link is
/// followed to the file it names.
fn write_atomically(path: &Path, text: &str) -> Result<()> {
    let target = if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink())
    {
        std::fs::canonicalize(path)?
    } else {
        path.to_path_buf()
    };
    let dir = target.parent().unwrap_or(Path::new("."));
    let mut temporary = tempfile::NamedTempFile::new_in(dir)?;
    if let Ok(meta) = std::fs::metadata(&target) {
        temporary.as_file().set_permissions(meta.permissions())?;
    }
    std::io::Write::write_all(temporary.as_file_mut(), text.as_bytes())?;
    temporary.as_file().sync_all()?;
    temporary.persist(&target).map_err(|e| e.error)?;
    Ok(())
}

/// An archive name must stay inside the shelf's archives directory: plain path components
/// only, with no `.`, `..`, root or drive prefix, which is also the rule export enforces on
/// archive references. Names used to be joined unchecked, so `/Users/me/.zshrc` or `../../x`
/// wrote outside the shelf; over MCP a name is model output.
fn checked_archive_path(relative: &str) -> Result<&Path> {
    use std::path::Component;
    let path = Path::new(relative);
    let inside = path.components().all(|c| matches!(c, Component::Normal(_)))
        && path.components().next().is_some();
    if inside {
        Ok(path)
    } else {
        Err(crate::error::HypatiaError::Validation(format!(
            "archive name must be a relative path inside the shelf's archives: '{relative}'"
        )))
    }
}

/// Whether a JSE expression contains a `$similar` operator anywhere.
pub fn uses_similar(jse: &serde_json::Value) -> bool {
    match jse {
        serde_json::Value::Array(items) => {
            // An operator takes an argument; a lone "$similar" is data.
            (items.len() > 1 && items[0].as_str() == Some("$similar"))
                || items.iter().any(uses_similar)
        }
        serde_json::Value::Object(fields) => fields.values().any(uses_similar),
        _ => false,
    }
}

#[cfg(test)]
mod backfill_tests {
    use super::*;
    use crate::embedding::EmbeddingProvider;
    /// Records every batch size; rejects texts containing "bad".
    struct Batching {
        batches: std::rc::Rc<std::cell::RefCell<Vec<usize>>>,
    }
    impl EmbeddingProvider for Batching {
        fn embed(&self, text: &str) -> Result<Vec<f32>> {
            if text.contains("bad") {
                Err(crate::error::HypatiaError::Embedding("rejected".into()))
            } else {
                Ok(vec![1., 0., 0.])
            }
        }
        fn embed_batch(&self, texts: &[&str]) -> Vec<Result<Vec<f32>>> {
            self.batches.borrow_mut().push(texts.len());
            texts.iter().map(|t| self.embed(t)).collect()
        }
        fn dimensions(&self) -> usize {
            3
        }
        fn is_available(&self) -> bool {
            true
        }
    }
    #[test]
    fn status_and_similar_say_how_to_turn_semantic_search_on() {
        let home = tempfile::tempdir().unwrap();
        let bare = tempfile::tempdir().unwrap();
        let named = tempfile::tempdir().unwrap();
        std::fs::write(
            named.path().join("shelf.toml"),
            "[embedding]\nmodel = 'org/missing'\ndimensions = 3\n",
        )
        .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(bare.path(), Some("bare")).unwrap();
        manager.connect(named.path(), Some("named")).unwrap();
        let mut lab = Lab {
            shelf_manager: manager,
        };
        lab.create_knowledge("bare", "k", Content::new("x"))
            .unwrap();

        // No model at all: install the default one, or configure a remote API.
        let status = lab.shelf_status("bare").unwrap();
        let off = status.semantic_search_off.clone().unwrap();
        assert!(
            off.contains("hypatia model install BAAI/bge-m3 -s bare"),
            "{off}"
        );
        assert_eq!((status.debt.pending_knowledge, status.postgres), (1, false));
        let err = lab
            .similar("bare", "x", "knowledge", 5)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("semantic search is off") && err.contains("model install"),
            "{err}"
        );

        // A named model that is not installed: install that one.
        let off = lab
            .shelf_status("named")
            .unwrap()
            .semantic_search_off
            .unwrap();
        assert!(
            off.contains("`hypatia model install org/missing -s named`"),
            "{off}"
        );
        assert_eq!(lab.shelf_status("named").unwrap().embedder, "org/missing");

        // Legacy paths that point nowhere: name the files, not the default model.
        let legacy = tempfile::tempdir().unwrap();
        std::fs::write(
            legacy.path().join("shelf.toml"),
            "[embedding]\nmodel_path = '/nonexistent/m.onnx'\ndimensions = 3\n",
        )
        .unwrap();
        lab.connect_shelf(legacy.path(), Some("legacy")).unwrap();
        let off = lab
            .shelf_status("legacy")
            .unwrap()
            .semantic_search_off
            .unwrap();
        assert!(
            off.starts_with("embedding model files not found: /nonexistent/m.onnx"),
            "{off}"
        );

        // A remote API without its key: name the variable.
        let remote = tempfile::tempdir().unwrap();
        std::fs::write(
            remote.path().join("shelf.toml"),
            "[embedding]\nprovider = 'remote'\napi_key_env = 'HYPATIA_TEST_KEY_THAT_IS_NEVER_SET'\ndimensions = 3\n",
        )
        .unwrap();
        lab.connect_shelf(remote.path(), Some("remote")).unwrap();
        let off = lab
            .shelf_status("remote")
            .unwrap()
            .semantic_search_off
            .unwrap();
        assert!(
            off.ends_with("environment variable HYPATIA_TEST_KEY_THAT_IS_NEVER_SET"),
            "{off}"
        );

        // A model that works turns it on.
        lab.shelf_manager.get_mut("named").unwrap().embedder = Box::new(Fixed { fail: false });
        let status = lab.shelf_status("named").unwrap();
        assert_eq!((status.semantic_search_off, status.attention), (None, None));
    }
    #[test]
    fn backfill_embeds_a_page_per_batch_and_isolates_failures() {
        let home = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("shelf.toml"),
            "[embedding]\nmodel='hypatia-contract-test'\ndimensions=3\n",
        )
        .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: true });
        let mut lab = Lab {
            shelf_manager: manager,
        };
        for i in 0..130 {
            let data = if i == 7 {
                "bad".to_string()
            } else {
                format!("entry {i}")
            };
            lab.create_knowledge("test", &format!("k{i:03}"), Content::new(&data))
                .unwrap();
        }
        let batches = std::rc::Rc::new(std::cell::RefCell::new(Vec::new()));
        lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Batching {
            batches: batches.clone(),
        });
        let stats = lab.backfill_vectors("test").unwrap();
        assert_eq!((stats.created, stats.errors), (129, 1));
        assert_eq!(*batches.borrow(), [128, 2]);
        let debt = lab.embedding_debt("test").unwrap();
        assert_eq!(debt.pending_knowledge, 1);
        assert!(
            debt.pending_since.is_some(),
            "the failed entry is still owed"
        );
    }
    struct Fixed {
        fail: bool,
    }
    impl EmbeddingProvider for Fixed {
        fn embed(&self, _: &str) -> Result<Vec<f32>> {
            if self.fail {
                Err(crate::error::HypatiaError::Embedding(
                    "test network failure".into(),
                ))
            } else {
                Ok(vec![1., 0., 0.])
            }
        }
        fn dimensions(&self) -> usize {
            3
        }
        fn is_available(&self) -> bool {
            true
        }
    }
    /// A provider whose model failed to load; counts `release` calls.
    struct Released {
        releases: std::rc::Rc<std::cell::Cell<usize>>,
    }
    impl EmbeddingProvider for Released {
        fn embed(&self, _: &str) -> Result<Vec<f32>> {
            Err(crate::error::HypatiaError::ModelUnavailable(
                "model failed to load".into(),
            ))
        }
        fn dimensions(&self) -> usize {
            3
        }
        fn is_available(&self) -> bool {
            false
        }
        fn release(&self) {
            self.releases.set(self.releases.get() + 1);
        }
    }

    fn contract_lab(dir: &tempfile::TempDir, home: &tempfile::TempDir) -> Lab {
        std::fs::write(
            dir.path().join("shelf.toml"),
            "[embedding]\nmodel='hypatia-contract-test'\ndimensions=3\n",
        )
        .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        Lab {
            shelf_manager: manager,
        }
    }

    #[test]
    fn a_blocked_backfill_batch_says_why_instead_of_reporting_nothing() {
        let (home, dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut lab = contract_lab(&dir, &home);
        let releases = std::rc::Rc::new(std::cell::Cell::new(0));
        lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Released {
            releases: releases.clone(),
        });
        lab.create_knowledge("test", "k", Content::new("x"))
            .unwrap();
        let err = lab.backfill_batch("test", 8).unwrap_err().to_string();
        assert!(err.contains("model unavailable"), "{err}");
        lab.release_embedders();
        assert_eq!(releases.get(), 1);
    }

    /// Counts every text the shelf asks it to embed, so a write that costs a forward pass
    /// cannot go unnoticed.
    struct Counting(std::rc::Rc<std::cell::Cell<usize>>);
    impl EmbeddingProvider for Counting {
        fn embed(&self, _: &str) -> Result<Vec<f32>> {
            self.0.set(self.0.get() + 1);
            Ok(vec![1., 0., 0.])
        }
        fn embed_batch(&self, texts: &[&str]) -> Vec<Result<Vec<f32>>> {
            texts.iter().map(|t| self.embed(t)).collect()
        }
        fn dimensions(&self) -> usize {
            3
        }
        fn is_available(&self) -> bool {
            true
        }
    }

    #[test]
    fn an_entry_that_declines_embedding_costs_no_forward_pass_and_no_backfill() {
        let (home, dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        std::fs::write(
            dir.path().join("shelf.toml"),
            "[embedding]\nmodel='hypatia-contract-test'\ndimensions=3\ndefer=false\n",
        )
        .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        let mut lab = Lab {
            shelf_manager: manager,
        };
        let embeds = std::rc::Rc::new(std::cell::Cell::new(0));
        lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Counting(embeds.clone()));
        // What one step cost, so a query's own embedding never counts as a write's.
        let cost = |lab: &mut Lab, step: &mut dyn FnMut(&mut Lab)| {
            let before = embeds.get();
            step(lab);
            embeds.get() - before
        };

        assert_eq!(
            cost(&mut lab, &mut |lab| {
                lab.create_knowledge(
                    "test",
                    "msg-1",
                    Content::new("a turn of dialogue").with_embed(Some(false)),
                )
                .unwrap();
                lab.create_statement(
                    "test",
                    &StatementKey::new("msg-1", "in", "session-1"),
                    Content::new("").with_embed(Some(false)),
                    None,
                    None,
                )
                .unwrap();
            }),
            0,
            "a declined write is never embedded"
        );
        let debt = lab.embedding_debt("test").unwrap();
        assert_eq!((debt.pending_knowledge, debt.pending_statement), (0, 0));
        assert_eq!(debt.pending_since, None);

        // An entry that does want one still gets it, on the same write.
        assert_eq!(
            cost(&mut lab, &mut |lab| {
                lab.create_knowledge("test", "fact", Content::new("distilled"))
                    .unwrap();
            }),
            1
        );
        let stats = lab.backfill_vectors("test").unwrap();
        assert_eq!((stats.created, stats.errors, stats.cleared), (0, 0, 0));
        assert_eq!(
            lab.similar("test", "dialogue", "both", 10)
                .unwrap()
                .rows
                .len(),
            1,
            "the declined entries are not semantic search targets"
        );

        // Asking for it back is a content change, so the entry is embedded like any other.
        let patch = KnowledgePatch {
            embed: Some(true),
            ..Default::default()
        };
        let mut changed = false;
        assert_eq!(
            cost(&mut lab, &mut |lab| {
                changed = lab
                    .patch_knowledge("test", "msg-1", &patch)
                    .unwrap()
                    .changed;
            }),
            1
        );
        assert!(changed);
        assert_eq!(
            cost(&mut lab, &mut |lab| {
                changed = lab
                    .patch_knowledge("test", "msg-1", &patch)
                    .unwrap()
                    .changed;
            }),
            0,
            "asking again changes nothing"
        );
        assert!(!changed);
    }

    #[test]
    fn skip_tags_keeps_a_whole_layer_out_and_backfill_takes_back_what_it_gave() {
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("shelf.toml");
        let base = "[embedding]\nmodel='hypatia-contract-test'\ndimensions=3\ndefer=false\n";
        std::fs::write(&config, base).unwrap();
        // A fresh registry each time: the same shelf directory, opened again as the shelf.
        let open = |dir: &tempfile::TempDir| {
            let home = tempfile::tempdir().unwrap();
            let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
            manager.connect(dir.path(), Some("test")).unwrap();
            let mut lab = Lab {
                shelf_manager: manager,
            };
            lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: false });
            (lab, home)
        };
        let vectors = |lab: &Lab| {
            lab.shelf_manager
                .get("test")
                .unwrap()
                .backend
                .embedding_row_count("knowledge")
                .unwrap()
        };

        // Written while the shelf still embedded messages.
        let (mut lab, home) = open(&dir);
        for (name, tag) in [("msg-1", "message"), ("msg-2", "message"), ("fact", "note")] {
            lab.create_knowledge("test", name, Content::new(name).with_tags(vec![tag.into()]))
                .unwrap();
        }
        assert_eq!(vectors(&lab), 3);
        drop((lab, home));

        // The shelf now skips them. New writes cost nothing, and backfill takes the vectors
        // the old rule left behind out of the index.
        std::fs::write(&config, format!("{base}skip_tags=['message']\n")).unwrap();
        let (mut lab, _home) = open(&dir);
        lab.create_knowledge(
            "test",
            "msg-3",
            Content::new("msg-3").with_tags(vec!["message".into()]),
        )
        .unwrap();
        assert_eq!(lab.embedding_debt("test").unwrap().pending_knowledge, 0);
        // Until backfill runs, the vectors written under the old rule are still there and
        // still found. That window is what `hypatia backfill` closes, and the README says so.
        assert_eq!(
            lab.similar("test", "anything", "knowledge", 10)
                .unwrap()
                .rows
                .len(),
            3,
            "a changed skip_tags does not retract vectors on its own"
        );
        let stats = lab.backfill_vectors("test").unwrap();
        assert_eq!((stats.created, stats.cleared, stats.errors), (0, 2, 0));
        assert_eq!(vectors(&lab), 1);
        assert_eq!(
            lab.similar("test", "anything", "knowledge", 10)
                .unwrap()
                .rows
                .len(),
            1,
            "only the distilled entry is a semantic search target"
        );
        // Full-text search still finds every message: only the vector index excludes them.
        assert_eq!(
            lab.search("test", "msg", SearchOpts::default())
                .unwrap()
                .rows
                .len(),
            3
        );
        // Nothing left to take back, and the rule holds across a second pass.
        assert_eq!(lab.backfill_vectors("test").unwrap().cleared, 0);

        // Settling what is stored needs no model, so a shelf that lost one can still take
        // its old vectors out: the error is about the embedding half of the job only.
        drop(lab);
        std::fs::write(&config, format!("{base}skip_tags=['note']\n")).unwrap();
        let home = tempfile::tempdir().unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        let mut lab = Lab {
            shelf_manager: manager,
        };
        assert!(
            lab.backfill_vectors("test")
                .unwrap_err()
                .to_string()
                .contains("semantic search is off"),
            "a shelf with no model cannot embed"
        );
        assert_eq!(
            vectors(&lab),
            0,
            "but it can still drop what it must not keep"
        );
        drop((lab, home));
        std::fs::write(&config, format!("{base}skip_tags=['message']\n")).unwrap();
        let (mut lab, _home) = open(&dir);
        assert_eq!(lab.backfill_vectors("test").unwrap().created, 1);

        // Taking the rule away again is the same story in reverse: each row carries the
        // answer it was written with, so nothing is owed until a backfill settles them.
        drop(lab);
        std::fs::write(&config, base).unwrap();
        let (mut lab, _home) = open(&dir);
        assert_eq!(lab.embedding_debt("test").unwrap().pending_knowledge, 0);
        let stats = lab.backfill_vectors("test").unwrap();
        assert_eq!((stats.created, stats.cleared), (3, 0));
        assert_eq!(vectors(&lab), 4);
    }

    #[test]
    fn a_backfill_batch_embeds_at_most_its_limit() {
        let (home, dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let mut lab = contract_lab(&dir, &home);
        lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: false });
        for name in ["a", "b", "c"] {
            lab.create_knowledge("test", name, Content::new(name))
                .unwrap();
        }
        let pending = lab.embedding_debt("test").unwrap().pending_knowledge;
        let stats = lab.backfill_batch("test", 2).unwrap();
        assert_eq!(stats.installed, pending.min(2));
        assert_eq!(
            lab.embedding_debt("test").unwrap().pending_knowledge,
            pending - stats.installed
        );
    }

    #[test]
    fn archive_names_cannot_leave_the_archives_directory() {
        let (home, dir) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let lab = contract_lab(&dir, &home);
        let src = home.path().join("src.txt");
        std::fs::write(&src, "x").unwrap();
        for bad in [
            "../escape.txt",
            "/tmp/abs.txt",
            "",
            ".",
            "a/../../b",
            "./notes/a.txt",
        ] {
            assert!(lab.store_archive("test", &src, bad).is_err(), "{bad}");
            assert!(lab.get_archive_path("test", bad).is_none(), "{bad}");
        }
        let stored = lab.store_archive("test", &src, "notes/a.txt").unwrap();
        assert!(stored.ends_with("notes/a.txt") && stored.exists());
        assert!(lab.get_archive_path("test", "notes/a.txt").is_some());
        #[cfg(unix)]
        {
            let archives = lab.shelf_manager.archives_path("test").unwrap();
            std::os::unix::fs::symlink(home.path(), archives.join("link")).unwrap();
            assert!(lab.store_archive("test", &src, "link/out.txt").is_err());
            assert!(!home.path().join("out.txt").exists());
            assert!(lab.get_archive_path("test", "link/src.txt").is_none());
        }
    }

    #[test]
    fn saved_content_survives_provider_failure_and_existing_backfill_repairs_it() {
        let home = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("shelf.toml"),
            "[embedding]\nmodel='hypatia-contract-test'\ndimensions=3\n",
        )
        .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: true });
        let mut lab = Lab {
            shelf_manager: manager,
        };
        assert_eq!(
            lab.create_knowledge("test", "key", Content::new("saved"))
                .unwrap()
                .content
                .data,
            "saved"
        );
        let key = StatementKey::new("a", "r", "b");
        lab.create_statement("test", &key, Content::new("edge"), None, None)
            .unwrap();
        assert_eq!(lab.backfill_vectors("test").unwrap().errors, 2);
        lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: false });
        assert_eq!(lab.backfill_vectors("test").unwrap().created, 2);
        assert_eq!(lab.backfill_vectors("test").unwrap().skipped, 2);
        let legacy = crate::storage::SqliteStore::open(&dir.path().join("hypatia.sqlite")).unwrap();
        legacy
            .conn()
            .execute("DELETE FROM meta WHERE k='embedding_metadata'", [])
            .unwrap();
        // Both hints name the shelf: without `-s`, backfill would rebuild the default one.
        let attention = lab.shelf_status("test").unwrap().attention.unwrap();
        assert!(
            attention.contains("`hypatia backfill --reembed -s test`"),
            "{attention}"
        );
        let err = lab.backfill_vectors("test").unwrap_err().to_string();
        assert!(
            err.contains("`hypatia backfill --reembed -s test`"),
            "{err}"
        );
        assert_eq!(
            lab.backfill_vectors_with_reembed("test", true)
                .unwrap()
                .created,
            2
        );
        lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: true });
        lab.update_knowledge("test", "key", Content::new("new saved"))
            .unwrap();
        assert_eq!(
            lab.get_knowledge("test", "key")
                .unwrap()
                .unwrap()
                .content
                .data,
            "new saved"
        );
        assert_eq!(
            lab.shelf_manager
                .get("test")
                .unwrap()
                .backend
                .embedding_row_count("knowledge")
                .unwrap(),
            0
        );
    }
    #[test]
    fn changed_model_opens_degraded_until_reembed() {
        let home = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let write_model = |model: &str| {
            std::fs::write(
                dir.path().join("shelf.toml"),
                format!("[embedding]\nmodel='{model}'\ndimensions=3\n"),
            )
            .unwrap()
        };
        let open = || {
            let mut lab = Lab {
                shelf_manager: ShelfManager::with_home(home.path().into()).unwrap(),
            };
            lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: false });
            lab
        };
        let mismatched = |lab: &Lab| {
            lab.shelf_manager
                .get("test")
                .unwrap()
                .backend
                .identity_mismatch()
                .is_some()
        };
        let vectors = |lab: &Lab| {
            lab.shelf_manager
                .get("test")
                .unwrap()
                .backend
                .embedding_row_count("knowledge")
                .unwrap()
        };
        write_model("model-a");
        ShelfManager::with_home(home.path().into())
            .unwrap()
            .connect(dir.path(), Some("test"))
            .unwrap();

        // Without vectors a new model simply rebinds.
        write_model("model-b");
        let mut lab = open();
        assert!(!mismatched(&lab));
        lab.create_knowledge("test", "kept", Content::new("saved"))
            .unwrap();
        lab.backfill_vectors("test").unwrap();
        assert_eq!(vectors(&lab), 1);
        drop(lab);

        // With vectors a different model still opens: CRUD works, vectors are refused.
        write_model("model-c");
        let mut lab = open();
        assert!(mismatched(&lab));
        assert_eq!(
            lab.get_knowledge("test", "kept")
                .unwrap()
                .unwrap()
                .content
                .data,
            "saved"
        );
        lab.create_knowledge("test", "added", Content::new("while degraded"))
            .unwrap();
        assert_eq!(vectors(&lab), 1, "no vectors from a second model");
        let refused = [
            lab.similar("test", "saved", "knowledge", 5).err().unwrap(),
            lab.query(
                "test",
                &serde_json::json!(["$knowledge", ["$similar", "saved"]]),
            )
            .err()
            .unwrap(),
            lab.backfill_vectors("test").err().unwrap(),
        ];
        for err in refused {
            assert!(err.to_string().contains("--reembed"), "{err}");
        }
        drop(lab);

        // A changed model that is not installed: installing it comes before re-embedding.
        write_model("org/missing");
        let mut unusable = Lab {
            shelf_manager: ShelfManager::with_home(home.path().into()).unwrap(),
        };
        let refused = [
            unusable
                .similar("test", "saved", "knowledge", 5)
                .err()
                .unwrap(),
            unusable
                .backfill_vectors_with_reembed("test", true)
                .err()
                .unwrap(),
        ];
        for err in refused {
            assert!(
                err.to_string()
                    .contains("`hypatia model install org/missing -s test`"),
                "{err}"
            );
        }
        drop(unusable);
        write_model("model-c");
        let mut lab = open();

        // An explicit reembed rebuilds every vector under the new identity.
        assert_eq!(
            lab.backfill_vectors_with_reembed("test", true)
                .unwrap()
                .created,
            2
        );
        assert!(!mismatched(&lab));
        assert_eq!(lab.embedding_debt("test").unwrap().pending_since, None);
        assert_eq!(
            lab.similar("test", "saved", "knowledge", 5)
                .unwrap()
                .rows
                .len(),
            2
        );
        drop(lab);
        assert!(!mismatched(&open()));
    }
    #[test]
    fn vectors_are_never_written_under_an_unknown_identity() {
        let home = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        // No model name and no model files: the identity is only a placeholder. Embedding on
        // write checks the synchronous path; the flush below checks the deferred one.
        std::fs::write(
            dir.path().join("shelf.toml"),
            "[embedding]\ndimensions=3\ndefer=false\n",
        )
        .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: false });
        let mut lab = Lab {
            shelf_manager: manager,
        };
        lab.create_knowledge("test", "k", Content::new("x"))
            .unwrap();
        let shelf = lab.shelf_manager.get_mut("test").unwrap();
        assert_eq!(shelf.flush_pending(128).unwrap().installed, 0);
        assert_eq!(shelf.backend.embedding_row_count("knowledge").unwrap(), 0);
    }
    #[test]
    fn semantic_reads_embed_recent_local_writes_first() {
        let home = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(
            dir.path().join("shelf.toml"),
            "[embedding]\nmodel='hypatia-contract-test'\ndimensions=3\n",
        )
        .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: false });
        let mut lab = Lab {
            shelf_manager: manager,
        };
        lab.create_knowledge("test", "one", Content::new("first"))
            .unwrap();
        // Far below the write threshold: the write only notes the debt.
        assert_eq!(lab.embedding_debt("test").unwrap().pending_knowledge, 1);
        assert_eq!(
            lab.similar("test", "first", "knowledge", 5)
                .unwrap()
                .rows
                .len(),
            1
        );
        lab.create_knowledge("test", "two", Content::new("second"))
            .unwrap();
        let query = serde_json::json!(["$knowledge", ["$similar", "second"]]);
        assert!(!lab.query("test", &query).unwrap().rows.is_empty());
        let debt = lab.embedding_debt("test").unwrap();
        assert_eq!((debt.pending_knowledge, debt.pending_since), (0, None));
    }
    #[test]
    fn similar_operators_are_found_anywhere_in_a_query() {
        use serde_json::json;
        assert!(uses_similar(&json!(["$knowledge", ["$similar", "x"]])));
        assert!(uses_similar(&json!([
            "$knowledge",
            ["$and", ["$eq", "name", "a"], ["$similar", "x"]]
        ])));
        assert!(uses_similar(&json!({"any": ["$similar", "x"]})));
        // The word as data is not the operator.
        assert!(!uses_similar(&json!([
            "$knowledge",
            ["$eq", "name", "$similar"]
        ])));
        assert!(!uses_similar(&json!(["$knowledge", ["$search", "x"]])));
        assert!(!uses_similar(&json!([
            "$knowledge",
            ["$has", "tags", ["$similar"]]
        ])));
    }
    #[test]
    fn a_model_is_attached_only_where_it_strands_nothing() {
        let home = tempfile::tempdir().unwrap();
        let dir = tempfile::tempdir().unwrap();
        let config = dir.path().join("shelf.toml");
        std::fs::write(
            &config,
            "# my shelf\n[embedding]\ndimensions = 3\ntokenizer_path = 'old-tokenizer.json'\n\n[storage]\nbackend = 'sqlite'\n",
        )
        .unwrap();
        // It may hold a database password: its permissions must survive the rewrite.
        #[cfg(unix)]
        std::fs::set_permissions(&config, std::os::unix::fs::PermissionsExt::from_mode(0o600))
            .unwrap();
        let mut manager = ShelfManager::with_home(home.path().into()).unwrap();
        manager.connect(dir.path(), Some("test")).unwrap();
        let mut lab = Lab {
            shelf_manager: manager,
        };
        lab.create_knowledge("test", "k", Content::new("x"))
            .unwrap();

        // No vectors yet: the model is named, and the reopened shelf uses it.
        assert_eq!(
            lab.attach_model("test", "org/model").unwrap(),
            Attached::Configured {
                config: config.clone(),
                kept: vec!["dimensions".to_string()],
            }
        );
        let text = std::fs::read_to_string(&config).unwrap();
        assert!(
            text.contains("# my shelf") && text.contains("[storage]"),
            "{text}"
        );
        assert!(text.contains("model = \"org/model\""), "{text}");
        assert!(!text.contains("tokenizer_path"), "{text}");
        #[cfg(unix)]
        assert_eq!(
            std::os::unix::fs::PermissionsExt::mode(
                &std::fs::metadata(&config).unwrap().permissions()
            ) & 0o777,
            0o600
        );
        let identity = |lab: &Lab| {
            lab.shelf_manager
                .get("test")
                .unwrap()
                .settings
                .embedding
                .model_identity()
                .to_string()
        };
        assert!(identity(&lab).contains("org/model"));
        assert_eq!(
            lab.attach_model("test", "org/model").unwrap(),
            Attached::AlreadyConfigured
        );

        // With vectors of that model, another one is only reported on.
        lab.shelf_manager.get_mut("test").unwrap().embedder = Box::new(Fixed { fail: false });
        assert_eq!(lab.backfill_vectors("test").unwrap().created, 1);
        assert_eq!(
            lab.attach_model("test", "other/model").unwrap(),
            Attached::HasVectors {
                config: config.clone()
            }
        );
        assert!(
            !std::fs::read_to_string(&config)
                .unwrap()
                .contains("other/model")
        );
        assert!(identity(&lab).contains("org/model"));

        // A shelf without a shelf.toml gets one; a remote shelf is left alone.
        let bare = tempfile::tempdir().unwrap();
        lab.connect_shelf(bare.path(), Some("bare")).unwrap();
        assert!(matches!(
            lab.attach_model("bare", "org/model").unwrap(),
            Attached::Configured { .. }
        ));
        // A section of its own, not an inline table, so settings can be added beside it.
        let created = std::fs::read_to_string(bare.path().join("shelf.toml")).unwrap();
        assert!(
            created.contains("[embedding]") && created.contains("model = \"org/model\""),
            "{created}"
        );
        let remote = tempfile::tempdir().unwrap();
        let remote_config = remote.path().join("shelf.toml");
        let remote_text =
            "[embedding]\nprovider = 'remote'\napi_key_env = 'PATH'\ndimensions = 3\n";
        std::fs::write(&remote_config, remote_text).unwrap();
        lab.connect_shelf(remote.path(), Some("remote")).unwrap();
        assert_eq!(
            lab.attach_model("remote", "org/model").unwrap(),
            Attached::Remote {
                config: remote_config.clone()
            }
        );
        assert_eq!(
            std::fs::read_to_string(&remote_config).unwrap(),
            remote_text
        );
    }

    #[test]
    fn search_rejects_a_catalog_that_is_not_knowledge_or_statement() {
        let home = tempfile::tempdir().unwrap();
        let manager = ShelfManager::with_home(home.path().into()).unwrap();
        let lab = Lab {
            shelf_manager: manager,
        };

        // Caught before the shelf itself is even looked up.
        let opts = SearchOpts {
            catalog: Some("bogus".to_string()),
            ..SearchOpts::default()
        };
        let err = lab
            .search("no-such-shelf", "query", opts)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("invalid catalog 'bogus'")
                && err.contains("'knowledge'")
                && err.contains("'statement'"),
            "{err}"
        );

        // "knowledge", "statement" and omitting it (both catalogs) all pass validation and
        // reach the shelf lookup instead.
        for catalog in [
            Some("knowledge".to_string()),
            Some("statement".to_string()),
            None,
        ] {
            let opts = SearchOpts {
                catalog,
                ..SearchOpts::default()
            };
            let err = lab
                .search("no-such-shelf", "query", opts)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("is not connected"),
                "a valid catalog should fail on the shelf lookup, not on validation: {err}"
            );
        }
    }
}

fn list_archives_recursive(base: &Path, dir: &Path, results: &mut Vec<String>) -> Result<()> {
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.is_dir() {
            list_archives_recursive(base, &path, results)?;
        } else {
            if let Ok(rel) = path.strip_prefix(base) {
                results.push(rel.to_string_lossy().to_string());
            }
        }
    }
    Ok(())
}
