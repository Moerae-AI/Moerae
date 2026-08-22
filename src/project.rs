use std::cell::RefCell;
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::rc::Rc;

use crate::config::Config;
use crate::conversation::Conversation;
use crate::embedding::model::{self, EmbeddingModel};
use crate::error::{ConversationError, GetError, InitError, RebuildError, SearchError};
use crate::index::cache::IndexCache;
use crate::index::segment_index::SegmentIndex;
use crate::segment::lifecycle;
use crate::storage::db::Database;
use crate::storage::queries;
use crate::types::{
    ConversationInfo, NodeContent, ProjectStats, SearchResult, SearchResultDebug, SearchResults,
    SearchResultsDebug,
};

pub struct Moerae {
    pub(crate) db: Database,
    pub(crate) model: EmbeddingModel,
    pub(crate) config: Config,
    pub(crate) cache: RefCell<IndexCache>,
    pub(crate) active_conversations: Rc<RefCell<HashSet<String>>>,
}

impl Moerae {
    pub fn db(&self) -> &Database {
        &self.db
    }

    pub fn model(&self) -> &EmbeddingModel {
        &self.model
    }

    pub fn init(project_id: &str) -> Result<Self, InitError> {
        let model_path = model::default_model_path();
        Self::init_internal(project_id, None, Some(&model_path))
    }

    pub fn builder(project_id: &str) -> MoeraeBuilder {
        MoeraeBuilder {
            project_id: project_id.to_string(),
            config: None,
            model_path: None,
        }
    }

    fn init_internal(
        project_id: &str,
        config_override: Option<Config>,
        model_path: Option<&Path>,
    ) -> Result<Self, InitError> {
        let db = Database::open(project_id)?;

        // Load or override config
        let config = match config_override {
            Some(c) => {
                c.validate().map_err(InitError::InvalidConfig)?;
                db.store_config(&c)?;
                c
            }
            None => {
                let c = db.load_config()?;
                c.validate().map_err(InitError::InvalidConfig)?;
                c
            }
        };

        // Store project name in config for discovery
        let _ = db.conn.execute(
            "INSERT INTO config (id, data) VALUES (1, json_object('_project_id', ?1))
             ON CONFLICT(id) DO UPDATE SET data = json_set(data, '$._project_id', ?1)",
            [project_id],
        );

        // Load embedding model
        let default_path = model::default_model_path();
        let path = model_path.unwrap_or(&default_path);
        let model = EmbeddingModel::load(path)?;

        let cache = RefCell::new(IndexCache::new(config.max_cached_indexes));

        // Orphan file cleanup
        cleanup_orphan_files(&db)?;

        // Init-time eviction check
        run_init_eviction(&db, &config, &mut cache.borrow_mut())?;

        Ok(Self {
            db,
            model,
            config,
            cache,
            active_conversations: Rc::new(RefCell::new(HashSet::new())),
        })
    }

    pub fn create_conversation(&self) -> Result<Conversation<'_>, ConversationError> {
        let uuid = uuid::Uuid::new_v4().to_string();
        queries::insert_conversation(&self.db.conn, &uuid)
            .map_err(|e| ConversationError::StorageWrite(std::io::Error::other(e)))?;

        self.active_conversations.borrow_mut().insert(uuid.clone());

        Conversation::new(self, uuid)
    }

    pub fn conversation(&self, uuid: &str) -> Result<Conversation<'_>, ConversationError> {
        if !queries::conversation_exists(&self.db.conn, uuid)
            .map_err(|e| ConversationError::StorageRead(std::io::Error::other(e)))?
        {
            return Err(ConversationError::NotFound(uuid.to_string()));
        }

        // Close orphan open segments from prior sessions
        lifecycle::close_orphan_segments(
            &self.db,
            uuid,
            &mut self.cache.borrow_mut(),
            &self.config,
        )
        .map_err(|e| ConversationError::StorageRead(std::io::Error::other(e)))?;

        self.active_conversations.borrow_mut().insert(uuid.to_string());

        Conversation::load(self, uuid.to_string())
    }

    pub fn delete_conversation(&self, uuid: &str) -> Result<(), ConversationError> {
        if self.active_conversations.borrow().contains(uuid) {
            return Err(ConversationError::InUse(uuid.to_string()));
        }

        // Get segment IDs before deletion (for file cleanup)
        let segment_ids = queries::get_conversation_segments(&self.db.conn, uuid)
            .map_err(|e| ConversationError::StorageRead(std::io::Error::other(e)))?;

        // Invalidate cache + delete files
        let mut cache = self.cache.borrow_mut();
        for seg_id in &segment_ids {
            cache.invalidate(*seg_id);
            let _ = SegmentIndex::remove_file(&self.db.index_path(*seg_id));
        }

        // Delete conversation (cascades to segments and nodes)
        queries::delete_conversation(&self.db.conn, uuid)
            .map_err(|e| ConversationError::StorageWrite(std::io::Error::other(e)))?;

        Ok(())
    }

    pub fn list_conversations(&self) -> Result<Vec<ConversationInfo>, ConversationError> {
        queries::list_conversations(&self.db.conn)
            .map_err(|e| ConversationError::StorageRead(std::io::Error::other(e)))
    }

    pub fn segment_stats(&self) -> Result<ProjectStats, ConversationError> {
        queries::get_project_stats(&self.db.conn, self.model.model_id())
            .map_err(|e| ConversationError::StorageRead(std::io::Error::other(e)))
    }

    pub fn rebuild_mismatched_segments(&self) -> Result<(), RebuildError> {
        let mismatched = queries::get_mismatched_segments(&self.db.conn, self.model.model_id())
            .map_err(|e| RebuildError::StorageWrite(std::io::Error::other(e)))?;

        if mismatched.is_empty() {
            return Err(RebuildError::NoMismatchedSegments);
        }

        for segment_id in &mismatched {
            // Get all nodes for this segment
            let _nodes = queries::get_segment_embeddings(&self.db.conn, *segment_id)
                .map_err(|e| RebuildError::StorageWrite(std::io::Error::other(e)))?;

            // Re-embed each node's content
            // (For rebuild, we read the original data from nodes table and re-embed)
            let node_data = self.get_segment_node_data(*segment_id)?;

            let tmp_path = self.db.index_tmp_path(*segment_id);
            let final_path = self.db.index_path(*segment_id);

            let index = SegmentIndex::create(
                &tmp_path,
                node_data.len(),
                self.model.dimensions(),
            )
            .map_err(|e| RebuildError::EmbeddingFailed(e))?;

            for (node_id, data, metadata) in &node_data {
                // Determine which text to embed (data or metadata based on token count)
                let text_to_embed = if let Some(meta) = metadata {
                    // If metadata exists and original data was too long, embed metadata
                    let token_count = self.model.token_count(data)
                        .map_err(|e| RebuildError::EmbeddingFailed(e))?;
                    if token_count > self.config.max_indexable_tokens {
                        meta.as_str()
                    } else {
                        data.as_str()
                    }
                } else {
                    data.as_str()
                };

                let embedding = self.model.embed(text_to_embed)
                    .map_err(|e| RebuildError::EmbeddingFailed(e))?;

                index
                    .add(*node_id as u64, &embedding)
                    .map_err(|e| RebuildError::EmbeddingFailed(e))?;

                // Update embedding blob in SQLite
                let emb_bytes = EmbeddingModel::embedding_to_bytes(&embedding);
                self.db.conn.execute(
                    "UPDATE nodes SET embedding = ?1 WHERE node_id = ?2",
                    rusqlite::params![emb_bytes, node_id],
                ).map_err(|e| RebuildError::StorageWrite(std::io::Error::other(e)))?;
            }

            index.save_to(&tmp_path).map_err(|e| RebuildError::EmbeddingFailed(e))?;
            drop(index);

            std::fs::rename(&tmp_path, &final_path)
                .map_err(RebuildError::StorageWrite)?;

            // Update model_id for the segment
            self.db.conn.execute(
                "UPDATE segments SET model_id = ?1 WHERE segment_id = ?2",
                rusqlite::params![self.model.model_id(), segment_id],
            ).map_err(|e| RebuildError::StorageWrite(std::io::Error::other(e)))?;

            // Invalidate cache
            self.cache.borrow_mut().invalidate(*segment_id);
        }

        Ok(())
    }

    pub fn get(&self, node_id: i64) -> Result<NodeContent, GetError> {
        queries::get_node(&self.db.conn, node_id)
            .map_err(|e| match e {
                rusqlite::Error::QueryReturnedNoRows => GetError::NotFound(node_id),
                _ => GetError::StorageRead(std::io::Error::other(e)),
            })
    }

    /// Search promoted segments across the whole project. Unlike conversation-scoped
    /// search, this needs no conversation handle — project scope never reads a
    /// specific conversation's segments — so, unlike `Conversation::search`, calling
    /// this does not create or touch any conversation.
    pub fn search_project(
        &self,
        query: &str,
        limit: Option<usize>,
    ) -> Result<SearchResults, SearchError> {
        let map = self.promoted_segment_map()?;
        let (items_with_scores, has_more, skipped_mismatched) =
            self.search_segments(&map, query, limit)?;

        let items = items_with_scores
            .into_iter()
            .map(|(node_id, data, metadata, _score, _seg_id, _conv_id)| SearchResult {
                node_id,
                data,
                metadata,
            })
            .collect();

        Ok(SearchResults {
            items,
            has_more,
            skipped_mismatched,
        })
    }

    /// Debug variant of [`Moerae::search_project`], returning scores/segment/conversation ids.
    pub fn search_project_debug(
        &self,
        query: &str,
        limit: Option<usize>,
    ) -> Result<SearchResultsDebug, SearchError> {
        let map = self.promoted_segment_map()?;
        let (items_with_scores, has_more, skipped_mismatched) =
            self.search_segments(&map, query, limit)?;

        let items = items_with_scores
            .into_iter()
            .map(
                |(node_id, data, metadata, score, segment_id, conversation_id)| {
                    SearchResultDebug {
                        node_id,
                        data,
                        metadata,
                        score,
                        segment_id,
                        conversation_id,
                    }
                },
            )
            .collect();

        Ok(SearchResultsDebug {
            items,
            has_more,
            skipped_mismatched,
        })
    }

    pub(crate) fn promoted_segment_map(&self) -> Result<Vec<(i64, String)>, SearchError> {
        let ids = queries::get_promoted_segments(&self.db.conn)
            .map_err(|e| SearchError::IndexCorrupted(e.to_string()))?;

        Ok(ids
            .iter()
            .filter_map(|id| {
                queries::get_segment_info(&self.db.conn, *id)
                    .ok()
                    .map(|info| (*id, info.conversation_id))
            })
            .collect())
    }

    /// Core segment search shared by conversation-scoped and project-scoped search:
    /// embeds the query, searches the given segments, ranks/dedups results, and bumps
    /// hit relevancy for segments that matched.
    #[allow(clippy::type_complexity)]
    pub(crate) fn search_segments(
        &self,
        segment_conv_map: &[(i64, String)],
        query: &str,
        limit: Option<usize>,
    ) -> Result<(Vec<(i64, String, Option<String>, f32, i64, String)>, bool, usize), SearchError> {
        // Validate
        if query.trim().is_empty() {
            return Err(SearchError::EmptyQuery);
        }

        let model = &self.model;
        let config = &self.config;

        // Check query length
        let token_count = model.token_count(query).map_err(SearchError::EmbeddingFailed)?;
        if token_count > model.max_tokens() {
            return Err(SearchError::QueryTooLong {
                token_count,
                max: model.max_tokens(),
            });
        }

        let limit = limit.unwrap_or(config.default_search_limit);

        // Embed query
        let query_embedding = model.embed(query).map_err(SearchError::EmbeddingFailed)?;

        // Search each segment, skip mismatched
        let mut all_candidates: Vec<(u64, f32, i64, String)> = Vec::new(); // (node_id, distance, segment_id, conv_id)
        let mut skipped_mismatched = 0;
        let mut cache = self.cache.borrow_mut();

        let current_model_id = model.model_id();

        for (seg_id, conv_id) in segment_conv_map {
            // Check model mismatch
            if let Ok(info) = queries::get_segment_info(&self.db.conn, *seg_id) {
                if info.model_id != current_model_id {
                    skipped_mismatched += 1;
                    continue;
                }
            }

            let index_path = self.db.index_path(*seg_id);

            // Check cache first (open segments may not have files on disk yet)
            let index_result = if cache.contains(*seg_id) {
                cache.get_or_load(*seg_id, &index_path)
            } else if index_path.exists() {
                cache.get_or_load(*seg_id, &index_path)
            } else {
                continue;
            };

            match index_result {
                Ok(index) => {
                    let results = index.search(&query_embedding, limit + 1);
                    for (key, distance) in results {
                        all_candidates.push((key, distance, *seg_id, conv_id.clone()));
                    }
                }
                Err(_) => continue, // Skip corrupted indexes
            }
        }

        drop(cache);

        // Sort by distance ascending (lower = better)
        all_candidates.sort_by(|a, b| a.1.partial_cmp(&b.1).unwrap_or(std::cmp::Ordering::Equal));

        let has_more = all_candidates.len() > limit;
        all_candidates.truncate(limit);

        // Convert to results with data from SQLite
        let mut results = Vec::with_capacity(all_candidates.len());
        // Track distinct segments hit for relevancy update
        let mut hit_segments: HashSet<i64> = HashSet::new();

        for (node_id, distance, seg_id, conv_id) in &all_candidates {
            let node_id = *node_id as i64;
            hit_segments.insert(*seg_id);

            // Fetch node data
            match queries::get_node(&self.db.conn, node_id) {
                Ok(content) => {
                    let (data, metadata) = (content.data, content.metadata);

                    // Convert cosine distance to similarity
                    let similarity = 1.0 - (distance / 2.0);

                    results.push((node_id, data, metadata, similarity, *seg_id, conv_id.clone()));
                }
                Err(_) => continue, // Node was evicted between search and fetch
            }
        }

        // Update relevancy: +1 hit_boost per distinct segment, in one transaction
        if !hit_segments.is_empty() {
            let _ = self.db.conn.unchecked_transaction().and_then(|tx| {
                for seg_id in &hit_segments {
                    let _ = queries::update_segment_hit(&tx, *seg_id, config.hit_boost);
                }
                tx.commit()
            });
        }

        Ok((results, has_more, skipped_mismatched))
    }

    pub(crate) fn unregister_conversation(&self, uuid: &str) {
        self.active_conversations.borrow_mut().remove(uuid);
    }

    fn get_segment_node_data(&self, segment_id: i64) -> Result<Vec<(i64, String, Option<String>)>, RebuildError> {
        let mut stmt = self.db.conn.prepare(
            "SELECT node_id, data, metadata FROM nodes WHERE segment_id = ?1",
        ).map_err(|e| RebuildError::StorageWrite(std::io::Error::other(e)))?;

        let rows = stmt.query_map([segment_id], |row| {
            Ok((row.get(0)?, row.get(1)?, row.get(2)?))
        }).map_err(|e| RebuildError::StorageWrite(std::io::Error::other(e)))?;

        rows.collect::<Result<Vec<_>, _>>()
            .map_err(|e| RebuildError::StorageWrite(std::io::Error::other(e)))
    }
}

pub struct MoeraeBuilder {
    project_id: String,
    config: Option<Config>,
    model_path: Option<PathBuf>,
}

impl MoeraeBuilder {
    pub fn config(mut self, config: Config) -> Self {
        self.config = Some(config);
        self
    }

    pub fn model_path(mut self, path: impl Into<PathBuf>) -> Self {
        self.model_path = Some(path.into());
        self
    }

    pub fn build(self) -> Result<Moerae, InitError> {
        Moerae::init_internal(
            &self.project_id,
            self.config,
            self.model_path.as_deref(),
        )
    }
}

fn cleanup_orphan_files(db: &Database) -> Result<(), InitError> {
    let valid_ids: HashSet<i64> = queries::get_all_segment_ids(&db.conn)
        .map_err(|e| InitError::StorageInit(std::io::Error::other(e)))?
        .into_iter()
        .collect();

    if let Ok(entries) = std::fs::read_dir(&db.indexes_dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                // Parse segment_id from filename like "123.usearch" or "123.usearch.tmp"
                let stem = name
                    .strip_suffix(".usearch.tmp")
                    .or_else(|| name.strip_suffix(".usearch"));

                if let Some(id_str) = stem {
                    if let Ok(id) = id_str.parse::<i64>() {
                        if !valid_ids.contains(&id) {
                            let _ = std::fs::remove_file(&path);
                        }
                    }
                }
            }
        }
    }

    Ok(())
}

fn run_init_eviction(db: &Database, config: &Config, cache: &mut IndexCache) -> Result<(), InitError> {
    let over_limit = queries::get_conversations_over_segment_limit(&db.conn, config.max_segments)
        .map_err(|e| InitError::StorageInit(std::io::Error::other(e)))?;

    for conv_id in &over_limit {
        lifecycle::run_eviction(db, conv_id, config, cache)
            .map_err(|e| InitError::StorageInit(std::io::Error::other(e)))?;
    }

    Ok(())
}
