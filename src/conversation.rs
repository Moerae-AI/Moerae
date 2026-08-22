use crate::embedding::model::EmbeddingModel;
use crate::error::{ConversationError, PutError, SearchError};
use crate::project::Moerae;
use crate::segment::manager::SegmentManager;
use crate::storage::queries;
use crate::types::{
    SearchResult, SearchResultDebug, SearchResults, SearchResultsDebug, Scope,
};

pub struct Conversation<'a> {
    moerae: &'a Moerae,
    pub uuid: String,
    manager: SegmentManager,
}

impl<'a> Conversation<'a> {
    pub(crate) fn new(moerae: &'a Moerae, uuid: String) -> Result<Self, ConversationError> {
        let manager = SegmentManager::new(uuid.clone());
        Ok(Self {
            moerae,
            uuid,
            manager,
        })
    }

    pub(crate) fn load(moerae: &'a Moerae, uuid: String) -> Result<Self, ConversationError> {
        let manager = SegmentManager::load(&moerae.db, uuid.clone())
            .map_err(|e| ConversationError::StorageRead(std::io::Error::other(e)))?;
        Ok(Self {
            moerae,
            uuid,
            manager,
        })
    }

    pub fn put(
        &mut self,
        data: &str,
        metadata: Option<&str>,
        persist: bool,
    ) -> Result<(), PutError> {
        // Validate non-empty
        if data.trim().is_empty() {
            return Err(PutError::EmptyData);
        }

        let config = &self.moerae.config;
        let model = &self.moerae.model;

        // Token count check
        let token_count = model
            .token_count(data)
            .map_err(|e| PutError::EmbeddingFailed(e))?;

        // Determine what to embed
        let (text_to_embed, store_metadata) = if token_count > config.max_indexable_tokens {
            // Large content — metadata required
            let meta = metadata.ok_or(PutError::MetadataRequired {
                token_count,
                max: config.max_indexable_tokens,
            })?;

            // Validate metadata length
            let meta_tokens = model
                .token_count(meta)
                .map_err(|e| PutError::EmbeddingFailed(e))?;
            if meta_tokens > config.max_indexable_tokens {
                return Err(PutError::MetadataTooLong {
                    token_count: meta_tokens,
                    max: config.max_indexable_tokens,
                });
            }

            (meta, metadata)
        } else {
            (data, metadata)
        };

        // Get or create open segment
        let segment_id = self.manager.get_or_create_open_segment(
            &self.moerae.db,
            persist,
            config,
            &mut self.moerae.cache.borrow_mut(),
            model.model_id(),
            model.dimensions(),
        )?;

        // Check duplicate
        let content_hash = queries::compute_content_hash(data, metadata);
        let is_dup = queries::check_duplicate(&self.moerae.db.conn, segment_id, &content_hash)
            .map_err(|e| PutError::StorageWrite(std::io::Error::other(e)))?;
        if is_dup {
            return Ok(()); // Idempotent
        }

        // Embed
        let embedding = model.embed(text_to_embed).map_err(PutError::EmbeddingFailed)?;
        let embedding_bytes = EmbeddingModel::embedding_to_bytes(&embedding);

        // Begin transaction: SQL insert + usearch insert
        let node_id = {
            let tx = self.moerae.db.conn.unchecked_transaction()
                .map_err(|e| PutError::StorageWrite(std::io::Error::other(e)))?;

            let node_id = queries::insert_node(
                &tx,
                segment_id,
                data,
                store_metadata,
                &embedding_bytes,
                &content_hash,
            )
            .map_err(|e| PutError::StorageWrite(std::io::Error::other(e)))?;

            // Insert into usearch
            let mut cache = self.moerae.cache.borrow_mut();
            let index = cache
                .get_or_load(segment_id, &self.moerae.db.index_path(segment_id))
                .map_err(|e| PutError::StorageWrite(std::io::Error::other(e)))?;

            if let Err(e) = index.add(node_id as u64, &embedding) {
                // usearch failed — rollback SQLite
                drop(cache);
                tx.rollback()
                    .map_err(|e| PutError::StorageWrite(std::io::Error::other(e)))?;
                return Err(PutError::StorageWrite(std::io::Error::other(e)));
            }

            let count = queries::increment_segment_node_count(&tx, segment_id)
                .map_err(|e| PutError::StorageWrite(std::io::Error::other(e)))?;

            drop(cache);
            tx.commit()
                .map_err(|e| PutError::StorageWrite(std::io::Error::other(e)))?;

            count
        };

        // Post-put: check capacity, eviction
        self.manager.handle_post_put(
            &self.moerae.db,
            segment_id,
            node_id,
            persist,
            config,
            &mut self.moerae.cache.borrow_mut(),
        )?;

        Ok(())
    }

    pub fn search(
        &self,
        query: &str,
        scope: Option<Scope>,
        limit: Option<usize>,
    ) -> Result<SearchResults, SearchError> {
        let (items_with_scores, has_more, skipped_mismatched) =
            self.search_internal(query, scope, limit)?;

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

    pub fn search_debug(
        &self,
        query: &str,
        scope: Option<Scope>,
        limit: Option<usize>,
    ) -> Result<SearchResultsDebug, SearchError> {
        let (items_with_scores, has_more, skipped_mismatched) =
            self.search_internal(query, scope, limit)?;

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

    #[allow(clippy::type_complexity)]
    fn search_internal(
        &self,
        query: &str,
        scope: Option<Scope>,
        limit: Option<usize>,
    ) -> Result<(Vec<(i64, String, Option<String>, f32, i64, String)>, bool, usize), SearchError> {
        // Determine which segments to search. The actual embed/rank/relevancy-update
        // work is shared with Moerae::search_project (see project.rs) since project
        // scope never touches this conversation's own segments.
        let scope = scope.unwrap_or(Scope::Conversation);
        let segment_conv_map: Vec<(i64, String)> = match scope {
            Scope::Conversation => self
                .manager
                .conversation_segments()
                .iter()
                .map(|id| (*id, self.uuid.clone()))
                .collect(),
            Scope::Project => self.moerae.promoted_segment_map()?,
        };

        self.moerae.search_segments(&segment_conv_map, query, limit)
    }
}

impl Drop for Conversation<'_> {
    fn drop(&mut self) {
        self.moerae.unregister_conversation(&self.uuid);
    }
}
