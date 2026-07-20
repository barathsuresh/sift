-- Switch embedding model to nvidia/llama-nemotron-embed-1b-v2 (2048-dim),
-- the largest verified NIM embedding model that still fits under pgvector's
-- 4000-dim HNSW cap for halfvec. Existing 1024-dim embeddings are not
-- reinterpretable at the new width, so they're cleared; sift will re-embed
-- them (embed_chunks already targets rows with embedding IS NULL) next time
-- `sift index` runs for each repo.

DROP INDEX IF EXISTS chunks_embedding_hnsw_idx;

ALTER TABLE chunks ALTER COLUMN embedding TYPE halfvec(2048) USING NULL;

CREATE INDEX chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding halfvec_cosine_ops);
