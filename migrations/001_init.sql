-- sift initial schema

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS repos (
    id serial PRIMARY KEY,
    name text UNIQUE NOT NULL,
    url text
);

CREATE TABLE IF NOT EXISTS chunks (
    id bigserial PRIMARY KEY,
    repo_id integer NOT NULL REFERENCES repos(id) ON DELETE CASCADE,
    file_path text NOT NULL,
    function_name text,
    class_name text,
    language text NOT NULL,
    start_line integer NOT NULL,
    end_line integer NOT NULL,
    git_sha text NOT NULL,
    content text NOT NULL,
    embedding halfvec(1024),
    updated_at timestamptz NOT NULL DEFAULT now(),
    UNIQUE (repo_id, file_path, start_line, git_sha)
);

CREATE INDEX IF NOT EXISTS chunks_repo_file_idx
    ON chunks (repo_id, file_path);

-- halfvec columns require the halfvec_* op classes (vector_cosine_ops is
-- for plain `vector` columns and will not apply to halfvec(1024) here).
CREATE INDEX IF NOT EXISTS chunks_embedding_hnsw_idx
    ON chunks USING hnsw (embedding halfvec_cosine_ops);

CREATE INDEX IF NOT EXISTS chunks_content_fts_idx
    ON chunks USING gin (to_tsvector('english', content));

CREATE INDEX IF NOT EXISTS chunks_function_name_trgm_idx
    ON chunks USING gin (function_name gin_trgm_ops);
