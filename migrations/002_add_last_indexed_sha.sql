-- Track the git commit last indexed per repo, to support incremental re-indexing.

ALTER TABLE repos ADD COLUMN IF NOT EXISTS last_indexed_sha text;
