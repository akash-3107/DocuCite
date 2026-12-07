-- Existing rows came from Step 2: 800/100 chunking, no cleaning
ALTER TABLE documents ADD COLUMN collection TEXT NOT NULL DEFAULT 'cs800-ov100-raw';
ALTER TABLE documents ALTER COLUMN collection DROP DEFAULT;

-- The same file may now exist once per collection
ALTER TABLE documents DROP CONSTRAINT documents_content_hash_key;
ALTER TABLE documents ADD CONSTRAINT documents_hash_collection_key UNIQUE (content_hash, collection);
CREATE INDEX documents_collection_idx ON documents (collection);

-- Execute docker compose exec -T db psql -U docpilot < db/migrations/001_collections.sql