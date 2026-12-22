CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;

CREATE TABLE modules (
    name text PRIMARY KEY
);

CREATE TABLE embedding_models (
    id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    model text NOT NULL,
    revision text NOT NULL,
    dimensions integer NOT NULL CHECK (dimensions > 0),
    preprocessing jsonb NOT NULL,
    UNIQUE (model, revision, dimensions, preprocessing),
    UNIQUE (id, dimensions)
);

-- The ingestion service uses the SHA-256 fingerprint as its document ID.
CREATE TABLE documents (
    document_id text PRIMARY KEY CHECK (document_id ~ '^[0-9a-f]{64}$'),
    filename text NOT NULL,
    page_count integer NOT NULL CHECK (page_count > 0),
    module text REFERENCES modules(name),
    week text,
    title text,
    document_type text,
    ingested_at timestamptz NOT NULL DEFAULT now()
);
CREATE INDEX documents_module_week ON documents (module, week);

CREATE TABLE chunks (
    chunk_id text PRIMARY KEY,
    document_id text NOT NULL REFERENCES documents ON DELETE CASCADE,
    chunk_index integer NOT NULL CHECK (chunk_index >= 0),
    page_number integer NOT NULL CHECK (page_number > 0),
    start_char integer NOT NULL CHECK (start_char >= 0),
    end_char integer NOT NULL,
    content text NOT NULL CHECK (length(content) = end_char - start_char AND content <> ''),
    strategy text NOT NULL,
    chunk_size integer NOT NULL CHECK (chunk_size > 0),
    overlap integer NOT NULL CHECK (overlap >= 0 AND overlap < chunk_size),
    tokenizer_id text,
    token_count integer CHECK (token_count > 0),
    UNIQUE (document_id, chunk_index)
);

CREATE TABLE embeddings (
    chunk_id text PRIMARY KEY REFERENCES chunks ON DELETE CASCADE,
    model_id bigint NOT NULL,
    dimensions integer NOT NULL,
    embedding vector NOT NULL,
    FOREIGN KEY (model_id, dimensions) REFERENCES embedding_models(id, dimensions),
    CHECK (vector_dims(embedding) = dimensions AND vector_norm(embedding) > 0)
);
-- Restrict candidates by embedding space before exact cosine ranking.
CREATE INDEX embeddings_by_model ON embeddings (model_id);
