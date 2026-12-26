CREATE INDEX chunks_english_fts ON chunks
    USING gin (to_tsvector('english', content));
