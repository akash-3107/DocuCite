ALTER TABLE queries
    ADD COLUMN rewritten_question TEXT,
    ADD COLUMN retriever_config   JSONB;