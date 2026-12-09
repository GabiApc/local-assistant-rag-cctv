-- Schema bazei de date. Rulează automat la prima pornire a containerului db.
-- (Ca s-o rulezi din nou: docker compose down -v, apoi up — ATENȚIE, șterge datele.)

CREATE EXTENSION IF NOT EXISTS vector;

-- Un rând = un document sursă (PDF sau pagină web)
CREATE TABLE IF NOT EXISTS documents (
    id            SERIAL PRIMARY KEY,
    source_type   TEXT NOT NULL CHECK (source_type IN ('pdf', 'web')),
    uri           TEXT NOT NULL UNIQUE,        -- calea locală a PDF-ului sau URL-ul paginii
    source_url    TEXT,                        -- linkul public de unde a fost luat (pentru README)
    title         TEXT,
    vendor        TEXT,                        -- producător (Hikvision, Dahua, Axis, ...)
    category      TEXT,                        -- eticheta pentru clasificator (camere, alarma, ...)
    doc_type      TEXT,                        -- fisa_tehnica, manual_utilizare, manual_instalare, articol
    language      TEXT,                        -- ro / en
    n_pages       INT,
    content_hash  TEXT NOT NULL,               -- detectează documente modificate / duplicate
    metadata      JSONB NOT NULL DEFAULT '{}',
    ingested_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Un rând = o bucată (chunk) dintr-un document, cu vectorul ei
CREATE TABLE IF NOT EXISTS chunks (
    id            BIGSERIAL PRIMARY KEY,
    document_id   INT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    chunk_index   INT NOT NULL,
    section       TEXT,                        -- titlul secțiunii din care provine
    -- "Titlu document · Secțiune": într-o fișă tehnică, codul modelului apare doar în titlu,
    -- nu și în bucata cu specificații. Contextul îl atașează fiecărei bucăți.
    context       TEXT,
    page_start    INT,
    page_end      INT,
    text          TEXT NOT NULL,
    n_words       INT,
    embedding     vector(1024),                -- bge-m3 are 1024 de dimensiuni (calculat pe context + text)
    -- căutare după cuvinte cheie (full-text). 'simple' = fără stemming,
    -- potrivit pentru texte mixte RO/EN și coduri de model (DS-2CD2143G2-I)
    tsv           tsvector GENERATED ALWAYS AS (
                      to_tsvector('simple', coalesce(context, '') || ' ' || text)
                  ) STORED,
    UNIQUE (document_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx       ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS documents_category_idx ON documents (category);

-- Istoricul conversațiilor: pentru dashboard (latență, feedback) și depanare
CREATE TABLE IF NOT EXISTS messages (
    id                   BIGSERIAL PRIMARY KEY,
    conversation_id      UUID NOT NULL,
    question             TEXT NOT NULL,
    answer               TEXT,
    model                TEXT,
    retrieved_chunk_ids  BIGINT[],
    latency_ms           INT,
    feedback             SMALLINT CHECK (feedback IN (-1, 1)),
    created_at           TIMESTAMPTZ NOT NULL DEFAULT now()
);
