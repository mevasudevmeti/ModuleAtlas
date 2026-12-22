from dataclasses import dataclass
from math import isfinite
from typing import Literal

import psycopg
from pgvector import Vector
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from app.core.config import get_settings
from app.models.chunk import DocumentChunk
from app.models.document import IngestedDocument
from app.services.embeddings.base import EmbeddingProfile, EmbeddingResult


@dataclass(frozen=True)
class SearchHit:
    chunk: DocumentChunk
    score: float


def _model_key(result: EmbeddingResult | EmbeddingProfile) -> tuple:
    return result.model, result.revision, result.dimensions, Jsonb(result.preprocessing)


def _lock_document(conn: psycopg.Connection, document_id: str) -> None:
    # Lock the fingerprint even before its first row exists.
    conn.execute("SELECT pg_advisory_xact_lock(hashtextextended(%s, 0))", (document_id,))


class DocumentConflict(ValueError):
    pass


def _stored_signature(
    conn: psycopg.Connection, document_id: str, profile: EmbeddingProfile | EmbeddingResult
) -> tuple | None:
    return conn.execute("""
        SELECT d.module, d.week, d.title, d.document_type,
               array_agg(c.chunk_id ORDER BY c.chunk_index),
               bool_and(m.model = %s AND m.revision = %s AND m.dimensions = %s
                        AND m.preprocessing = %s)
        FROM documents d JOIN chunks c USING (document_id)
        JOIN embeddings e USING (chunk_id)
        JOIN embedding_models m ON m.id = e.model_id
        WHERE d.document_id = %s GROUP BY d.document_id
    """, (*_model_key(profile), document_id)).fetchone()


def _matches(existing: tuple | None, document: IngestedDocument, chunks: list[DocumentChunk]) -> bool:
    if existing is None:
        return False
    meta = document.metadata
    metadata = (meta.module, meta.week, meta.title, meta.document_type)
    if existing != (*metadata, [c.chunk_id for c in chunks], True):
        raise DocumentConflict(
            "Document already indexed with different settings or metadata. Use replace to update it."
        )
    return True


class KnowledgeStore:
    def __init__(self, database_url: str | None = None):
        self.database_url = database_url or get_settings().database_url

    def is_duplicate(
        self, document: IngestedDocument, chunks: list[DocumentChunk], profile: EmbeddingProfile
    ) -> bool:
        with psycopg.connect(self.database_url) as conn:
            existing = _stored_signature(conn, document.document_id, profile)
        return _matches(existing, document, chunks)

    def contains(self, document_id: str) -> bool:
        with psycopg.connect(self.database_url) as conn:
            return conn.execute(
                "SELECT 1 FROM documents WHERE document_id = %s", (document_id,)
            ).fetchone() is not None

    def delete(self, document_id: str) -> bool:
        with psycopg.connect(self.database_url) as conn:
            _lock_document(conn, document_id)
            return conn.execute(
                "DELETE FROM documents WHERE document_id = %s", (document_id,)
            ).rowcount == 1

    def save(
        self,
        document: IngestedDocument,
        chunks: list[DocumentChunk],
        result: EmbeddingResult,
        *,
        replace: bool = False,
    ) -> Literal["inserted", "duplicate", "replaced"]:
        if not chunks or len(chunks) != len(result.vectors):
            raise ValueError("Provide one embedding per chunk and at least one chunk")
        if document.document_id != document.sha256:
            raise ValueError("Document ID must match its fingerprint")
        pages = {page.page_number: page.text for page in document.pages}
        for index, chunk in enumerate(chunks):
            page = pages.get(chunk.page_number)
            if (
                chunk.document_id != document.document_id
                or chunk.chunk_index != index
                or chunk.metadata != document.metadata
                or chunk.filename != document.filename
                or page is None
                or not 0 <= chunk.start_char < chunk.end_char <= len(page)
                or page[chunk.start_char:chunk.end_char] != chunk.text
            ):
                raise ValueError(f"Invalid provenance for chunk {index}")

        with psycopg.connect(self.database_url) as conn:
            register_vector(conn)
            _lock_document(conn, document.document_id)
            existing = _stored_signature(conn, document.document_id, result)
            meta = document.metadata
            metadata = (meta.module, meta.week, meta.title, meta.document_type)
            if not replace and _matches(existing, document, chunks):
                return "duplicate"
            if existing:
                conn.execute("DELETE FROM documents WHERE document_id = %s", (document.document_id,))
            if meta.module is not None:
                conn.execute("INSERT INTO modules VALUES (%s) ON CONFLICT DO NOTHING", (meta.module,))
            conn.execute("""
                INSERT INTO documents
                    (document_id, filename, page_count, module, week, title, document_type)
                VALUES (%s, %s, %s, %s, %s, %s, %s)
            """, (document.document_id, document.filename, document.page_count, *metadata))
            model_id = conn.execute("""
                INSERT INTO embedding_models (model, revision, dimensions, preprocessing)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (model, revision, dimensions, preprocessing)
                DO UPDATE SET model = EXCLUDED.model RETURNING id
            """, _model_key(result)).fetchone()[0]
            with conn.cursor() as cursor:
                cursor.executemany("""
                    INSERT INTO chunks (chunk_id, document_id, chunk_index, page_number,
                        start_char, end_char, content, strategy, chunk_size, overlap,
                        tokenizer_id, token_count)
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """, [
                    (c.chunk_id, c.document_id, c.chunk_index, c.page_number,
                     c.start_char, c.end_char, c.text, c.strategy, c.chunk_size,
                     c.overlap, c.tokenizer_id, c.token_count)
                    for c in chunks
                ])
                cursor.executemany("""
                    INSERT INTO embeddings (chunk_id, model_id, dimensions, embedding)
                    VALUES (%s, %s, %s, %s)
                """, [
                    (chunk.chunk_id, model_id, result.dimensions, Vector(vector))
                    for chunk, vector in zip(chunks, result.vectors, strict=True)
                ])
            return "replaced" if existing else "inserted"

    def search(self, query: EmbeddingResult, top_k: int = 5) -> list[SearchHit]:
        if top_k < 1 or len(query.vectors) != 1:
            raise ValueError("Search requires one query vector and a positive top_k")
        vector = query.vectors[0]
        if len(vector) != query.dimensions or not any(vector) or not all(map(isfinite, vector)):
            raise ValueError("Query must be a finite, nonzero vector of the declared dimension")
        with psycopg.connect(self.database_url, row_factory=dict_row) as conn:
            register_vector(conn)
            rows = conn.execute("""
                SELECT c.chunk_id, c.document_id, c.chunk_index, c.page_number,
                       c.start_char, c.end_char, c.content AS text, c.strategy,
                       c.chunk_size, c.overlap, c.tokenizer_id, c.token_count, d.filename,
                       jsonb_build_object('module', d.module, 'week', d.week,
                           'title', d.title, 'document_type', d.document_type) AS metadata,
                       e.embedding <=> %s AS distance
                FROM embeddings e JOIN embedding_models m ON m.id = e.model_id
                JOIN chunks c USING (chunk_id) JOIN documents d USING (document_id)
                WHERE m.model = %s AND m.revision = %s AND m.dimensions = %s
                    AND m.preprocessing = %s
                ORDER BY distance, c.chunk_id LIMIT %s
            """, (Vector(vector), *_model_key(query), top_k))
            return [
                SearchHit(DocumentChunk.model_validate(row), 1.0 - row["distance"])
                for row in rows
            ]
