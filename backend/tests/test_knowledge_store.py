import os
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from uuid import uuid4

import psycopg
import pymupdf
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core.config import get_settings
from app.models.document import DocumentMetadata
from app.services.document_chunking import chunk_document
from app.services.document_ingestion import DocumentIngestionService
from app.services.embeddings.base import EmbeddingResult
from app.services.knowledge_store import KnowledgeStore
from scripts.migrate import migrate


@unittest.skipUnless(os.getenv("RUN_DB_TESTS") == "1", "requires PostgreSQL with pgvector")
class KnowledgeStoreTests(unittest.TestCase):
    def setUp(self):
        self.url = get_settings().database_url
        schema = "test_" + uuid4().hex
        with psycopg.connect(self.url) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        self.addCleanup(self.drop_schema, schema)
        url = make_conninfo(self.url, options=f"-c search_path={schema},public")
        self.assertTrue(migrate(url))
        self.assertEqual(migrate(url), [])
        self.store = KnowledgeStore(url)
        self.doc = self.document("first")
        self.chunks = chunk_document(self.doc)
        self.batch = EmbeddingResult([[1, 0], [0, 1]], "test", "v1", 2, {"norm": True}, 0)
        self.query = replace(self.batch, vectors=[[0, 1]])

    def drop_schema(self, schema):
        with psycopg.connect(self.url) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))

    def document(self, heading):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.pdf"
            with pymupdf.open() as pdf:
                pdf.new_page().insert_text((72, 72), heading)
                pdf.new_page().insert_text((72, 72), "second")
                pdf.save(path)
            return DocumentIngestionService().ingest_pdf(
                path, DocumentMetadata(module="Networks", week="5", document_type="slides")
            )

    def test_concurrent_duplicate_delete_and_reingest(self):
        def save():
            return self.store.save(self.doc, self.chunks, self.batch)

        with ThreadPoolExecutor(max_workers=2) as pool:
            results = [pool.submit(save) for _ in range(2)]
        self.assertCountEqual([r.result() for r in results], ["inserted", "duplicate"])
        self.assertTrue(self.store.contains(self.doc.document_id))
        hits = self.store.search(self.query)
        self.assertEqual([hit.chunk for hit in hits], self.chunks[::-1])
        self.assertEqual([hit.score for hit in hits], [1.0, 0.0])
        self.assertTrue(self.store.delete(self.doc.document_id))
        self.assertFalse(self.store.delete(self.doc.document_id))
        self.assertEqual(self.store.search(self.query), [])
        self.assertEqual(save(), "inserted")

    def test_isolated_spaces_and_exact_top_k(self):
        self.store.save(self.doc, self.chunks, self.batch)
        other = self.document("different")
        larger = replace(self.batch, dimensions=3, vectors=[[1, 0, 0], [0, 1, 0]])
        self.store.save(other, chunk_document(other), larger)
        self.assertEqual(len(self.store.search(self.query)), 2)
        self.assertEqual(self.store.search(self.query, 1)[0].chunk, self.chunks[1])
        for change in ({"revision": "v2"}, {"model": "other"}, {"preprocessing": {}}):
            self.assertEqual(self.store.search(replace(self.query, **change)), [])

    def test_replacement_and_rollback(self):
        self.store.save(self.doc, self.chunks, self.batch)
        changed = replace(self.batch, revision="v2")
        with self.assertRaises(ValueError):
            self.store.save(self.doc, self.chunks, changed)
        invalid = replace(changed, vectors=[[1, 0], [0, 0]])
        with self.assertRaises(psycopg.errors.CheckViolation):
            self.store.save(self.doc, self.chunks, invalid, replace=True)
        self.assertEqual(len(self.store.search(self.query)), 2)
        self.assertEqual(self.store.save(self.doc, self.chunks, changed, replace=True), "replaced")
        self.assertEqual(self.store.search(self.query), [])
        self.assertEqual(len(self.store.search(replace(self.query, revision="v2"))), 2)

    def test_invalid_provenance_and_counts(self):
        with self.assertRaises(ValueError):
            self.store.save(self.doc, self.chunks, self.query)
        self.chunks[0].text = "wrong"
        with self.assertRaises(ValueError):
            self.store.save(self.doc, self.chunks, self.batch)
        self.assertFalse(self.store.contains(self.doc.document_id))

    def test_search_api_filters_before_ranking(self):
        from unittest.mock import patch

        from fastapi.testclient import TestClient

        from app.main import app

        self.store.save(self.doc, self.chunks, self.batch)
        other = self.document("second second second")
        other.metadata = DocumentMetadata(module="Other", week="6")
        self.store.save(other, chunk_document(other), self.batch)
        with TestClient(app) as client, patch(
            "app.services.retrieval.KnowledgeStore", return_value=self.store
        ), patch("app.services.retrieval.create_embedding_service") as factory:
            factory.return_value.embed.return_value = self.query
            for strategy in ("keyword", "vector", "hybrid"):
                def search(**filters):
                    response = client.post("/api/v1/search", json={
                        "query": "second", "strategy": strategy, "top_k": 1, **filters,
                    })
                    self.assertEqual(response.status_code, 200, response.text)
                    return response.json()["results"]

                for filters in ({"module": "Networks"}, {"week": "5"},
                                {"document_id": self.doc.document_id}):
                    results = search(**filters)
                    self.assertEqual(len(results), 1)
                    self.assertEqual(results[0]["chunk"], self.chunks[1].model_dump())
                self.assertEqual(search(module="Networks", week="6"), [])
                self.assertEqual(search(module="Networks' OR TRUE --"), [])
            self.assertEqual(client.post("/api/v1/search", json={"query": "the is"}).json()["results"], [])
