import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.main import app
from app.models.chunk import DocumentChunk
from app.models.document import DocumentMetadata
from app.services.knowledge_store import SearchHit
from app.services.retrieval import fuse


def hit(key, score):
    chunk = DocumentChunk(
        chunk_id=key, document_id="a" * 64, filename="test.pdf", metadata=DocumentMetadata(),
        page_number=1, chunk_index=0, start_char=0, end_char=1, text=key,
        strategy="fixed-character-v1", chunk_size=800, overlap=0,
    )
    return SearchHit(chunk, score)


class SearchTests(unittest.TestCase):
    def test_fusion_uses_ranks_deduplicates_and_breaks_ties(self):
        keyword = [hit("c", 100), hit("b", 3)]
        vector = [hit("a", 0.9), hit("b", 0.1)]
        results = fuse(keyword, vector, 3)
        self.assertEqual([r.chunk.chunk_id for r in results], ["b", "a", "c"])
        self.assertAlmostEqual(results[0].score, 2 / 62)
        self.assertEqual((results[0].keyword_rank, results[0].vector_rank), (2, 2))
        self.assertIsNone(results[1].keyword_rank)
        self.assertEqual(fuse([], vector, 1)[0].chunk.chunk_id, "a")
        self.assertEqual(fuse([], [], 5), [])

    def test_keyword_needs_no_encoder_and_allows_no_matches(self):
        with TestClient(app) as client, patch(
            "app.services.retrieval.create_embedding_service"
        ) as factory, patch(
            "app.services.retrieval.KnowledgeStore.candidates", return_value=([], [])
        ):
            response = client.post("/api/v1/search", json={"query": "unknown"})
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["results"], [])
            factory.assert_not_called()

    def test_validation_and_unavailable_service(self):
        with TestClient(app) as client:
            for invalid in [
                {"query": "  "}, {"top_k": 0}, {"top_k": 101}, {"strategy": "bad"},
                {"document_id": "bad"}, {"module": " "}, {"query": "a\x00b"},
                {"unknown_filter": "ignored"},
            ]:
                with self.subTest(invalid=invalid):
                    response = client.post("/api/v1/search", json={"query": "test", **invalid})
                    self.assertEqual(response.status_code, 422)
            with patch("app.services.retrieval.KnowledgeStore.candidates",
                       side_effect=RuntimeError("internal database details")):
                response = client.post("/api/v1/search", json={"query": "test"})
                self.assertEqual(response.status_code, 503)
                self.assertNotIn("internal database details", response.text)
