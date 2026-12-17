import math
import os
import unittest
from array import array
from unittest.mock import patch

from app.core.config import Settings
from app.services.embeddings.factory import create_embedding_service
from app.services.embeddings.local import DIMENSIONS, LocalEmbeddingService
from app.services.minilm import MODEL_ID, REVISION


class EmbeddingTests(unittest.TestCase):
    def setUp(self):
        self.service = LocalEmbeddingService(batch_size=2)
        self.tokenizer = self.enterContext(
            patch("app.services.embeddings.local.load_tokenizer")
        ).return_value
        self.tokenizer.encode.return_value = [101, 123, 102]
        self.load = self.enterContext(patch("app.services.embeddings.local.load_model"))

    def test_factory(self):
        with patch("app.services.embeddings.factory.get_settings") as settings:
            settings.return_value = Settings(embedding_provider="local", embedding_batch_size=3)
            self.assertEqual(create_embedding_service().batch_size, 3)
            settings.return_value = Settings(embedding_provider="unknown")
            with self.assertRaisesRegex(ValueError, "Unsupported"):
                create_embedding_service()

    def test_metadata_and_batch_order(self):
        vectors = [array("f", [sign] + [0] * 383) for sign in (1, -1)]
        self.load.return_value.embed.return_value = iter(vectors)
        result = self.service.embed_batch(["one", "two"])
        self.assertEqual(result.vectors, [v.tolist() for v in vectors])
        self.load.return_value.embed.assert_called_once_with(["one", "two"], batch_size=2)
        self.assertEqual((result.model, result.revision), (MODEL_ID, REVISION))
        self.assertEqual(result.dimensions, DIMENSIONS)
        self.assertFalse(result.preprocessing["truncation"])
        self.assertGreaterEqual(result.latency_ms, 0)

    def test_reject_invalid_input_before_inference(self):
        for texts in ([], "query", ["one", "  "], [None]):
            with self.subTest(texts=texts), self.assertRaises(ValueError):
                self.service.embed_batch(texts)
        for count in (2, 257):
            self.tokenizer.encode.return_value = [0] * count
            with self.assertRaises(ValueError):
                self.service.embed("sample")
        self.load.assert_not_called()

    def test_invalid_outputs_and_failures(self):
        for output in ([], [array("f", [1])], [array("f", [math.nan] * DIMENSIONS)],
                       [array("f", [0] * DIMENSIONS)]):
            self.load.return_value.embed.return_value = output
            with self.assertRaises(RuntimeError):
                self.service.embed("sample")
        self.load.return_value.embed.side_effect = RuntimeError("inference")
        with self.assertRaisesRegex(RuntimeError, "inference failed"):
            self.service.embed("sample")
        self.load.side_effect = OSError("no weights")
        with self.assertRaisesRegex(RuntimeError, "model cache"):
            self.service.embed("sample")


@unittest.skipUnless(os.getenv("RUN_LOCAL_EMBEDDINGS") == "1", "requires cached MiniLM")
class LocalIntegrationTests(unittest.TestCase):
    def test_query_matches_batch_and_limit(self):
        service = LocalEmbeddingService(batch_size=2)
        text = "Wireless sensor networks"
        query = service.embed(text).vectors[0]
        batch = service.embed_batch(["short", text, "one " * 254])
        self.assertEqual(len(batch.vectors), 3)
        for vector in batch.vectors:
            self.assertEqual(len(vector), 384)
            self.assertAlmostEqual(math.hypot(*vector), 1, places=5)
        self.assertLess(math.dist(query, batch.vectors[1]), 1e-5)
        self.assertGreater(math.dist(query, batch.vectors[0]), 0.1)
        with self.assertRaisesRegex(ValueError, "254"):
            service.embed("one " * 255)
