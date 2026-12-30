import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.evaluate_retrieval import DATASETS, load_dataset, parse_window
from scripts.retrieval_metrics import Dataset, score_pages


class MetricTests(unittest.TestCase):
    def test_duplicate_pages_keep_their_rank_and_receive_credit_once(self):
        page = ("a.pdf", 5)
        other = ("b.pdf", 5)
        scores = score_pages({page: 1, other: 1}, [page, page, other], 2)
        self.assertEqual(scores["precision"], 0.5)
        self.assertEqual(scores["recall"], 0.5)
        self.assertEqual(scores["hit_rate"], 1)
        self.assertEqual(scores["mrr"], 1)
        self.assertAlmostEqual(scores["ndcg"], 1 / (1 + 1 / math.log2(3)))
        self.assertEqual(score_pages({page: 1, other: 1}, [page, page, other], 3)["recall"], 1)

    def test_graded_ranking_and_short_list(self):
        first, second = ("a", 1), ("a", 2)
        scores = score_pages({first: 3, second: 1}, [("b", 1), second, first], 5)
        self.assertEqual(scores["mrr"], 0.5)
        self.assertEqual(scores["precision"], 0.4)
        self.assertAlmostEqual(scores["ndcg"], (1 / math.log2(3) + 7 / 2) / (7 + 1 / math.log2(3)))

    def test_empty_and_unanswerable(self):
        self.assertEqual(score_pages({}, [], 3), {"empty_result_rate": 1})
        self.assertEqual(score_pages({}, [("a", 1)], 3), {"empty_result_rate": 0})
        self.assertTrue(all(value == 0 for value in score_pages({("a", 1): 1}, [], 3).values()))


class EvaluationDatasetTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "questions.json"
        self.data = json.loads((DATASETS / "development.json").read_text())
        self.data["review_status"] = "provisional"

    def test_provisional_and_holdout_controls(self):
        self.path.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, "Human review"):
            load_dataset(self.path, "development", False)
        load_dataset(self.path, "development", True)
        self.data["split"] = "holdout"
        self.path.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, "Human review"):
            load_dataset(self.path, "holdout", True)
        self.data["review_status"] = "reviewed"
        self.path.write_text(json.dumps(self.data))
        with self.assertRaisesRegex(ValueError, "overlaps"):
            load_dataset(self.path, "holdout", False)

    def test_invalid_evidence_and_windows(self):
        question = next(q for q in self.data["questions"] if q["evidence"])
        question["evidence"][0]["document"] = "missing.pdf"
        with self.assertRaisesRegex(ValueError, "Unknown source"):
            Dataset.model_validate(self.data)
        self.assertEqual(parse_window("token:32:8").overlap, 8)
        self.assertEqual(parse_window("character:800:0").chunk_size, 800)
