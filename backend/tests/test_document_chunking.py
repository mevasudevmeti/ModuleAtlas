import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import pymupdf
from pydantic import ValidationError

from app.models.document import DocumentMetadata
from app.services.document_chunking import CharacterChunkingConfig, chunk_document
from app.services.document_ingestion import DocumentIngestionService


class CharacterChunkingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "lecture.pdf"
        with pymupdf.open() as pdf:
            pdf.new_page().insert_text((72, 72), "abcdefgh")
            pdf.new_page()
            pdf.new_page().insert_text((72, 72), "ab")
            pdf.save(self.path)
        metadata = DocumentMetadata(module="Networks", week="2", document_type="slides")
        self.document = DocumentIngestionService().ingest_pdf(self.path, metadata)
        self.config = CharacterChunkingConfig(chunk_size=5, overlap=2)

    def test_overlap_order_and_provenance(self):
        chunks = chunk_document(self.document, self.config)
        self.assertEqual(
            [(c.chunk_index, c.page_number, c.start_char, c.end_char, c.text) for c in chunks],
            [(0, 1, 0, 5, "abcde"), (1, 1, 3, 8, "defgh"), (2, 3, 0, 2, "ab")],
        )
        for chunk in chunks:
            page = self.document.pages[chunk.page_number - 1]
            self.assertEqual(chunk.text, page.text[chunk.start_char:chunk.end_char])
            self.assertEqual(chunk.document_id, self.document.sha256)
            self.assertEqual(chunk.filename, self.path.name)
            self.assertEqual(chunk.metadata, self.document.metadata)

    def test_unicode_whitespace_and_partial_tail(self):
        self.document.pages[0].text = "é🙂  漢字!"
        self.document.pages[2].text = " \n "
        chunks = chunk_document(self.document, CharacterChunkingConfig(chunk_size=4))
        self.assertEqual([(c.start_char, c.end_char, c.text) for c in chunks],
                         [(0, 4, "é🙂  "), (4, 7, "漢字!")])

    def test_deterministic_configuration_specific_ids(self):
        def ids(config):
            return [c.chunk_id for c in chunk_document(self.document, config)]
        original = ids(self.config)
        self.assertEqual(len(original), len(set(original)))
        self.assertEqual(original, ids(self.config))
        self.assertTrue(set(original).isdisjoint(ids(CharacterChunkingConfig(chunk_size=5))))

    def test_invalid_config(self):
        for size, overlap in [(0, 0), (-1, 0), (5, -1), (5, 5), (5, 6)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValidationError):
                CharacterChunkingConfig(chunk_size=size, overlap=overlap)

    def test_cli_ingests_pdf_and_reports_counts(self):
        output = subprocess.check_output([
            sys.executable, "-m", "scripts.inspect_chunks", str(self.path),
            "--chunk-size", "5", "--overlap", "2",
        ])
        report = json.loads(output)
        self.assertEqual((report["pages"], report["pages_with_chunks"], report["chunk_count"]),
                         (3, 2, 3))
        self.assertEqual(report["chunks"][1]["text"], "defgh")
