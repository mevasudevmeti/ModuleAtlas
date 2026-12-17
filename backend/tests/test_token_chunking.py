import unittest
from unittest.mock import patch

from pydantic import ValidationError
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace

from app.models.document import DocumentMetadata, DocumentPage, IngestedDocument
from app.services.document_chunking import TokenChunkingConfig, chunk_document
from app.services.token_chunking import TOKENIZER_ID


class TokenChunkingTests(unittest.TestCase):
    def setUp(self):
        # An in-memory WordPiece vocabulary keeps unit tests independent of the Hub.
        words = ["[UNK]", "one", "two", "three", "four", "a", "##bc", "b", "##c"]
        self.tokenizer = Tokenizer(WordPiece({word: i for i, word in enumerate(words)}))
        self.tokenizer.pre_tokenizer = Whitespace()
        self.enterContext(patch(
            "app.services.token_chunking.load_tokenizer", return_value=self.tokenizer
        ))

    def document(self, *pages):
        # Only the extracted page text and page number are inputs to segmentation.
        return IngestedDocument(
            document_id="doc", filename="notes.pdf", sha256="doc", page_count=len(pages),
            metadata=DocumentMetadata(module="Networks"),
            pages=[
                DocumentPage.model_construct(page_number=i, text=text)
                for i, text in enumerate(pages, 1)
            ],
        )

    def test_overlap_sparse_pages_and_ids(self):
        document = self.document("one two three four", "", "  ", "漢")
        config = TokenChunkingConfig(chunk_size=3, overlap=1)
        chunks = chunk_document(document, config)
        self.assertEqual(chunks, chunk_document(document, config))
        self.assertEqual(len({c.chunk_id for c in chunks}), 3)
        self.assertEqual(
            [(c.page_number, c.text, c.token_count) for c in chunks],
            [(1, "one two three ", 3), (1, "three four", 2), (4, "漢", 1)],
        )
        self.assertEqual(chunks[0].tokenizer_id, TOKENIZER_ID)
        self.assertEqual(chunks[0].metadata, document.metadata)
        self.assertNotEqual(chunks[-1].chunk_id, chunk_document(document)[-1].chunk_id)

    def test_full_unicode_page_survives_multiple_windows(self):
        text = "  é🙂 漢字\n" + "one two " * 300
        chunks = chunk_document(self.document(text), TokenChunkingConfig())
        self.assertEqual("".join(c.text for c in chunks), text)
        for chunk in chunks:
            self.assertEqual(chunk.text, text[chunk.start_char:chunk.end_char])
            self.assertLessEqual(chunk.token_count, 128)

    def test_retokenized_wordpiece_respects_budget(self):
        # abc encodes as a + ##bc, while standalone bc encodes as b + ##c.
        chunks = chunk_document(self.document("abc"), TokenChunkingConfig(chunk_size=1))
        self.assertEqual([c.text for c in chunks], ["a", "b", "c"])
        self.assertTrue(all(c.token_count == 1 for c in chunks))

    def test_invalid_token_windows(self):
        for size, overlap in [(0, 0), (255, 0), (8, -1), (8, 8), (8, 9)]:
            with self.subTest(size=size, overlap=overlap), self.assertRaises(ValidationError):
                TokenChunkingConfig(chunk_size=size, overlap=overlap)
