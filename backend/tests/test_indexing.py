import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import psycopg
import pymupdf
from fastapi.testclient import TestClient
from psycopg import sql
from psycopg.conninfo import make_conninfo

from app.core.config import get_settings
from app.main import app
from app.services.knowledge_store import KnowledgeStore
from scripts.migrate import migrate


def sample_pdf(text="", password=None):
    with pymupdf.open() as pdf:
        page = pdf.new_page()
        if text:
            page.insert_text((72, 72), text)
        if password:
            return pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw=password)
        return pdf.tobytes()


class UploadTests(unittest.TestCase):
    def test_reject_invalid_uploads(self):
        with TestClient(app) as client:
            for name, contents in [
                ("file.txt", b"hello"), ("file.pdf", b""), ("file.pdf", b"%PDF-broken"),
                ("file.pdf", sample_pdf("private", password="temporary")),
            ]:
                with self.subTest(name=name, size=len(contents)):
                    response = client.post("/api/v1/documents", files={"file": (name, contents)})
                    self.assertEqual(response.status_code, 422, response.text)
            response = client.post("/api/v1/documents", files={"file": ("x.pdf", b"x")},
                                   data={"chunk_size": 8, "overlap": 8})
            self.assertEqual(response.status_code, 422)

    def test_temporary_file_cleanup_and_safe_errors(self):
        paths = []

        def unavailable(path, *args, **kwargs):
            paths.append(path)
            self.assertEqual(path.name, "notes.pdf")
            self.assertTrue(path.is_file())
            raise RuntimeError("private error details")

        with TestClient(app) as client, patch("app.api.routes.documents.index_pdf", unavailable):
            response = client.post("/api/v1/documents", files={"file": ("../notes.pdf", b"pdf")})
        self.assertEqual(response.status_code, 503)
        self.assertNotIn("private", response.text)
        self.assertFalse(paths[0].exists())


@unittest.skipUnless(
    os.getenv("RUN_DB_TESTS") == "1" and os.getenv("RUN_LOCAL_EMBEDDINGS") == "1",
    "requires PostgreSQL and cached MiniLM",
)
class IndexingIntegrationTests(unittest.TestCase):
    def test_cli_and_upload_share_atomic_storage(self):
        schema = "test_" + uuid4().hex
        settings = get_settings()
        with psycopg.connect(settings.database_url) as conn:
            conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(schema)))
        self.addCleanup(self.drop_schema, settings.database_url, schema)
        url = make_conninfo(settings.database_url, options=f"-c search_path={schema},public")
        migrate(url)
        content = sample_pdf("Wireless networks and sensors")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "notes.pdf"
            path.write_bytes(content)
            output = subprocess.check_output(
                [sys.executable, "-m", "scripts.index_pdf", str(path), "--module", "IoT"],
                env={**os.environ, "DATABASE_URL": url},
            )
        report = json.loads(output)
        self.assertEqual(report["status"], "inserted")
        self.assertEqual(report["embeddings_generated"], 1)
        self.assertTrue(KnowledgeStore(url).contains(report["document_id"]))

        with patch.object(settings, "database_url", url), TestClient(app) as client:
            def upload(**data):
                return client.post("/api/v1/documents", files={"file": ("notes.pdf", content)},
                                   data={"module": "IoT", **data})

            duplicate = upload().json()
            self.assertEqual(duplicate["status"], "duplicate")
            self.assertEqual(duplicate["embeddings_generated"], 0)
            self.assertEqual(upload(week="5").status_code, 409)
            self.assertEqual(upload(chunk_size=2).status_code, 409)
            with patch("app.services.embeddings.local.LocalEmbeddingService.embed_batch",
                       side_effect=RuntimeError("model unavailable")):
                self.assertEqual(upload(week="5", replace=True).status_code, 503)
            self.assertEqual(upload().json()["status"], "duplicate")
            new = upload(week="5", replace=True, chunk_size=2).json()
            self.assertEqual(new["status"], "replaced")
            self.assertGreater(new["chunks"], 1)
            self.assertEqual(upload(week="5", chunk_size=2).json()["status"], "duplicate")
            blank = client.post("/api/v1/documents", files={"file": ("blank.pdf", sample_pdf())})
            self.assertEqual(blank.status_code, 422)

    def drop_schema(self, url, schema):
        with psycopg.connect(url) as conn:
            conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(sql.Identifier(schema)))
