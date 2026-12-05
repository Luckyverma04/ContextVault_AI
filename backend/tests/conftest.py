. : AuthorizationManager check failed.
At line:1 char:3
+ . 'C:\Users\Lucky\OneDrive\Documents\WindowsPowerShell\profile.ps1'
+   ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
    + CategoryInfo          : SecurityError: (:) [], PSSecurityException
    + FullyQualifiedErrorId : UnauthorizedAccess
import os
import re
import zlib

import numpy as np
import pytest

# Tests must never inherit a database URL from the repository's developer .env.
# Individual PostgreSQL integration runs must provide TEST_DATABASE_URL explicitly.
os.environ.setdefault("PYTHON_DOTENV_DISABLED", "true")

from app.core.config import Settings


@pytest.fixture
def settings(tmp_path):
    return Settings(
        videos_dir=tmp_path / "videos",
        audios_dir=tmp_path / "audios",
        transcripts_dir=tmp_path / "jsons",
        index_path=tmp_path / "index.joblib",
        chunk_target_seconds=45.0,
        chunk_overlap_seconds=10.0,
        embed_batch_size=2,
    )


def fake_embed(texts, settings=None, dim=256):
    """Deterministic bag-of-words embedder: lets tests check real retrieval behaviour
    without Ollama. Texts sharing words get a high cosine similarity."""
    out = np.zeros((len(texts), dim), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            out[row, zlib.crc32(token.encode()) % dim] += 1.0
    return out


def fake_embed_query(text, settings=None):
    return fake_embed([text], settings)[0]

