from collections.abc import Sequence
from functools import lru_cache
from math import isfinite
from pathlib import Path
from time import perf_counter

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType
from huggingface_hub import hf_hub_download

from app.services.embeddings.base import EmbeddingProfile, EmbeddingResult, EmbeddingService
from app.services.minilm import MODEL_ID, REVISION, TOKENIZER_ID, load_tokenizer

DIMENSIONS = 384
MAX_TOKENS = 256

# FastEmbed's built-in alias uses a different repository. Register the original
# Sentence Transformers export so chunking and encoding share a pinned snapshot.
TextEmbedding.add_custom_model(
    model=TOKENIZER_ID,
    pooling=PoolingType.MEAN,
    normalization=True,
    sources=ModelSource(hf=MODEL_ID),
    model_file="onnx/model.onnx",
    dim=DIMENSIONS,
)


@lru_cache(maxsize=1)
def load_model() -> TextEmbedding:
    config = hf_hub_download(MODEL_ID, "config.json", revision=REVISION, token=False)
    for filename in ("tokenizer_config.json", "special_tokens_map.json", "tokenizer.json", "onnx/model.onnx"):
        hf_hub_download(MODEL_ID, filename, revision=REVISION, token=False)
    return TextEmbedding(
        model_name=TOKENIZER_ID,
        specific_model_path=str(Path(config).parent),
        providers=["CPUExecutionProvider"],
        threads=2,
    )


class LocalEmbeddingService(EmbeddingService):
    profile = EmbeddingProfile(
        model=MODEL_ID,
        revision=REVISION,
        dimensions=DIMENSIONS,
        preprocessing={
            "tokenizer": TOKENIZER_ID,
            "max_tokens": MAX_TOKENS,
            "truncation": False,
            "pooling": "mean",
            "normalized": True,
        },
    )

    def __init__(self, batch_size: int = 16):
        if batch_size < 1:
            raise ValueError("batch_size must be positive")
        self.batch_size = batch_size

    def embed_batch(self, texts: Sequence[str]) -> EmbeddingResult:
        if isinstance(texts, (str, bytes)) or not texts:
            raise ValueError("Provide a non-empty sequence of texts")
        for index, text in enumerate(texts):
            if not isinstance(text, str) or not text.strip():
                raise ValueError(f"Input {index} must be a non-blank string")

        try:
            tokenizer = load_tokenizer()
        except Exception as exc:
            raise RuntimeError("Could not load the pinned MiniLM tokenizer") from exc

        for index, text in enumerate(texts):
            length = len(tokenizer.encode(text))
            if length <= 2:
                raise ValueError(f"Input {index} has no content tokens")
            if length > MAX_TOKENS:
                raise ValueError(f"Input {index} exceeds 254 content tokens. Split it first.")

        try:
            model = load_model()
        except Exception as exc:
            raise RuntimeError(
                "Could not load MiniLM. Check the model cache or allow the initial download."
            ) from exc

        start = perf_counter()
        try:
            vectors = [v.tolist() for v in model.embed(list(texts), batch_size=self.batch_size)]
        except Exception as exc:
            raise RuntimeError("Local MiniLM inference failed") from exc
        latency_ms = (perf_counter() - start) * 1000
        if len(vectors) != len(texts):
            raise RuntimeError("MiniLM returned an unexpected number of vectors")
        for vector in vectors:
            if len(vector) != DIMENSIONS or not all(map(isfinite, vector)) or not any(vector):
                raise RuntimeError("MiniLM returned an invalid vector")

        return EmbeddingResult(
            vectors=vectors,
            model=self.profile.model,
            revision=self.profile.revision,
            dimensions=self.profile.dimensions,
            latency_ms=latency_ms,
            preprocessing=self.profile.preprocessing.copy(),
        )
