from bisect import bisect_left
from collections.abc import Iterator
from functools import lru_cache

from huggingface_hub import hf_hub_download
from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError
from tokenizers import Tokenizer

MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
TOKENIZER_ID = f"{MODEL_ID}@{REVISION}"


@lru_cache(maxsize=1)
def load_tokenizer() -> Tokenizer:
    try:
        path = hf_hub_download(MODEL_ID, "tokenizer.json", revision=REVISION, token=False)
    except (LocalEntryNotFoundError, HfHubHTTPError) as exc:
        raise RuntimeError(
            "MiniLM tokenizer unavailable. Run token chunking once with access to huggingface.co."
        ) from exc
    tokenizer = Tokenizer.from_file(path)
    tokenizer.no_padding()
    tokenizer.no_truncation()
    return tokenizer


def token_windows(text: str, size: int, overlap: int) -> Iterator[tuple[int, int, int]]:
    """Return page character spans and standalone content-token counts."""
    tokenizer = load_tokenizer()
    page = tokenizer.encode(text, add_special_tokens=False)
    starts = [left for left, _ in page.offsets]
    if not starts:
        return

    start = 0
    while start < len(text):
        # Keep spaces between tokens in the preceding excerpt for reconstruction.
        stop = bisect_left(starts, start) + size
        end = starts[stop] if stop < len(starts) else len(text)
        window = tokenizer.encode(text[start:end], add_special_tokens=False)
        # WordPiece fragments can expand when encoded outside the original word.
        while len(window) > size:
            end = start + window.offsets[size][0]
            window = tokenizer.encode(text[start:end], add_special_tokens=False)

        yield start, end, len(window)
        if end == len(text):
            break

        # Retain as much overlap as possible while advancing at least one token.
        retained = min(overlap, len(window) - 1)
        start = start + window.offsets[-retained][0] if retained > 0 else end
