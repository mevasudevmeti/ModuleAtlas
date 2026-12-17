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
