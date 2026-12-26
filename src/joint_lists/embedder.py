"""The embedder of the proposed approach: a post is the mean of a language model's last-layer token vectors.

What the vector of a text is, fixed by convention:

- The mean is over every token the model is given for the text, its opening [CLS] and closing [SEP] included, as is
  usual for mean pooling. Padding is not counted. The layer is taken as it comes; nothing is scaled or fine-tuned.
- A text longer than the model's limit of 512 tokens is represented by its first 510 and the two special ones.
- The model computes in single precision, on the graphics card and on the processor alike. The two, and batches of
  different make-up, differ by rounding only; the cache makes a text's vector one and the same for good.
- The text is split the way the model's own files say. A placeholder of the mask is ordinary text to the model.
"""
import hashlib
import json
import re
import sqlite3
from contextlib import closing
from importlib.metadata import version
from pathlib import Path

import numpy as np

from .paths import cache_dir
from .scorer import Embedder
from .settings import LanguageModel

BATCH = 32  # texts
MAX_TOKENS = 512  # the limit of AlephBERT and of DictaBERT
CARD_MEMORY = 3 * 2**30  # bytes this process may take on the graphics card, which may also drive a screen
VECTOR = "mean of the last layer with [CLS] and [SEP], first 512 tokens, float32"  # change it when any of that changes


def language_model(model: LanguageModel) -> Embedder:
    """The embedder for a model, with the cache. The model is loaded, and at first downloaded, when a text needs it."""
    if not re.fullmatch("[0-9a-f]{40}", model.revision):
        raise ValueError(f"the revision of {model.name} must be a full commit hash, not {model.revision!r}")
    # The version is part of the key because the way a text is split has changed between versions of transformers.
    embed = cached(_Model(model), model.name, model.revision, VECTOR, f"transformers {version('transformers')}")
    embed.model = model  # whose vectors these are
    return embed


def cached(embedder: Embedder, *identity: str) -> Embedder:
    """The embedder with its vectors kept in cache_dir()/embeddings.sqlite. A text is embedded only if it has none yet.

    `identity` is everything besides the text that changes a vector. The first vector stored for a text is the one
    everybody gets, also when two processes embed it at the same time, so equal texts have exactly equal vectors.
    Vectors are stored as they come, in single precision, and returned in double precision, in which the classifier
    then computes.
    """
    def embed(texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0))
        key = {text: hashlib.sha256(json.dumps([*identity, text]).encode()).digest() for text in texts}
        cache_dir().mkdir(parents=True, exist_ok=True)
        # isolation_level=None: transactions are begun by hand. The timeout is the wait for another process's write.
        with closing(sqlite3.connect(cache_dir() / "embeddings.sqlite", timeout=300, isolation_level=None)) as cache:
            cache.execute("CREATE TABLE IF NOT EXISTS vectors (key BLOB PRIMARY KEY, vector BLOB NOT NULL)")

            def stored(text: str) -> bytes | None:
                row = cache.execute("SELECT vector FROM vectors WHERE key = ?", (key[text],)).fetchone()
                return row and row[0]

            # Texts of similar length go together, which leaves little padding.
            missing = sorted((text for text in key if stored(text) is None), key=lambda text: (len(text), text))
            for start in range(0, len(missing), BATCH):
                batch = missing[start:start + BATCH]
                vectors = np.asarray(embedder(batch), dtype=np.float32)
                cache.execute("BEGIN IMMEDIATE")
                cache.executemany("INSERT OR IGNORE INTO vectors VALUES (?, ?)",
                                  [(key[text], vector.tobytes()) for text, vector in zip(batch, vectors, strict=True)])
                cache.execute("COMMIT")
            vector = {text: np.frombuffer(stored(text), dtype=np.float32) for text in key}
        return np.array([vector[text] for text in texts], dtype=float)
    return embed


def snapshot(name: str, revision: str, download: bool = True) -> Path | None:
    """The folder with the model's files in the local Hugging Face cache; None if they are not there and may not be
    downloaded. The weights are the safetensors file, or the pickle file where a repository has no other."""
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    for local_only in (True, False) if download else (True,):
        for weights in ("model.safetensors", "pytorch_model.bin"):
            try:
                folder = Path(snapshot_download(name, revision=revision, local_files_only=local_only,
                                                allow_patterns=["*.json", "vocab.txt", weights]))
            except LocalEntryNotFoundError:
                continue
            if (folder / weights).exists():
                return folder
    if download:
        raise FileNotFoundError(f"{name} has no weights at {revision}")
    return None


class _Model:
    """Embeds one batch. It uses the graphics card if there is one with room, and the processor from then on if not."""

    def __init__(self, model: LanguageModel):
        self.source = model
        self.model = None

    def __call__(self, texts: list[str]) -> np.ndarray:
        if self.model is None:
            self._load()
        tokens = self.tokenizer(texts, truncation=True, max_length=MAX_TOKENS, padding=True, return_tensors="pt")
        if self.device == "cuda":
            try:
                return self._mean(tokens)
            except RuntimeError as error:  # out of memory, or the card is gone
                self._leave_card(error)
        return self._mean(tokens)

    def _load(self) -> None:
        import torch
        from transformers import AutoModel, AutoTokenizer, PreTrainedTokenizerFast
        folder = snapshot(self.source.name, self.source.revision)
        # AutoTokenizer rebuilds a BERT tokenizer from the vocabulary and passes over the splitting rules that DictaBERT
        # has in its tokenizer.json. AlephBERT has a vocabulary only.
        tokenizer = PreTrainedTokenizerFast if (folder / "tokenizer.json").exists() else AutoTokenizer
        self.tokenizer = tokenizer.from_pretrained(folder)
        self.model, report = AutoModel.from_pretrained(
            folder, dtype=torch.float32, weights_only=True, add_pooling_layer=False, output_loading_info=True)
        if report["missing_keys"] or report["mismatched_keys"]:
            raise ValueError(f"{self.source.name} lacks weights: {report}")
        self.model.eval()
        torch.set_num_threads(min(8, torch.get_num_threads()))  # leaves processor threads for other work
        self.device = "cpu"
        if torch.cuda.is_available():
            try:
                share = CARD_MEMORY / torch.cuda.get_device_properties(0).total_memory
                torch.cuda.set_per_process_memory_fraction(min(share, 1.0))
                self.model.to("cuda")
                self.device = "cuda"
            except RuntimeError as error:
                self._leave_card(error)
        print(f"{self.source.name} runs on {'the graphics card' if self.device == 'cuda' else 'the processor'}")

    def _leave_card(self, error: RuntimeError) -> None:
        import torch
        print(f"the graphics card cannot be used, going on on the processor: {str(error).split('. ')[0]}")
        self.device = "cpu"
        self.model.to("cpu")
        torch.cuda.empty_cache()

    def _mean(self, tokens) -> np.ndarray:
        import torch
        with torch.inference_mode():
            tokens = tokens.to(self.device)
            layer = self.model(**tokens).last_hidden_state
            counts = tokens["attention_mask"][:, :, None].to(layer.dtype)
            return ((layer * counts).sum(1) / counts.sum(1)).cpu().numpy()
