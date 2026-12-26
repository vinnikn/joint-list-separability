"""Synthetic posts by invented politicians whose vocabulary, post length and dates are controlled."""
import numpy as np
import pandas as pd

LETTERS = list("אבגדהוזחטילמנסעפצקרשת")
MEDIA = ["Photo", "Video", "Link", "None"]


def vocabulary(seed: int, words: int = 60) -> list[str]:
    """Invented words of 4 to 7 Hebrew letters. Two seeds give two vocabularies, in practice with no word in common."""
    rng = np.random.default_rng(seed)
    return ["".join(rng.choice(LETTERS, rng.integers(4, 8))) for _ in range(words)]


def write_posts(page, words, start, end, n, seed=0, length=(10, 20)) -> pd.DataFrame:
    """`n` posts by `page`, dated from `start` up to but not including `end`, in the columns of the raw posts.

    Each post draws its words at random from `words`; its number of words lies within `length`, ends included.
    Concatenate several calls to give a politician another vocabulary or post length after a date.
    """
    rng = np.random.default_rng([seed, *f"{page} {start}".encode()])
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    return pd.DataFrame({
        "post_id": [f"{page}/{start:%Y%m%d}/{i}" for i in range(n)],
        "page": page,
        "time": start + pd.to_timedelta(rng.uniform(0, (end - start).total_seconds() - 1, n), unit="s"),
        "text": [" ".join(rng.choice(words, rng.integers(length[0], length[1] + 1))) for _ in range(n)],
        "media": rng.choice(MEDIA, n),
    })


def word_vectors(texts: list[str]) -> np.ndarray:
    """A stand-in for the language model: a text is the mean of its words' vectors, and a word's vector is always the same."""
    def vector(word):
        return np.random.default_rng(list(word.encode())).normal(size=256)
    return np.array([np.mean([vector(word) for word in text.split()], axis=0) for text in texts])
