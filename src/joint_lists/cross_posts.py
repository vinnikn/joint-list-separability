"""Cross-posts: the same or nearly the same text on more than one politician's page."""
from collections.abc import Iterator

import numpy as np
import pandas as pd
from scipy.sparse import csr_array

GRAM = 5  # characters
ROWS = 500  # texts matched at a time, which bounds the memory used


def find_cross_posts(posts: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Every post beside every post on another page with the same or nearly the same text, so each match is two rows.

    Two texts are nearly the same if the Jaccard index of their sets of character five-grams is at least `threshold`.
    A text under five characters has no five-grams and matches only an identical text. No text matches nothing.
    """
    posts = posts.loc[posts.text != "", ["post_id", "page", "text"]]
    numbers, texts = pd.factorize(posts.text)
    posts = posts[["post_id", "page"]].assign(number=numbers)
    same = np.arange(len(texts))
    near = np.array([(i, j) for i, j in _near(list(texts), threshold)], dtype=int).reshape(-1, 2)
    matches = pd.DataFrame({"number": np.concatenate([same, near[:, 0], near[:, 1]]),
                            "other_number": np.concatenate([same, near[:, 1], near[:, 0]])})
    found = posts.merge(matches, on="number").merge(posts.add_prefix("other_"), on="other_number")
    return found.loc[found.page != found.other_page, ["post_id", "page", "other_post_id", "other_page"]].reset_index(drop=True)


def _near(texts: list[str], threshold: float) -> Iterator[tuple[int, int]]:
    """Each two different texts whose five-gram sets overlap by at least the threshold, once. Exact, not approximate."""
    grams = _five_grams(texts)
    sizes = np.diff(grams.indptr)
    order = np.argsort(sizes, kind="stable")
    order = order[sizes[order] > 0]
    grams, sizes = grams[order], sizes[order]
    for first in range(0, len(order), ROWS):
        rows = slice(first, first + ROWS)
        # The index is at most the smaller set's size over the larger's, so longer texts than these cannot match.
        last = first + np.count_nonzero(sizes[rows][-1] / sizes[first:] >= threshold)
        shared = (grams[rows] @ grams[first:last].T).tocoo()
        i, j = shared.row + first, shared.col + first
        near = (i < j) & (shared.data / (sizes[i] + sizes[j] - shared.data) >= threshold)
        yield from zip(order[i[near]], order[j[near]])


def _five_grams(texts: list[str]) -> csr_array:
    """One row per text and one column per five-gram, 1 where the text contains it."""
    known: dict[str, int] = {}
    rows = [sorted({known.setdefault(text[at:at + GRAM], len(known)) for at in range(len(text) - GRAM + 1)}) for text in texts]
    ends = np.cumsum([0, *map(len, rows)])
    columns = np.fromiter((column for row in rows for column in row), dtype=np.int32, count=ends[-1])
    return csr_array((np.ones(ends[-1], dtype=np.int32), columns, ends), shape=(len(texts), len(known)))
