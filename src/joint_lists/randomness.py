"""Random generators that depend on what is drawn, not on the order in which it is drawn."""
import hashlib

import numpy as np


def generator(seed: int, *identity) -> np.random.Generator:
    """The generator for one draw, named by `identity` (for example pair, dates, size and sample)."""
    digest = hashlib.sha256("\n".join(map(str, (seed, *identity))).encode()).digest()
    return np.random.default_rng(int.from_bytes(digest))
