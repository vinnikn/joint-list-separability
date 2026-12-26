"""Where the inputs that live outside the repository are found."""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def dataset_dir() -> Path:
    """The raw dataset: JOINT_LISTS_DATASET if set, else the `dataset` folder beside the repository."""
    return Path(os.environ.get("JOINT_LISTS_DATASET") or REPO.parent / "dataset")


def cache_dir() -> Path:
    """The untracked embedding cache: JOINT_LISTS_CACHE if set, else `cache` in the repository."""
    return Path(os.environ.get("JOINT_LISTS_CACHE") or REPO / "cache")
