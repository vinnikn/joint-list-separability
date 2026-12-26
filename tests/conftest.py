import pytest

from joint_lists.paths import dataset_dir
from joint_lists.raw_posts import POSTS_FILE, load_raw_posts


@pytest.fixture(scope="session")
def raw_posts():
    """The real posts. Tests using this are skipped when the dataset is absent."""
    if not (dataset_dir() / POSTS_FILE).exists():
        pytest.skip(f"dataset absent: no posts under {dataset_dir()} (set JOINT_LISTS_DATASET)")
    return load_raw_posts()
