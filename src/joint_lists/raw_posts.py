"""Read the raw posts. The dataset is only ever read, never written to."""
from pathlib import Path

import pandas as pd

from .paths import dataset_dir

POSTS_FILE = Path("posts/AllPosts201811_202003.csv/AllPosts201811_202003.csv")


def load_raw_posts(dataset: Path | None = None) -> pd.DataFrame:
    """One row per post: post_id, page, time, text ("" if the post has none) and media type."""
    raw = pd.read_csv(Path(dataset or dataset_dir()) / POSTS_FILE, dtype=str, keep_default_na=False)
    return pd.DataFrame({
        "post_id": raw["Post_ID"],
        "page": raw["PageName"],
        "time": pd.to_datetime(raw["Date"], format="%b %d, %Y @ %H:%M:%S.%f"),
        "text": raw["Data"].where(raw["Data"] != "No Text", ""),
        "media": raw["Contain"],
    })
