"""Each pair's cross-post share before and after."""
import pandas as pd

from .preparation import Prepared
from .settings import Settings
from .study import WINDOWS


def cross_post_shares(raw: pd.DataFrame, prepared: Prepared, plan, settings: Settings) -> pd.DataFrame:
    """The plan's pair table with share_before and share_after, testable or not.

    A share is that of a's and b's posts in the window that are cross-posts between a and b. `raw` are the posts before
    any is dropped, and `prepared` is what became of them. A post with no text counts among the posts and is never a
    cross-post. The window chooses the posts that are counted; the copy on the other page may have any date.
    The share is not a number if neither page has a post in the window, or the plan gives no dates for it.
    """
    pairs = plan.pair_table(prepared.posts, settings)
    cells = {window: [raw[raw.page.isin([pair.a, pair.b]) & (raw.time >= getattr(pair, f"{window}_start"))
                          & (raw.time < getattr(pair, f"{window}_end"))] for pair in pairs.itertuples(index=False)]
             for window in WINDOWS}
    return pairs.assign(**{f"share_{window}": [_share(cell, prepared.cross_posts, pair.a, pair.b)
                                               for cell, pair in zip(cells[window], pairs.itertuples(index=False))]
                           for window in WINDOWS})


def _share(posts: pd.DataFrame, cross_posts: pd.DataFrame, a: str, b: str) -> float:
    between = cross_posts[cross_posts.page.isin([a, b]) & cross_posts.other_page.isin([a, b])]
    return float(posts.post_id.isin(between.post_id).mean())
