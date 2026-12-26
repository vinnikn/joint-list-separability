"""From raw posts to the posts that are counted and scored, with a count after every step."""
import hashlib
import re
from collections.abc import Iterable
from dataclasses import dataclass

import pandas as pd

from .cross_posts import find_cross_posts
from .masking import Term, load_branding, masker, without_hashtag_markers
from .settings import Settings


@dataclass(frozen=True)
class Prepared:
    # The columns of the raw posts, with the text cleaned and masked, in order of time. Its attrs["prepared"] is
    # what `preparation` says of how it was done.
    posts: pd.DataFrame
    counts: pd.DataFrame  # one row per step: step, dropped, left
    cross_posts: pd.DataFrame | None  # from find_cross_posts, over the raw posts; None if they were not looked for


def clean(text: str) -> str:
    """The text without links and extra spaces."""
    return re.sub(r"\s+", " ", re.sub(r"https?://\S+", "", text)).strip()


def preparation(min_words: int, cross_post_threshold: float | None, branding: Iterable[Term] | None,
                remove_cross_posts: bool = True, hashtag_marker: bool = True) -> dict:
    """How posts were prepared. The branding list is told by a digest of its terms, None for text left unmasked."""
    digest = None if branding is None else hashlib.sha256(repr(tuple(branding)).encode()).hexdigest()
    return {"min_words": min_words, "cross_post_threshold": cross_post_threshold, "branding": digest,
            "remove_cross_posts": remove_cross_posts, "hashtag_marker": hashtag_marker}


def prepare_as_set(posts: pd.DataFrame, settings: Settings) -> Prepared:
    """`prepare` as the settings say, with the repository's branding list. This is how posts to be scored are prepared."""
    return prepare(posts, min_words=settings.min_words, cross_post_threshold=settings.cross_post_threshold,
                   branding=load_branding() if settings.mask_branding else None, remove_cross_posts=settings.remove_cross_posts,
                   hashtag_marker=settings.hashtag_marker)


def prepare(posts: pd.DataFrame, *, min_words: int, cross_post_threshold: float | None,
            branding: Iterable[Term] | None, remove_cross_posts: bool = True, hashtag_marker: bool = True) -> Prepared:
    """The four basic steps in their order, then near-verbatim removal, then the branding mask. The raw posts are left as they are.

    The basic steps drop posts with no text, texts on more than one page, repeats on one page and short posts.
    Cross-posts are looked for among all posts, those dropped by the basic steps included, so a near copy of a
    dropped post is dropped too. With None as the threshold only the basic steps are taken.

    remove_cross_posts=False is the check with cross-posts kept. It leaves out the two steps that drop them, texts
    on more than one page and near-verbatim copies on another page, and nothing else: posts with no text, exact repeats
    on one page, of which the earliest stays, and posts under `min_words` words are dropped as always. The same text can
    then stand under both politicians of a pair, in training and in test posts. Cross-posts are still looked for.

    Masking comes last and drops nothing, so it changes no count and no cross-post. With None as the branding the text
    is left unmasked; with an empty list, hashtags, links and mentions are still masked.

    The mask hides which hashtag was used, and its placeholder still tells that there was one. hashtag_marker=False takes
    the placeholders out of every post as well, with the invisible direction marks that touch them, so nothing shows where a
    hashtag stood. Punctuation beside it stays. No post is dropped for it, also not one that is left with under
    `min_words` words, so the posts and the samples are those of the main run.
    """
    branding = None if branding is None else tuple(branding)
    left = cleaned = posts.assign(text=[clean(text) for text in posts.text]).sort_values("time", kind="stable")
    counts = [("raw posts", 0, len(left))]

    def keep(step: str, kept: pd.Series) -> None:
        nonlocal left
        counts.append((step, int((~kept).sum()), int(kept.sum())))
        left = left[kept]

    keep("no text", left.text != "")
    if remove_cross_posts:
        keep("text on more than one page", left.groupby("text").page.transform("nunique") == 1)
    keep("repeat copy on one page", ~left.duplicated(["page", "text"], keep="first"))
    keep(f"under {min_words} words", left.text.map(lambda text: len(text.split())) >= min_words)
    cross_posts = None
    if cross_post_threshold is not None:
        cross_posts = find_cross_posts(cleaned, cross_post_threshold)
        if remove_cross_posts:
            keep("near-verbatim on another page", ~left.post_id.isin(cross_posts.post_id))
    if branding is not None:
        left = left.assign(text=list(map(masker(branding), left.text)))
        if not hashtag_marker:
            left = left.assign(text=list(map(without_hashtag_markers, left.text)))
    left = left.reset_index(drop=True)
    left.attrs["prepared"] = preparation(min_words, cross_post_threshold, branding, remove_cross_posts, hashtag_marker)
    return Prepared(left, pd.DataFrame(counts, columns=["step", "dropped", "left"]), cross_posts)
