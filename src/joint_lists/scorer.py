"""Separability of two politicians' posts within one window, at four levels on the same folds.

shuffled   The baseline with the labels shuffled. It should score about 50%; anything else is a leak.
non_text   Length, posting hour, weekday and media type, with logistic regression. See `_non_text_features`.
baseline   TF-IDF over character n-grams with logistic regression.
proposed   The embedder's vectors, as they come, with logistic regression.
"""
import warnings
from collections.abc import Callable
from functools import cache

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import CountVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from .settings import BaselineSettings, LogisticSettings, Settings

LEVELS = ("shuffled", "non_text", "baseline", "proposed")
Embedder = Callable[[list[str]], np.ndarray]
# Told of every fit: level, drawn posts, positions in them of the training and of the test posts, the fitted model, and its
# decision on each test post, above zero for the second politician.
Watch = Callable[[str, pd.DataFrame, np.ndarray, np.ndarray, LogisticRegression, np.ndarray], None]


def score(posts_a: pd.DataFrame, posts_b: pd.DataFrame, size: int, settings: Settings, embedder: Embedder,
          rng: np.random.Generator, levels: tuple[str, ...] = LEVELS, watch: Watch | None = None) -> list[dict]:
    """Draw `size` posts of each politician once and score them by cross-validation: one row per level.

    A level that is not in `levels` is not computed. The others score the same without it.

    settings.fold_blocks says how posts are dealt to the folds: "post", one by one and stratified, or "week"; see
    `_week_folds`. Which posts are drawn does not depend on it. A row says how many folds there were. By week there can
    be fewer than settings.folds, and there are no rows at all if the drawn posts cannot be split.

    Accuracy and the area under the ROC curve are means over the folds. Whatever is fitted is fitted on a fold's
    training posts: the functions that do so take `train`. `watch` sees every fit and changes none.
    """
    drawn = pd.concat([posts.iloc[rng.choice(len(posts), size, replace=False)] for posts in (posts_a, posts_b)])
    is_b = np.repeat([0, 1], size)
    if settings.fold_blocks == "post":
        splitter = StratifiedKFold(settings.folds, shuffle=True, random_state=int(rng.integers(2**32)))
        folds = list(splitter.split(is_b, is_b))
    elif settings.fold_blocks == "week":
        folds = _week_folds(drawn.time, is_b, settings.folds, rng)
        if not folds:
            return []
    else:
        raise ValueError(f"fold_blocks must be post or week, not {settings.fold_blocks!r}")
    shuffled = is_b.copy()
    for _, test in folds:  # within each fold, so that the folds are stratified for the shuffled labels too
        shuffled[test] = rng.permutation(shuffled[test])

    # Known of each post by itself, so computed once for all folds.
    counts = _ngram_counts(drawn.text, settings.baseline)
    non_text = _non_text_features(drawn) if "non_text" in levels else None
    vectors = embedder(list(drawn.text))

    scores = {level: [] for level in levels}
    for train, test in folds:
        tfidf = _tfidf(counts, train, settings.baseline)
        given = {
            "shuffled": lambda: (tfidf, shuffled, settings.baseline),
            "non_text": lambda: (_scale_length(non_text, train), is_b, settings.non_text),
            "baseline": lambda: (tfidf, is_b, settings.baseline),
            "proposed": lambda: (vectors, is_b, settings.proposed),
        }
        for level in levels:
            features, labels, classifier = given[level]()
            model = _logistic(features[train], labels[train], classifier)
            decision = model.decision_function(features[test])
            if watch:
                watch(level, drawn, train, test, model, decision)
            scores[level].append((np.mean((decision > 0) == labels[test]), _auc(decision, labels[test])))
    means = {level: np.mean(per_fold, axis=0) for level, per_fold in scores.items()}
    return [{"level": level, "accuracy": float(accuracy), "auc": float(auc), "folds": len(folds)}
            for level, (accuracy, auc) in means.items()]


def _week_folds(times: pd.Series, is_b: np.ndarray, most: int, rng: np.random.Generator) -> list[tuple[np.ndarray, np.ndarray]]:
    """Folds blocked by week: the training and test posts of each fold, by their place in the sample.

    Fixed before any real post was looked at for it:

    - A week is a calendar week, Sunday to Saturday. The drawn posts of both politicians from one week are always in one
      fold, so no post is tested by a classifier that has seen a post of its own week.
    - Every fold holds posts of both politicians.
    - Of all ways to deal the sample's weeks to `most` folds with these two properties, the one is taken in which the
      folds come nearest to equal numbers of each politician's posts (least sum of squared differences), and one at
      random among equally near ones. This is stratification as far as whole weeks allow. Two samples of the same posts
      so mostly get the same folds.
    - If no way gives `most` folds, one fewer is tried, and so on down to two. If two cannot be made either, the sample
      is not scored: no folds are returned.

    So the folds are uneven, where in the main run they are equal. A fold with more of one politician's posts leaves
    fewer of them to train on, which pushes accuracy below 50% where there is nothing to tell apart: by 1 to 6 points
    in a trial on invented posts by one vocabulary. The shuffled-label level sinks with it, which here is no leak.

    All ways are listed, which is quick for the at most eight weeks that a window of 45 days touches.
    """
    sunday = times.dt.normalize() - pd.to_timedelta((times.dt.day_of_week + 1) % 7, unit="D")
    weeks, week = np.unique(sunday.to_numpy(), return_inverse=True)
    posts = np.array([np.bincount(week[is_b == label], minlength=len(weeks)) for label in (0, 1)]).T
    for folds in range(min(most, len(weeks)), 1, -1):
        deals = _deals(len(weeks), folds)
        held = np.stack([(deals == fold) @ posts for fold in range(folds)], axis=1)  # deal, fold, politician
        possible = (held > 0).all(axis=(1, 2))
        if possible.any():
            uneven = ((folds * held - posts.sum(axis=0)) ** 2).sum(axis=(1, 2))
            nearest = np.flatnonzero(possible & (uneven == uneven[possible].min()))
            fold_of = deals[rng.choice(nearest)][week]
            return [(np.flatnonzero(fold_of != fold), np.flatnonzero(fold_of == fold)) for fold in range(folds)]
    return []


@cache
def _deals(weeks: int, folds: int) -> np.ndarray:
    """Every way to deal this many weeks to this many folds with no fold empty: one row per way, the fold of each week."""
    ways = [()]
    for _ in range(weeks):
        ways = [(*way, fold) for way in ways for fold in range(min(max(way, default=-1) + 2, folds))]
    return np.array([way for way in ways if max(way) == folds - 1])


def _ngram_counts(texts: pd.Series, settings: BaselineSettings) -> sparse.csr_matrix:
    """How often each n-gram of the sample occurs in each post. `_tfidf` picks the vocabulary."""
    return CountVectorizer(analyzer=settings.analyzer, ngram_range=tuple(settings.ngram_range)).fit_transform(texts)


def _tfidf(counts: sparse.csr_matrix, train: np.ndarray, settings: BaselineSettings) -> sparse.csr_matrix:
    """TF-IDF of every post. The vocabulary (n-grams in at least `min_df` posts) and the weights come from `train`.

    The same numbers as a TfidfVectorizer fitted on the training posts, without splitting the texts again.
    """
    known = counts[:, counts[train].getnnz(axis=0) >= settings.min_df]
    return TfidfTransformer(sublinear_tf=settings.sublinear_tf).fit(known[train]).transform(known)


def _logistic(features, labels, settings: BaselineSettings | LogisticSettings) -> LogisticRegression:
    with warnings.catch_warnings():
        # C and liblinear, the pilot's settings, are deprecated in the pinned scikit-learn 1.10, and still do what they did.
        warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")
        return LogisticRegression(C=settings.C, solver=settings.solver).fit(features, labels)


def _non_text_features(posts: pd.DataFrame) -> np.ndarray:
    """What the non-text level sees of each post, one row per post:

    - length: the logarithm of one plus the number of words in the text the scorer is given, so after cleaning and
      masking;
    - posting hour: its sine and cosine on the 24-hour circle, so that 23:00 lies next to 00:00;
    - weekday: seven columns of 0 and 1;
    - media type: one column of 0 and 1 per type in the sample. A type that no training post has gets no weight.
      A post without a recorded type counts as a type of its own.

    Only the length is scaled, by `_scale_length`; nothing here is fitted.
    """
    angle = 2 * np.pi * posts.time.dt.hour.to_numpy() / 24
    media = posts.media.to_numpy()
    return np.column_stack([
        np.log1p(posts.text.str.split().str.len()),
        np.sin(angle), np.cos(angle),
        posts.time.dt.day_of_week.to_numpy()[:, None] == np.arange(7),
        media[:, None] == np.unique(media),
    ]).astype(float)


def _scale_length(features: np.ndarray, train: np.ndarray) -> np.ndarray:
    """The non-text features with length, the first column, centred and scaled by its mean and spread in `train`."""
    length = features[:, 0]
    spread = length[train].std() or 1.0  # training posts all of one length
    return np.column_stack([(length - length[train].mean()) / spread, features[:, 1:]])


def _auc(decision: np.ndarray, labels: np.ndarray) -> float:
    """The share of (b, a) post pairs in which b's post scores higher; a tie counts half.

    Posts with equal features can differ in the last digits of their decisions, so differences are rounded first.
    """
    gaps = np.round(decision[labels == 1][:, None] - decision[labels == 0], 9)
    return float(np.mean((gaps > 0) + 0.5 * (gaps == 0)))
