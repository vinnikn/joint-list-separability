"""Scores that come out of the entry, beside those of a reference pipeline written without the scorer's shortcuts.

The reference repeats the study's draws and then fits everything anew on each fold's training posts, with
scikit-learn's own classes. A vocabulary, weight or scale taken from the test posts as well, folds that are not
stratified, or one split used for every sample gives other scores. The shuffled level cannot show such leaks: its
labels have nothing to do with the texts.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from joint_lists.randomness import generator
from joint_lists.study import run_study
from small_study import END, START, OnePair, small_settings
from synthetic import vocabulary, word_vectors, write_posts

SIZE, SAMPLES = 18, 12
WORDS = vocabulary(1, 300)
# The politicians share most of their words, and Barak writes somewhat longer posts, so that no level is at 50% or 100%.
POSTS = {"Alon": write_posts("Alon", WORDS[:220], START, END, 30, length=(3, 14)),
         "Barak": write_posts("Barak", WORDS[80:], START, END, 40, length=(5, 22))}


def reference() -> pd.DataFrame:
    """Accuracy and area under the curve per sample and level, as the settings of small_settings() describe them."""
    rows = []
    for sample in range(SAMPLES):
        rng = generator(1, "Alon | Barak", "before", pd.Timestamp(START), pd.Timestamp(END), SIZE, sample)
        drawn = pd.concat([posts.sort_values("post_id").iloc[rng.choice(len(posts), SIZE, replace=False)] for posts in POSTS.values()])
        is_barak = np.array([0] * SIZE + [1] * SIZE)
        folds = StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(2**32))).split(drawn, is_barak)
        by_fold = [[(level, *of_fold(level, drawn.iloc[train], is_barak[train], drawn.iloc[test], is_barak[test]))
                    for level in ("non_text", "baseline", "proposed")] for train, test in folds]
        means = pd.DataFrame(sum(by_fold, []), columns=["level", "accuracy", "auc"]).groupby("level").mean()
        rows += [{"sample": sample, "level": level, **means.loc[level]} for level in means.index]
    return pd.DataFrame(rows).set_index(["sample", "level"]).sort_index()


def of_fold(level, train, train_labels, test, test_labels) -> tuple[float, float]:
    """Everything is fitted here, where the test posts are only transformed and classified."""
    if level == "baseline":
        tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2).fit(train.text)
        features, classifier = tfidf.transform, LogisticRegression(C=10, solver="liblinear")
        given = features(train.text), features(test.text)
    elif level == "proposed":
        classifier, given = LogisticRegression(), (word_vectors(list(train.text)), word_vectors(list(test.text)))
    else:
        lengths = np.array([np.log(1 + len(text.split())) for text in train.text])
        classifier, given = LogisticRegression(), tuple(non_text(posts, lengths.mean(), lengths.std()) for posts in (train, test))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        decision = classifier.fit(given[0], train_labels).decision_function(given[1]).round(9)
    return np.mean((decision > 0) == test_labels), roc_auc_score(test_labels, decision)


def non_text(posts, mean, spread) -> list[list[float]]:
    return [[(np.log(1 + len(post.text.split())) - mean) / spread,
             np.sin(2 * np.pi * post.time.hour / 24), np.cos(2 * np.pi * post.time.hour / 24),
             *(float(post.time.day_of_week == day) for day in range(7)),
             *(float(post.media == media) for media in ("Photo", "Video", "Link", "None"))] for post in posts.itertuples()]


@pytest.fixture(scope="module")
def both() -> tuple[pd.DataFrame, pd.DataFrame]:
    study = run_study(pd.concat(POSTS.values(), ignore_index=True), OnePair(SIZE), small_settings(samples=SAMPLES), word_vectors)
    return study.results.set_index(["sample", "level"]).sort_index()[["accuracy", "auc"]], reference()


@pytest.mark.parametrize("level", ["non_text", "baseline", "proposed"])
def test_scores_are_those_of_a_pipeline_fitted_on_the_training_posts_alone(both, level):
    scored, expected = (table.xs(level, level="level") for table in both)
    assert 0.55 < expected.accuracy.mean() < 0.95  # neither chance nor certainty, where a leak might not show
    pd.testing.assert_frame_equal(scored, expected, rtol=0, atol=1e-9)


def test_a_window_holds_its_first_moment_and_not_its_end():
    """Each politician has exactly as many posts as are drawn, one of them at the start of the window."""
    def posts(page, words):
        table = write_posts(page, words, START, END, 20)
        table.loc[0, "time"] = pd.Timestamp(START)
        return table

    def score(*tables):
        return run_study(pd.concat(tables, ignore_index=True), OnePair(20), small_settings(samples=3), word_vectors).results

    inside = [posts("Alon", WORDS[:220]), posts("Barak", WORDS[80:])]
    at_the_end = [write_posts(page, vocabulary(own), START, END, 5, seed=1).assign(
        time=pd.Timestamp(END), post_id=[f"{page}/end/{i}" for i in range(5)]) for page, own in (("Alon", 2), ("Barak", 3))]
    pd.testing.assert_frame_equal(score(*inside, *at_the_end), score(*inside))
