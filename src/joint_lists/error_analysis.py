"""Material for the error analysis: which after-window posts were misclassified, and what the baseline gave weight to.

The main run kept accuracies, not predictions. So its fits are made again here for the testable allied pairs, on the two
classifiers, with the same settings, draws, folds and vectors. This is a look at the main run and not a second run: every
accuracy and area under the ROC curve must equal the main run's exactly, for every pair, window, sample and classifier.
If one does not, nothing is written.

Everything below was fixed before any real post was looked at.

**Misclassified.** A post is in the test fold once in every sample it is drawn in, so in up to settings.samples samples.
`baseline_wrong` and `proposed_wrong` are the shares of those samples in which that classifier assigned the post to the
other politician of the pair. A post is listed for a pair if either share is above one half; exactly one half is not
enough. Where a page has many posts, a post is drawn in few of the samples (`samples` says how many) and its shares are
coarse. A post that was never drawn cannot be listed.

**Order.** `number` counts the rows of each joint list in the order to read them in; reading can stop at any number, for
example 20. The list's pairs take turns, and within a pair its two politicians take turns, for as long as each has posts
left. Which of a politician's posts comes next is drawn at random from the settings' seed, not by its shares, so the
first rows are not the most extreme cases. A post that is misclassified in several pairs of a joint list has a row for
each. One of them, drawn at random, stands in this order, and the others come after all posts, in the same order among
themselves. So the first rows are different posts.

posts     One row per joint list, pair and misclassified post: politician, date (with the time), the shares, an empty
          column `tag`, and the text as the classifiers were given it, masked. The tag is one of TAGS.
          There is no post id: politician, date and time find the post in the dataset.
features  The FEATURES n-grams with the largest mean weight for each politician, per pair and window. An n-gram counts for a
          politician if its weight points to them and it occurs in a post of theirs in the window.
  weight        The mean over all fits (samples times folds) of the logistic regression's coefficient, with the sign that
                makes it positive for this politician. A fit whose vocabulary lacks the n-gram, because fewer than min_df
                of its training posts have it, counts as a weight of 0: it gave the n-gram none. So an n-gram that
                is heavy in a few fits only does not come out on top. The weight applies to TF-IDF values, so it is not
                a number of posts and compares only within one pair and window.
  in_fits       The share of the fits whose vocabulary has it.
  own_posts, own_posts_with_it, other_posts, other_posts_with_it
                Of all the posts of this politician, and of the other one, in the window, drawn or not.
  example_words Up to EXAMPLES words of this politician's posts that contain it, those in most posts first, in lower case
                as the baseline reads them. Several n-grams of one word can be listed; the examples show it.
  In the n-gram, SPACE stands for the start or the end of a word. Letters inside [ ] come from the mask's placeholders.

Both are for a spreadsheet program: three decimals, UTF-8 with a byte order mark, by which Excel knows the Hebrew, and a space before a
text that starts like a formula. The tags of the posts that were read are in results/error_analysis_tags.csv.

Only politicians' posts are read. Commenters do not occur.
"""
import time
from collections import Counter
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import delayed
from sklearn.feature_extraction.text import CountVectorizer

from . import study
from .embedder import language_model
from .outputs import write_table
from .paths import REPO
from .plan import STUDY_PLAN
from .preparation import prepare_as_set
from .randomness import generator
from .raw_posts import load_raw_posts
from .reading import CLASSIFIERS
from .scorer import Embedder
from .settings import Settings, load_settings

TAGS = ("shared event", "shared campaign message", "leftover branding", "short and generic")
FEATURES = 20  # per pair, window and politician
EXAMPLES = 5  # words per n-gram
TO_READ = 20  # posts per joint list
SPACE = "␣"
TABLES = {"posts": "error_analysis_posts", "features": "error_analysis_features"}
MAIN_RUN_PAIRS, MAIN_RUN_SCORES = "results/main_run_cross_posts.csv", "results/main_run_scores.csv.gz"

_CELL = ["pair", "window", "start", "end", "size"]
_SCORE = [*_CELL, "level", "sample"]
_WRONG = [f"{level}_wrong" for level in CLASSIFIERS]


class NotReproduced(Exception):
    """The fits are not the main run's, so nothing may be said of the main run from them."""


@dataclass(frozen=True)
class Material:
    posts: pd.DataFrame
    features: pd.DataFrame
    compared: int  # scores that were compared with the main run's, all equal


def error_analysis(posts: pd.DataFrame, plan, settings: Settings, embedder: Embedder, main_run_pairs: pd.DataFrame,
                   main_run_scores: pd.DataFrame, *, workers: int = 1) -> Material:
    """Make the fits of the testable allied pairs again and collect the two tables. See the head of this module.

    `main_run_pairs` and `main_run_scores` are the main run's pair table and scores. Raises NotReproduced if the scores of
    these fits are not the same.
    """
    cells = [(pair.joint_list, cell, *(study.posts_within(posts, page, cell.start, cell.end) for page in (cell.a, cell.b)))
             for pair, cell in _allied_cells(plan.pair_table(posts, settings))]
    vectors = study.embed_once({text for *_, a, b in cells for of_page in (a, b) for text in of_page.text}, embedder)
    looks = list(study.in_parallel(
        [delayed(_look)(joint_list, cell._asdict(), a, b, study.vectors_of([a, b], vectors), settings)
         for joint_list, cell, a, b in cells], workers, "fitting", study.nothing))
    scores = pd.DataFrame([row for rows, _, _ in looks for row in rows], columns=list(study.RESULTS)).astype(study.RESULTS)
    compared = _refuse_unless_reproduced(scores, main_run_pairs, main_run_scores)
    listed = pd.concat([of_cell for _, of_cell, _ in looks if of_cell is not None], ignore_index=True)
    listed = [_in_reading_order(of_list, generator(settings.seed, "error analysis", joint_list))
              for joint_list, of_list in listed.groupby("joint_list", sort=False)]
    columns = ["joint_list", "number", "pair", "politician", "date", "samples", *_WRONG, "tag", "text"]
    return Material(pd.concat(listed, ignore_index=True)[columns] if listed else pd.DataFrame(columns=columns),
                    pd.concat([features for *_, features in looks], ignore_index=True), compared)


def _allied_cells(pairs: pd.DataFrame) -> list[tuple]:
    """Every testable allied pair with each of its windows, as the main run scored them."""
    allied = pairs[pairs.testable & (pairs.kind == "allied")]
    return [(pair, cell) for at, pair in enumerate(allied.itertuples(index=False))
            for cell in study.windows_of(allied.iloc[[at]]).itertuples(index=False)]


def _look(joint_list: str, cell: dict, posts_a: pd.DataFrame, posts_b: pd.DataFrame, vectors: dict[str, np.ndarray],
          settings: Settings) -> tuple[list[dict], pd.DataFrame | None, pd.DataFrame]:
    """The scores of one pair in one window, its misclassified posts if that is the after window, and its features."""
    both = pd.concat([posts_a, posts_b])
    is_b = np.repeat([False, True], [len(posts_a), len(posts_b)])
    baseline = settings.baseline
    # The n-grams of all posts of the window. Those of a fit are among them, in the same order.
    vectorizer = CountVectorizer(analyzer=baseline.analyzer, ngram_range=tuple(baseline.ngram_range))
    counts = vectorizer.fit_transform(both.text)
    wrong = {level: np.zeros(len(both), int) for level in CLASSIFIERS}
    tested = {level: np.zeros(len(both), int) for level in CLASSIFIERS}
    weight, fits = np.zeros(counts.shape[1]), np.zeros(counts.shape[1], int)

    def watch(level, drawn, train, test, model, decision) -> None:
        nonlocal weight, fits
        at = both.index.get_indexer(drawn.index)
        tested[level][at[test]] += 1
        wrong[level][at[test]] += (decision > 0) != is_b[at[test]]
        if level == "baseline":
            known = counts[at[train]].getnnz(axis=0) >= baseline.min_df
            weight[known] += model.coef_[0]  # fails if the fit's vocabulary has another size
            fits += known

    rows = study.score_cell(cell, posts_a, posts_b, vectors, settings, CLASSIFIERS, watch)
    where = {"joint_list": joint_list, "pair": cell["pair"]}
    number = settings.samples * settings.folds
    features = pd.concat([
        _features(vectorizer.get_feature_names_out(), sign * weight / number, fits / number, counts, both.text, own)
        .assign(**where, window=cell["window"], politician=page)
        for page, sign, own in ((cell["a"], -1, ~is_b), (cell["b"], 1, is_b))], ignore_index=True)
    features = features[["joint_list", "pair", "window", "politician",
                         *(name for name in features if name not in (*where, "window", "politician"))]]
    if cell["window"] != "after":
        return rows, None, features
    shares = {f"{level}_wrong": wrong[level] / np.maximum(tested[level], 1) for level in CLASSIFIERS}
    listed = pd.DataFrame(where | {
        "post_id": both.post_id, "politician": both.page, "date": both.time.dt.strftime("%Y-%m-%d %H:%M:%S"),
        "samples": tested["baseline"], **shares, "tag": "", "text": both.text})
    return rows, listed[(listed[_WRONG] > 0.5).any(axis=1)], features


def _features(names: np.ndarray, weight: np.ndarray, in_fits: np.ndarray, counts, texts: pd.Series,
              own: np.ndarray) -> pd.DataFrame:
    """The heaviest n-grams of the politician whose posts are `own`, with where they occur."""
    own_with, other_with = (counts[posts].getnnz(axis=0) for posts in (own, ~own))
    heaviest = [at for at in np.argsort(-weight, kind="stable") if weight[at] > 0 and own_with[at] > 0][:FEATURES]
    in_posts = Counter(word for text in texts[own] for word in set(text.lower().split()))
    by_use = sorted(in_posts, key=lambda word: (-in_posts[word], word))
    return pd.DataFrame([{
        "rank": rank, "feature": names[at].replace(" ", SPACE), "weight": weight[at], "in_fits": in_fits[at],
        "own_posts": int(own.sum()), "own_posts_with_it": int(own_with[at]),
        "other_posts": int((~own).sum()), "other_posts_with_it": int(other_with[at]),
        "example_words": " | ".join([word for word in by_use if names[at] in f" {word} "][:EXAMPLES]),
    } for rank, at in enumerate(heaviest, 1)])


def _refuse_unless_reproduced(scores: pd.DataFrame, main_run_pairs: pd.DataFrame,
                              main_run_scores: pd.DataFrame) -> int:
    """How many scores were compared, if each is the main run's, digit for digit, and none is missing on either side."""
    cells = pd.DataFrame([cell._asdict() for _, cell in _allied_cells(main_run_pairs)], columns=_CELL)
    of_main_run = main_run_scores[main_run_scores.level.isin(CLASSIFIERS)].merge(
        cells.astype({name: study.RESULTS[name] for name in _CELL}), on=_CELL)
    both = of_main_run.merge(scores, on=_SCORE, how="outer", suffixes=("_then", "_now"), validate="one_to_one")
    differs = (both.accuracy_then != both.accuracy_now) | (both.auc_then != both.auc_now)  # a missing one differs too
    if both.empty or differs.any():
        where = "; ".join(f"{pair} {window}" for pair, window in both.loc[differs, ["pair", "window"]].drop_duplicates().values)
        raise NotReproduced(f"{int(differs.sum())} of {len(both)} scores are not the main run's: {where or 'there are none'}")
    return len(both)


def _in_reading_order(rows: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One joint list's rows, numbered in the order described at the head of this module."""
    rows = rows.iloc[rng.permutation(len(rows))]
    rows = rows.assign(repeat=rows.duplicated("post_id"))
    for taking_turns in (["repeat", "pair", "politician"], ["repeat", "pair"]):
        rows = rows.iloc[np.argsort(rows.groupby(taking_turns).cumcount(), kind="stable")]
    rows = rows.sort_values("repeat", kind="stable")
    return rows.assign(number=range(1, len(rows) + 1))


def for_a_spreadsheet(table: pd.DataFrame) -> pd.DataFrame:
    """The table with three decimals and a space before every text that a spreadsheet program would read as a formula."""
    return table.round(3).assign(**{name: table[name].str.replace(r"^(?=[=+\-@])", " ", regex=True)
                           for name in ("text", "feature", "example_words") if name in table})


def run_error_analysis(workers: int) -> None:
    """The command: on the study's own posts, after the main run. Writes the two tables of TABLES, or nothing."""
    started, settings = time.perf_counter(), load_settings().study
    posts = prepare_as_set(load_raw_posts(), settings).posts
    dates = [f"{window}_{end}" for window in study.WINDOWS for end in ("start", "end")]
    made = error_analysis(
        posts, STUDY_PLAN, settings, language_model(settings.language_model),
        pd.read_csv(REPO / MAIN_RUN_PAIRS, parse_dates=dates),
        pd.read_csv(REPO / MAIN_RUN_SCORES, parse_dates=["start", "end"], float_precision="round_trip"), workers=workers)
    print(f"{made.compared:,} scores made again, all exactly those of the main run")
    for name, table in (("posts", made.posts), ("features", made.features)):
        print(f"wrote {write_table(for_a_spreadsheet(table), TABLES[name], encoding='utf-8-sig')}")
    print("\nMisclassified after-window posts, by pair and politician:")
    print(made.posts.groupby(["joint_list", "pair", "politician"]).size().to_string())
    for joint_list in made.features.joint_list.unique():
        of_list = made.posts[made.posts.joint_list == joint_list]
        different = len(of_list.drop_duplicates(["politician", "date", "text"]))
        print(f"{joint_list}: {different} different posts in {len(of_list)} rows"
              + (f", fewer than the {TO_READ} to read: these are all there are" if different < TO_READ else ""))
    print(f"The tag of a post is one of: {', '.join(TAGS)}.")
    print(f"{time.perf_counter() - started:.0f} s")
