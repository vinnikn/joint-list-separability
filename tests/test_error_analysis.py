"""The error analysis's tables: which posts were misclassified, and what the baseline gave weight to.

Invented posts. Ada and Gil form a joint list with Eli. Everyone has words of their own, but some of Eli's posts are
written in Ada's and Gil's words, so it is known which posts a classifier takes for the other politician's.
"""
import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from joint_lists.error_analysis import FEATURES, NotReproduced, error_analysis
from joint_lists.randomness import generator
from joint_lists.study import run_study
from rehearsal import INVENTED, command, make_rehearsal, written
from small_study import small_settings
from synthetic import vocabulary, word_vectors, write_posts
from test_change_against_comparison_pairs import AFTER, BEFORE, PLAN

SETTINGS = small_settings(samples=6, cap=18)
_WRONG = ["baseline_wrong", "proposed_wrong"]
SHARED = vocabulary(1)  # Ada's and Gil's words


def stray(window, n, seed=5):
    """Posts by Eli in Ada's and Gil's words."""
    return write_posts("Eli", SHARED, *window, n, seed=seed).assign(post_id=lambda table: "stray/" + table.post_id)


def study_posts(*more):
    own = {"Ada": SHARED, "Gil": SHARED, "Eli": vocabulary(2)}
    dates = {"Ada": BEFORE, "Gil": ("2019-01-25", "2019-02-21"), "Eli": BEFORE}
    return pd.concat([write_posts(page, words, *window, 26) for page, words in own.items() for window in (dates[page], AFTER)]
                     + list(more), ignore_index=True)


def material(posts, settings=SETTINGS, scores=None, workers=1):
    done = run_study(posts, PLAN, settings, word_vectors)
    return error_analysis(posts, PLAN, settings, word_vectors, done.pairs, done.results if scores is None else scores(done.results),
                          workers=workers)


@pytest.fixture(scope="module")
def posts():
    return study_posts(stray(AFTER, 4), stray(BEFORE, 3, seed=6))


@pytest.fixture(scope="module")
def made(posts):
    return material(posts)


def test_the_misclassified_after_window_posts_of_each_allied_pair_are_listed_with_their_masked_text(posts, made):
    listed = made.posts
    strays = posts[posts.post_id.str.startswith("stray") & (posts.time >= AFTER[0])]
    assert set(listed.joint_list) == {"Forest"} and set(listed.pair) == {"Ada - Eli", "Eli - Gil"}
    for _, of_pair in listed.groupby("pair"):
        assert set(strays.text) <= set(of_pair.text)
    of_strays = listed[listed.text.isin(strays.text)]
    assert set(of_strays.politician) == {"Eli"} and (of_strays.baseline_wrong > 0.5).all() and (of_strays.proposed_wrong > 0.5).all()
    assert set(of_strays.date) == set(strays.time.dt.strftime("%Y-%m-%d %H:%M:%S"))
    assert (listed.date >= AFTER[0]).all() and (listed.tag == "").all()
    assert (listed[["baseline_wrong", "proposed_wrong"]].max(axis=1) > 0.5).all()


def reference(posts, a="Ada", b="Eli", window=AFTER):
    """What the misclassified posts and the weights should be, from a pipeline that shares only the draws with the study's:
    per post and classifier, in how many samples it was drawn and got the other's name, and each n-gram's weight in every fit."""
    pages = [posts[(posts.page == page) & (posts.time >= window[0]) & (posts.time < window[1])].sort_values("post_id") for page in (a, b)]
    outcomes, weights = [], []
    for sample in range(SETTINGS.samples):
        rng = generator(1, f"{a} - {b}", "after", *map(pd.Timestamp, window), 18, sample)
        drawn = pd.concat([page.iloc[rng.choice(len(page), 18, replace=False)] for page in pages])
        is_b = (drawn.page == b).to_numpy()
        for train, test in StratifiedKFold(5, shuffle=True, random_state=int(rng.integers(2**32))).split(drawn, is_b):
            tfidf = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2).fit(drawn.text.iloc[train])
            classifiers = {"baseline": (LogisticRegression(C=10, solver="liblinear"), tfidf.transform),
                           "proposed": (LogisticRegression(), lambda texts: word_vectors(list(texts)))}
            for level, (classifier, vectors) in classifiers.items():
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", FutureWarning)
                    classifier.fit(vectors(drawn.text.iloc[train]), is_b[train])
                said_b = classifier.predict(vectors(drawn.text.iloc[test]))
                outcomes += [(level, text, said != true) for text, said, true in zip(drawn.text.iloc[test], said_b, is_b[test])]
                if level == "baseline":
                    weights.append(dict(zip(tfidf.get_feature_names_out(), classifier.coef_[0])))
    return pd.DataFrame(outcomes, columns=["level", "text", "wrong"]), weights


def test_the_shares_are_of_the_samples_a_post_was_drawn_in(posts, made):
    outcomes, _ = reference(posts)
    shares = outcomes.groupby(["text", "level"]).wrong.mean().unstack()
    expected = shares[(shares > 0.5).any(axis=1)]
    listed = made.posts[made.posts.pair == "Ada - Eli"].set_index("text").sort_index()
    assert listed.index.tolist() == expected.index.tolist() and 0 < len(expected) < len(shares)
    np.testing.assert_allclose(listed[["baseline_wrong", "proposed_wrong"]], expected[["baseline", "proposed"]])
    drawn = outcomes[outcomes.level == "baseline"].groupby("text").size()
    assert listed.samples.tolist() == drawn[listed.index].tolist()


def test_the_heaviest_features_of_each_politician_have_their_mean_weight_over_all_fits(posts, made):
    _, weights = reference(posts)
    mean = pd.DataFrame(weights).fillna(0).mean()  # 0 where a fit does not have the n-gram
    of_pair = made.features[(made.features.pair == "Ada - Eli") & (made.features.window == "after")]
    for politician, sign in (("Ada", -1), ("Eli", 1)):
        rows = of_pair[of_pair.politician == politician]
        assert rows["rank"].tolist() == list(range(1, FEATURES + 1))
        np.testing.assert_allclose(rows.weight, (sign * mean).nlargest(FEATURES))
        known = pd.DataFrame(weights).notna().mean()
        np.testing.assert_allclose(rows.in_fits, known[rows.feature.str.replace("␣", " ")])


def test_each_feature_is_shown_with_words_of_the_politicians_own_posts_and_where_it_occurs(posts, made):
    assert set(made.features.window) == {"before", "after"}
    assert made.features.groupby(["pair", "window", "politician"]).size().tolist() == [FEATURES] * 8
    after = posts[posts.time >= AFTER[0]]
    for row in made.features[made.features.window == "after"].itertuples():
        feature = row.feature.replace("␣", " ")
        other = next(name for name in row.pair.split(" - ") if name != row.politician)
        having = {page: [text for text in after.text[after.page == page] if any(feature in f" {word} " for word in text.split())]
                  for page in (row.politician, other)}
        assert (row.own_posts_with_it, row.other_posts_with_it) == (len(having[row.politician]), len(having[other]))
        assert (row.own_posts, row.other_posts) == tuple((after.page == page).sum() for page in (row.politician, other))
        words = row.example_words.split(" | ")
        assert 1 <= len(words) <= 5
        assert all(feature in f" {word} " and any(word in text.split() for text in having[row.politician]) for word in words)


def alike():
    """Everybody writes in the same words, so about half of all posts are misclassified."""
    return pd.concat([write_posts(page, SHARED, *window, 30) for page in ("Ada", "Gil", "Eli")
                      for window in (("2019-01-25", "2019-02-21"), AFTER)], ignore_index=True)


def test_the_first_twenty_are_shared_among_pairs_and_politicians_and_are_different_posts_of_every_share():
    listed = material(alike()).posts
    assert listed.number.tolist() == list(range(1, len(listed) + 1))
    first = listed.head(20)
    assert first.groupby(["pair", "politician"]).size().tolist() == [5] * 4
    assert not first.text.duplicated().any()
    worst = listed[_WRONG].max(axis=1)
    assert worst.head(20).min() < worst.median() and not worst.head(20).is_monotonic_decreasing
    repeats = listed.duplicated("text")
    assert repeats.any() and repeats.is_monotonic_increasing  # a post's row for a second pair comes after all the others


def test_a_single_score_that_is_not_the_main_runs_stops_everything(posts):
    def off_by_little(scores):
        one = (scores.pair == "Eli - Gil") & (scores.window == "after") & (scores.level == "proposed") & (scores["sample"] == 3)
        return scores.assign(accuracy=scores.accuracy + 1e-15 * one)
    with pytest.raises(NotReproduced, match="^1 of 48 scores"):
        material(posts, scores=off_by_little)
    with pytest.raises(NotReproduced, match="^12 of 48 scores .*: Ada - Eli before$"):
        material(posts, scores=lambda scores: scores[(scores.pair != "Ada - Eli") | (scores.window != "before")])
    with pytest.raises(NotReproduced, match="^24 of 72 scores"):  # the main run had more samples
        material(posts, scores=lambda scores: pd.concat([scores, scores[scores["sample"] < 3].assign(sample=lambda table: table["sample"] + 6)]))


def test_the_tables_are_the_same_for_any_number_of_processes(posts, made):
    again = material(posts, workers=2)
    pd.testing.assert_frame_equal(again.posts, made.posts)
    pd.testing.assert_frame_equal(again.features, made.features)


# The command, on invented posts under invented names, in a repository of its own. Gantz and Lapid are its one allied pair.
PAGES = ["Benny Gantz", "Yair Lapid", "Avi Gabbay", "Tamar Zandberg", "Benjamin Netanyahu", "Miri Regev"]


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory):
    root = tmp_path_factory.mktemp("rehearsal")
    posts = written(PAGES, [("2019-01-25", "2019-02-21", 24), ("2019-02-21", "2019-04-07", 27)], words=12)
    posts["text"] = posts.text.where(posts.text == "", "= " + posts.text)
    repository = make_rehearsal(root, posts)
    too_early = command(root, "error-analysis")
    done = command(root, "main-run", "--workers", "2")
    assert done.returncode == 0, done.stdout + done.stderr
    done = command(root, "error-analysis", "--workers", "2")
    assert done.returncode == 0, done.stdout + done.stderr
    return root, repository, too_early, done.stdout


def test_the_command_waits_for_the_tables_of_the_main_run(rehearsed):
    too_early = rehearsed[2]
    assert too_early.returncode != 0 and "main_run_cross_posts.csv" in too_early.stderr


def test_the_command_reproduces_the_main_run(rehearsed):
    printed = rehearsed[3]
    assert "8 scores made again, all exactly those of the main run" in printed  # windows, samples and classifiers


def test_the_tables_open_in_a_spreadsheet_program(rehearsed):
    _, repository, _, printed = rehearsed
    files = [repository / f"results/error_analysis_{name}.csv" for name in ("posts", "features")]
    assert all(file.read_bytes().startswith(b"\xef\xbb\xbf") for file in files)
    posts, features = (pd.read_csv(file) for file in files)
    assert set(posts.politician) <= {INVENTED["Benny Gantz"], INVENTED["Yair Lapid"]}
    assert posts.text.str.startswith(" = ").all() and posts.tag.isna().all()
    assert ("fewer than the 20 to read" in printed) == (len(posts) < 20)


def test_a_second_start_writes_the_same_tables(rehearsed):
    root, repository, *_ = rehearsed
    files = [repository / f"results/error_analysis_{name}.csv" for name in ("posts", "features")]
    before = [file.read_bytes() for file in files]
    again = command(root, "error-analysis")
    assert again.returncode == 0 and [file.read_bytes() for file in files] == before
