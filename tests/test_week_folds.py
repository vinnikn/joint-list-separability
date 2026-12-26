"""Folds blocked by week, checked on the scores that come out and against a pipeline that is given the folds by hand."""
import numpy as np
import pandas as pd
import pytest

from joint_lists.study import run_study
from small_study import OnePair, small_settings
from synthetic import vocabulary, word_vectors, write_posts
from test_nothing_leaks import of_fold

SUNDAY = pd.Timestamp("2019-01-06")
WEEKLY = small_settings(samples=3, fold_blocks="week")


def in_weeks(page, words, counts, days=(0, 7)) -> pd.DataFrame:
    """Posts by `page`, so many in each week from 6 January 2019 on, on the days of the week from the first to before the last."""
    weeks = [write_posts(page, words if isinstance(words, list) else words(week), SUNDAY + pd.Timedelta(days=7 * week + days[0]),
                         SUNDAY + pd.Timedelta(days=7 * week + days[1]), n) for week, n in enumerate(counts) if n]
    return pd.concat(weeks, ignore_index=True)


def score(alon, barak, settings=WEEKLY, size=None, **more):
    plan = OnePair(size or min(len(alon), len(barak)), start=SUNDAY, end=SUNDAY + pd.Timedelta(days=70))
    return run_study(pd.concat([alon, barak], ignore_index=True), plan, settings, word_vectors, **more).results


def folds_of(alon_counts, barak_counts) -> list[int]:
    words = vocabulary(0, 200)
    table = score(in_weeks("Alon", words, alon_counts), in_weeks("Barak", words, barak_counts))
    return table.folds.unique().tolist()


@pytest.mark.parametrize("alon_counts, barak_counts, folds", [
    ([4, 4, 4, 4, 4], [4, 4, 4, 4, 4], [[0], [1], [2], [3], [4]]),
    ([4, 2, 4, 4, 2, 4], [4, 2, 4, 4, 2, 4], [[0], [1, 4], [2], [3], [5]]),  # the two small weeks go together
    ([6, 0, 5, 4, 3, 2], [0, 6, 5, 4, 3, 2], [[0, 1], [2], [3], [4], [5]]),  # the only way with both politicians in five folds
])
def test_a_weeks_posts_are_in_one_fold_and_the_folds_are_as_even_as_weeks_allow(alon_counts, barak_counts, folds):
    """Every post is drawn, so the folds are known and each level can be scored by hand."""
    words = vocabulary(1, 300)
    alon, barak = in_weeks("Alon", words[:220], alon_counts), in_weeks("Barak", words[80:], barak_counts)
    drawn = pd.concat([alon, barak], ignore_index=True)
    week, is_barak = (drawn.time - SUNDAY).dt.days // 7, (drawn.page == "Barak").astype(int).to_numpy()
    scored = score(alon, barak).set_index(["level", "sample"])
    assert scored.folds.eq(5).all()
    for level in ("non_text", "baseline", "proposed"):
        by_fold = [of_fold(level, drawn[~test], is_barak[~test], drawn[test], is_barak[test])
                   for test in (week.isin(held).to_numpy() for held in folds)]
        expected = np.mean(by_fold, axis=0)
        assert 0.4 < expected[0] < 1
        np.testing.assert_allclose(scored.loc[level][["accuracy", "auc"]], np.tile(expected, (3, 1)), atol=1e-9)


def test_what_tells_two_politicians_apart_in_one_week_only_does_not_help():
    """Each writes about something else every week. Dealt one by one, a post is recognised by others of its week."""
    alon, barak = (in_weeks(page, lambda week, own=own: vocabulary(own + week, 15), [5] * 6) for page, own in (("Alon", 100), ("Barak", 200)))
    accuracy = {blocks: score(alon, barak, small_settings(samples=3, fold_blocks=blocks), size=25)
                .groupby("level").accuracy.mean() for blocks in ("post", "week")}
    assert accuracy["post"][["baseline", "proposed"]].min() > 0.9
    assert accuracy["week"][["baseline", "proposed"]].max() < 0.65


def test_a_week_starts_on_sunday():
    words = vocabulary(0, 200)
    late, early = (6, 7), (0, 1)  # Saturday, and the Sunday after it
    both = pd.concat([in_weeks("Alon", words, [10], late), in_weeks("Alon", words, [0, 10], early)])
    other = pd.concat([in_weeks("Barak", words, [10], late), in_weeks("Barak", words, [0, 10], early)])
    assert score(both, other).folds.unique().tolist() == [2]


def test_there_are_as_many_folds_up_to_five_as_can_hold_posts_of_both():
    assert folds_of([3] * 7, [3] * 7) == [5]
    assert folds_of([5] * 4, [5] * 4) == [4]
    assert folds_of([5, 5, 0, 0, 5, 5], [0, 0, 10, 10, 0, 0]) == [2]


def test_a_sample_that_cannot_be_split_by_week_is_not_scored():
    assert folds_of([20], [20]) == []
    assert folds_of([20, 0], [10, 10]) == []


def test_folds_blocked_by_week_and_shuffled_changes_do_not_go_together():
    words = vocabulary(0, 200)
    alon, barak = in_weeks("Alon", words, [4] * 5), in_weeks("Barak", words, [4] * 5)
    settings = small_settings(samples=1, fold_blocks="week", shuffles=2)
    with pytest.raises(ValueError, match="shuffle=False"):
        score(alon, barak, settings)
    assert not score(alon, barak, settings, shuffle=False).empty


def test_other_blocks_than_posts_and_weeks_are_refused():
    words = vocabulary(0, 200)
    with pytest.raises(ValueError, match="fold_blocks must be post or week, not 'month'"):
        score(in_weeks("Alon", words, [4] * 5), in_weeks("Barak", words, [4] * 5), small_settings(fold_blocks="month"))
