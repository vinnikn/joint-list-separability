"""One pair of invented politicians in one window, scored through the entry that runs the study."""
from dataclasses import replace

import pandas as pd

from joint_lists.study import run_study
from small_study import END, PILOT, START, OnePair, small_settings
from synthetic import vocabulary, word_vectors, write_posts

def results(*posts, size=20, **changes) -> pd.DataFrame:
    """The baseline's rows."""
    table = run_study(pd.concat(posts, ignore_index=True), OnePair(size), small_settings(**changes), word_vectors).results
    return table[table.level == "baseline"].reset_index(drop=True)


def test_disjoint_vocabularies_are_told_apart():
    table = results(write_posts("Alon", vocabulary(1), START, END, 60),
                    write_posts("Barak", vocabulary(2), START, END, 60))
    assert table.pair.eq("Alon | Barak").all() and table.window.eq("before").all()
    assert sorted(table["sample"]) == list(range(10))
    assert table.accuracy.mean() > 0.97


def test_one_shared_vocabulary_scores_about_half_even_when_one_politician_posts_far_more():
    table = results(write_posts("Alon", vocabulary(1), START, END, 400),
                    write_posts("Barak", vocabulary(1), START, END, 60), samples=30)
    assert 0.43 < table.accuracy.mean() < 0.57


def test_only_posts_inside_the_window_count():
    shared = [write_posts(page, vocabulary(1), START, END, 60) for page in ("Alon", "Barak")]
    outside = [write_posts(page, vocabulary(own), start, end, 200)
               for page, own in (("Alon", 2), ("Barak", 3))
               for start, end in (("2018-12-01", START), (END, "2019-03-15"))]
    pd.testing.assert_frame_equal(results(*shared, *outside), results(*shared))


def test_the_baseline_is_built_from_the_settings():
    """Barak writes Alon's words backwards, so single letters cannot tell them apart and longer runs can."""
    words = vocabulary(1)
    posts = (write_posts("Alon", words, START, END, 200),
             write_posts("Barak", [word[::-1] for word in words], START, END, 200))
    single_letters = replace(PILOT, ngram_range=(1, 1))
    assert results(*posts, samples=30).accuracy.mean() > 0.9
    assert 0.4 < results(*posts, samples=30, baseline=single_letters).accuracy.mean() < 0.6


def test_the_seed_fixes_the_table_and_another_seed_splits_the_posts_differently():
    # Each politician has exactly as many posts as are drawn, so only the split can differ between seeds.
    posts = [write_posts(page, vocabulary(1), START, END, 20) for page in ("Alon", "Barak")]
    pd.testing.assert_frame_equal(results(*posts), results(*(table[::-1] for table in posts)))
    assert not results(*posts).accuracy.equals(results(*posts, seed=2).accuracy)
