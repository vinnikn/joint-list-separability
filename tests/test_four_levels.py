"""The four levels on one pair of invented politicians, scored through the entry that runs the study."""
import numpy as np
import pandas as pd

from joint_lists.study import run_study
from small_study import END, START, OnePair, small_settings
from synthetic import vocabulary, word_vectors, write_posts

LEVELS = ["shuffled", "non_text", "baseline", "proposed"]


def results(*posts, size=20, embedder=word_vectors, **changes) -> pd.DataFrame:
    return run_study(pd.concat(posts, ignore_index=True), OnePair(size), small_settings(**changes), embedder).results


def by_level(table: pd.DataFrame, column="accuracy") -> pd.Series:
    return table.groupby("level")[column].mean()


def test_every_sample_is_scored_at_all_four_levels():
    table = results(write_posts("Alon", vocabulary(1), START, END, 40),
                    write_posts("Barak", vocabulary(1), START, END, 40), samples=3)
    assert list(zip(table["sample"], table.level)) == [(sample, level) for sample in range(3) for level in LEVELS]
    assert table.accuracy.between(0, 1).all()


def test_disjoint_vocabularies_are_told_apart_by_both_text_levels():
    accuracy = by_level(results(write_posts("Alon", vocabulary(1), START, END, 60),
                                write_posts("Barak", vocabulary(2), START, END, 60)))
    assert accuracy.baseline > 0.97 and accuracy.proposed > 0.97
    assert accuracy.non_text < 0.6


def test_shuffled_labels_score_about_half_even_when_the_texts_have_nothing_in_common():
    table = results(write_posts("Alon", vocabulary(1), START, END, 60),
                    write_posts("Barak", vocabulary(2), START, END, 60), samples=40)
    assert 0.45 < by_level(table).shuffled < 0.55
    assert 0.45 < by_level(table, "auc").shuffled < 0.55


def test_politicians_who_differ_only_in_post_length_are_told_apart_by_the_non_text_level_alone():
    """The gap is small on purpose: the baseline picks up part of a large one, because longer posts hold more n-grams."""
    words = vocabulary(1, 500)
    accuracy = by_level(results(write_posts("Alon", words, START, END, 200, length=(10, 13)),
                                write_posts("Barak", words, START, END, 200, length=(16, 20)), samples=40))
    assert accuracy.non_text > 0.97
    assert 0.4 < accuracy.baseline < 0.6 and 0.4 < accuracy.proposed < 0.6


def test_posting_hour_weekday_and_media_type_each_tell_two_politicians_apart():
    def accuracy(**barak):
        alon = write_posts("Alon", vocabulary(1), START, END, 200)
        other = write_posts("Barak", vocabulary(1), START, END, 200)
        same = {"hour": 9, "weekday": 1, "media": "Photo"}
        return by_level(results(*(at(posts, **values) for posts, values in ((alon, same), (other, same | barak)))))

    def at(posts, hour, weekday, media):
        monday = pd.Timestamp("2019-01-07")
        week = pd.to_timedelta(7 * (np.arange(len(posts)) % 5), unit="D")
        return posts.assign(time=monday + week + pd.Timedelta(days=weekday, hours=hour), media=media)

    assert accuracy().non_text < 0.6
    for difference in ({"hour": 21}, {"weekday": 4}, {"media": "Video"}):
        table = accuracy(**difference)
        assert table.non_text > 0.97, difference
        assert 0.4 < table.baseline < 0.6 and 0.4 < table.proposed < 0.6, difference


def test_the_non_text_level_sees_nothing_of_a_text_but_its_length():
    posts = [write_posts(page, vocabulary(1), START, END, 60) for page in ("Alon", "Barak")]
    other_words = [table.assign(text=[" ".join("x" for _ in text.split()) for text in table.text]) for table in posts]
    one, other = (results(*tables).query("level == 'non_text'").reset_index(drop=True) for tables in (posts, other_words))
    pd.testing.assert_frame_equal(one, other)


def test_all_levels_are_scored_on_the_same_posts_and_folds():
    """A post is of one of two types, which each level can tell apart and nothing else can be learned from.

    Every level then ranks a fold's posts alike, so its scores agree sample by sample only if the folds are the same.
    """
    short, long = "אבגד הוזח", " ".join(["טילמ נסעפ"] * 5)

    def posts(page, share_long):
        table = write_posts(page, vocabulary(1), START, END, 100)
        text = np.where(np.arange(len(table)) < 100 * share_long, long, short)
        return table.assign(text=text, time=pd.Timestamp("2019-01-07 09:00"), media="Photo")

    table = results(posts("Alon", 0.2), posts("Barak", 0.8), size=18, samples=20)
    auc = table.pivot(index="sample", columns="level", values="auc")
    assert auc.baseline.nunique() > 10
    np.testing.assert_allclose(auc.non_text, auc.baseline)
    np.testing.assert_allclose(auc.proposed, auc.baseline)


def test_the_area_under_the_curve_is_reported_beside_accuracy():
    """Politicians with disjoint vocabularies are ranked without a mistake; with one vocabulary the ranking is chance."""
    apart = results(write_posts("Alon", vocabulary(1), START, END, 60), write_posts("Barak", vocabulary(2), START, END, 60))
    alike = results(write_posts("Alon", vocabulary(1), START, END, 200),
                    write_posts("Barak", vocabulary(1), START, END, 200), samples=40)
    assert by_level(apart, "auc").baseline > 0.99
    assert 0.44 < by_level(alike, "auc").baseline < 0.56


def test_each_distinct_text_is_embedded_once_in_a_run():
    calls = []

    def recording(texts):
        calls.append(list(texts))
        return word_vectors(texts)

    posts = [write_posts(page, vocabulary(1), START, END, 30) for page in ("Alon", "Barak")]
    posts[1].loc[0, "text"] = posts[0].text[0]
    results(*posts, samples=5, embedder=recording)
    assert len(calls) == 1
    assert sorted(calls[0]) == sorted(set(pd.concat(posts).text))
