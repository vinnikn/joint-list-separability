"""Partners who take up their new list's name must not look like convergence once branding is masked.

Two invented politicians, scored through the entry that runs the study. There is no reading rule in this test: the
scores of the two windows are compared directly.
"""
import pandas as pd

from joint_lists.masking import Term
from joint_lists.preparation import prepare
from joint_lists.study import run_study
from small_study import small_settings
from synthetic import vocabulary, word_vectors, write_posts

START, FORMED, END = (pd.Timestamp(day) for day in ("2019-01-01", "2019-02-15", "2019-04-01"))
BRANDING = (Term("ירוק צהוב", "party"), Term('חנ"ן', "party"), Term("התקווה החדשה", "party"))


class Partners:
    """A plan with one pair, Alon and Barak, before and after their list forms."""

    def pair_table(self, posts, settings):
        return pd.DataFrame([{
            "case": "Alon | Barak", "joint_list": "Forest", "re_alliance": False, "same_side": True, "pair": "Alon | Barak", "kind": "allied", "a": "Alon", "b": "Barak",
            "before_start": START, "before_end": FORMED, "after_start": FORMED, "after_end": END,
            "size": 25, "testable": True}])


def partners() -> pd.DataFrame:
    """Each writes about the same things in both windows, naming their own party before and the new list after."""
    shared = vocabulary(1, words=60)
    tables = []
    for page, own, party in (("Alon", 2, "לירוק צהוב"), ("Barak", 3, 'בחנ"ן')):
        words = shared + vocabulary(own, words=6)  # a few words of their own keep them apart somewhat, in both windows
        for start, end, name in ((START, FORMED, party), (FORMED, END, "בתקווה החדשה #התקווה_החדשה")):
            posts = write_posts(page, words, start, end, 60)
            tables.append(posts.assign(text=posts.text + f" {name} {name}"))
    return pd.concat(tables, ignore_index=True)


def scores(branding) -> pd.DataFrame:
    """Mean accuracy: a row per text level, a column per window."""
    posts = prepare(partners(), min_words=5, cross_post_threshold=0.8, branding=branding).posts
    results = run_study(posts, Partners(), small_settings(samples=30), word_vectors).results
    return results.groupby(["level", "window"]).accuracy.mean().unstack().loc[["baseline", "proposed"]]


def test_partners_who_take_up_their_lists_name_converge_on_unmasked_text_only():
    plain, masked = scores(None), scores(BRANDING)
    assert (plain.before > 0.95).all()
    assert (plain.after - plain.before < -0.15).all()
    assert masked.before.between(0.55, 0.95).all()
    assert ((masked.after - masked.before).abs() < 0.06).all()
