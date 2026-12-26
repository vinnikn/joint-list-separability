"""The mock plan and the first experiment, on posts by invented politicians dated in the development spans."""
from dataclasses import replace
from datetime import date

import pandas as pd
import pytest

from joint_lists.first_experiment import LISTMATES, MOCK_PLAN_SIDES, MockPlan, run_first_experiment
from joint_lists.plan import STUDY_PLAN
from joint_lists.settings import load_settings
from joint_lists.sides import load_sides
from small_study import small_settings
from synthetic import vocabulary, word_vectors, write_posts

FIRST, SECOND = (date(2019, 4, 8), date(2019, 6, 10)), (date(2019, 9, 13), date(2019, 11, 29))
# Ada and Eli are listmates, and so make no pair. Ada, Eli and Rina are on one side in the first span; Hila has no side.
PAGES = "Ada", "Eli", "Rina", "Hila", "Noa"
PLAN = MockPlan(spans=(FIRST, SECOND), sizes=(18, 20), listmates=(frozenset({"Ada", "Eli"}),),
                sides=({"Ada": "Blum", "Eli": "Blum", "Rina": "Blum", "Hila": None, "Noa": "Katz"}, {}))
FILE = load_settings()
SMALL = replace(FILE, study=small_settings(samples=2), first_experiment=replace(
    FILE.first_experiment, trials=50, comparison_pairs=(3,), neighbour_pairs=(1, 3)))


def written() -> pd.DataFrame:
    """25 posts by each politician in each half of the first span, except Noa, who has 19 after the mock date."""
    return pd.concat([write_posts(page, vocabulary(i), *dates, 19 if page == "Noa" and dates[0] == "2019-05-09" else 25)
                      for i, page in enumerate(PAGES) for dates in (("2019-04-08", "2019-05-09"), ("2019-05-09", "2019-06-09"))],
                     ignore_index=True)


@pytest.fixture(scope="module")
def table():
    return PLAN.pair_table(written(), SMALL.study)


def test_the_mock_date_is_the_middle_of_the_span_with_windows_of_31_and_38_days(table):
    dates = table.groupby("span", sort=False)[["before_start", "before_end", "after_start", "after_end"]].first().astype(str)
    assert dates.values.tolist() == [["2019-04-08", "2019-05-09", "2019-05-09", "2019-06-09"],
                                     ["2019-09-13", "2019-10-21", "2019-10-21", "2019-11-28"]]


def test_listmates_make_no_pair_and_every_other_two_politicians_make_one(table):
    pairs = table[(table["span"] == "2019-04-08") & (table["size"] == 18)]
    assert len(pairs) == 9 and "Ada - Eli" not in set(pairs.pair) and set(table.kind) == {"comparison"}


def test_a_pair_is_usable_at_a_size_that_all_four_cells_hold(table):
    first = table[table["span"] == "2019-04-08"]
    assert first[first["size"] == 18].testable.all()
    short = first[(first["size"] == 20) & ~first.testable]
    assert len(short) == 4 and short.reason.eq("fewer than 20 posts: Noa after (19)").all()
    assert not table[table["span"] == "2019-09-13"].testable.any()


def test_same_side_pairs_are_those_on_one_recorded_side(table):
    pairs = table[(table["span"] == "2019-04-08") & (table["size"] == 18)]
    assert set(pairs[pairs.same_side].pair) == {"Ada - Rina", "Eli - Rina"}
    assert not table[table["span"] == "2019-09-13"].same_side.any()


def test_the_experiment_gives_scores_limits_and_the_shuffled_level():
    done = run_first_experiment(written(), PLAN, SMALL, word_vectors)
    assert len(done.scores) == (9 + 5) * 2 * 4 and done.scores.samples.eq(2).all()
    one = done.scores[(done.scores["size"] == 18) & (done.scores.level == "baseline")]
    assert one.accuracy.gt(0.9).all()  # each has a vocabulary of her own
    limits = done.limits.set_index(["span", "size", "comparison_pairs", "neighbour_pairs"])
    assert limits.loc[("both", 18, 3, 1)].trials == 50 and limits.loc[("both", 18, 3, 1)].usable_pairs == 9
    assert "2 same-side, 4 needed" in limits.loc[("both", 18, 3, 3)].note
    assert done.shuffled["size"].tolist() == [18, 20] and done.shuffled.pairs.tolist() == [9, 5]
    level = done.scores[(done.scores["size"] == 20) & (done.scores.level == "shuffled")].accuracy.mean()
    assert done.shuffled.accuracy.iloc[1] == pytest.approx(level)
    assert done.shuffled.within.eq((done.shuffled.accuracy - 0.5).abs() <= 0.02).all()


def test_posts_outside_the_spans_are_neither_embedded_nor_scored():
    outside = pd.concat([write_posts(page, ["outside"] + vocabulary(9), *dates, 30) for page in PAGES
                         for dates in (("2019-03-01", "2019-04-08"), ("2019-06-10", "2019-07-01"))])
    seen = []
    done = run_first_experiment(pd.concat([written(), outside], ignore_index=True), PLAN, SMALL,
                                lambda texts: seen.extend(texts) or word_vectors(texts))
    assert seen and not set(seen) & set(outside.text)
    pd.testing.assert_frame_equal(done.scores, run_first_experiment(written(), PLAN, SMALL, word_vectors).scores)


@pytest.mark.parametrize("span", [(date(2019, 4, 6), date(2019, 6, 8)), (date(2019, 9, 11), date(2019, 11, 27))])
def test_a_span_that_touches_a_study_window_is_refused(span):
    with pytest.raises(ValueError, match="study window"):
        run_first_experiment(written(), replace(PLAN, spans=(span,), sides=({},)), SMALL, word_vectors)


def test_a_plan_with_a_window_outside_its_spans_is_refused():
    class Later(MockPlan):
        def pair_table(self, posts, settings):
            table = super().pair_table(posts, settings)
            return table.assign(after_end=table.after_end + pd.Timedelta(days=2))
    with pytest.raises(ValueError, match="outside the development spans"):
        run_first_experiment(written(), Later(PLAN.spans, PLAN.sizes, PLAN.listmates, PLAN.sides), SMALL, word_vectors)


def test_no_allied_pair_can_be_drawn():
    for joint_list in STUDY_PLAN.joint_lists:
        members = {page for constituent in joint_list.constituents.values() for page in constituent}
        assert any(members <= group for group in LISTMATES), joint_list.name


def test_the_sides_are_those_of_the_election_before_each_span():
    first, second = MOCK_PLAN_SIDES
    assert first["Avigdor Liberman"] == "Netanyahu" and second["Avigdor Liberman"] is None
    assert first["Orly Levy-Abkasis"] is None and second["Orly Levy-Abkasis"] == "Gantz"
    assert first["Ayman Odeh"] is None and second["Ayman Odeh"] == "Gantz"
    assert first["Stav Shaffir"] == second["Stav Shaffir"] == first["Gabi Ashkenazi"] == "Gantz"
    assert first["Itamar Ben-Gvir"] == "Netanyahu"
    for sides, absent in ((first, {"Ehud Barak", "Tzipi Livni"}), (second, {"Avi Gabbay", "Tzipi Livni", "Itamar Ben-Gvir", "Moshe Feiglin"})):
        assert not absent & sides.keys() and len(sides) == 26 - len(absent)
    assert {side for sides in MOCK_PLAN_SIDES for side in sides.values()} == {"Netanyahu", "Gantz", None}
    assert load_sides()["April 2019"]["Zehut"] is None and first["Moshe Feiglin"] is None
