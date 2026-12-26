"""On the real posts, before masking and near-verbatim removal, the pair table must give the counts of the methodology.

Expected values are the counts of the methodology, and those of the neighbour and same-side pairs the counts
fixed with the design. Posts are only counted: nothing is scored.
"""
from types import SimpleNamespace

import pandas as pd
import pytest

from joint_lists.plan import STUDY_PLAN
from joint_lists.preparation import prepare

AS_DESIGNED = SimpleNamespace(window_days=45, days_left_out=0, min_posts=15, cap=25)

TESTABLE = [  # joint list, pair, cells before, cells after, sample size, comparison pairs
    ("Blue and White", "Benny Gantz - Yair Lapid", (59, 35), (140, 92), 25, 35),
    ("Blue and White", "Moshe Bogie Ya'alon - Yair Lapid", (55, 53), (94, 92), 25, 35),
    ("Democratic Camp", "Ehud Barak - Tamar Zandberg", (111, 36), (142, 18), 18, 7),
    ("Yamina", "Ayelet Shaked - Bezazel Smotrich", (21, 36), (110, 57), 21, 7),
    ("Yamina", "Bezazel Smotrich - Naftali Bennett", (36, 64), (57, 71), 25, 7),
    ("Labor-Gesher-Meretz", "Amir Peretz - Nitzan Horowitz", (23, 34), (30, 65), 23, 11),
    ("Labor-Gesher-Meretz", "Nitzan Horowitz - Orly Levy-Abkasis", (34, 22), (65, 32), 22, 11),
    ("Labor-Gesher-Meretz", "Itzik Shmuli - Nitzan Horowitz", (47, 34), (41, 65), 25, 11),
    ("Yamina re-formed", "Ayelet Shaked - Rafi Peretz", (42, 37), (76, 35), 25, 11),
    ("Yamina re-formed", "Naftali Bennett - Rafi Peretz", (38, 37), (99, 35), 25, 11),
    ("Yamina re-formed", "Ayelet Shaked - Bezazel Smotrich", (42, 21), (76, 44), 21, 11),
    ("Yamina re-formed", "Bezazel Smotrich - Naftali Bennett", (21, 38), (44, 99), 21, 11),
]
NOT_TESTABLE = {  # with posts on both sides of the formation date
    "Amir Peretz - Tamar Zandberg": "fewer than 15 posts: Tamar Zandberg before (12), Tamar Zandberg after (11)",
    "Orly Levy-Abkasis - Tamar Zandberg": "fewer than 15 posts: Tamar Zandberg before (12), Tamar Zandberg after (11)",
    "Itzik Shmuli - Tamar Zandberg": "fewer than 15 posts: Tamar Zandberg before (12), Tamar Zandberg after (11)",
    "Merav Michaeli - Nitzan Horowitz": "fewer than 15 posts: Merav Michaeli before (10)",
    "Merav Michaeli - Tamar Zandberg":
        "fewer than 15 posts: Merav Michaeli before (10), Tamar Zandberg before (12), Tamar Zandberg after (11)",
}


@pytest.fixture(scope="module")
def pairs(raw_posts):
    return STUDY_PLAN.pair_table(prepare(raw_posts, min_words=5, cross_post_threshold=None, branding=None).posts, AS_DESIGNED)


@pytest.fixture(scope="module")
def allied(pairs):
    return pairs[pairs.kind == "allied"]


def test_the_twelve_testable_allied_pairs_with_cells_sizes_and_comparison_pairs(pairs, allied):
    comparisons = pairs[(pairs.kind == "comparison") & pairs.testable].groupby("case").size()
    found = {(r.joint_list, r.pair, (r.a_before, r.b_before), (r.a_after, r.b_after), r.size_, comparisons[r.case])
             for r in allied[allied.testable].rename(columns={"size": "size_"}).itertuples()}
    assert found == set(TESTABLE)


def test_neighbour_pairs_of_each_joint_list(pairs):
    usable = pairs[(pairs.kind == "neighbour") & pairs.testable]
    assert usable.groupby("joint_list").pair.nunique().to_dict() == {
        "Blue and White": 6, "Democratic Camp": 6, "Yamina": 3, "Labor-Gesher-Meretz": 16, "Yamina re-formed": 8}


def test_an_allied_pair_with_a_larger_sample_size_can_use_fewer_of_its_lists_neighbour_pairs(pairs):
    """Counted by hand from the cells: Shaked has 21 posts, A. Peretz 23, Levy-Abekasis 22 and Smotrich 21 (2020)."""
    usable = pairs[(pairs.kind == "neighbour") & pairs.testable]
    assert usable.groupby("case").size().to_dict() == {
        "Blue and White: Benny Gantz - Yair Lapid": 6, "Blue and White: Moshe Bogie Ya'alon - Yair Lapid": 6,
        "Democratic Camp: Ehud Barak - Tamar Zandberg": 6,
        "Yamina: Ayelet Shaked - Bezazel Smotrich": 3, "Yamina: Bezazel Smotrich - Naftali Bennett": 2,
        "Labor-Gesher-Meretz: Nitzan Horowitz - Orly Levy-Abkasis": 16,
        "Labor-Gesher-Meretz: Amir Peretz - Nitzan Horowitz": 12,
        "Labor-Gesher-Meretz: Itzik Shmuli - Nitzan Horowitz": 8,
        "Yamina re-formed: Ayelet Shaked - Bezazel Smotrich": 8, "Yamina re-formed: Bezazel Smotrich - Naftali Bennett": 8,
        "Yamina re-formed: Ayelet Shaked - Rafi Peretz": 6, "Yamina re-formed: Naftali Bennett - Rafi Peretz": 6}


def test_same_side_comparison_pairs(pairs):
    usable = pairs[(pairs.kind == "comparison") & pairs.testable]
    marked = usable.groupby(["joint_list", "case"]).same_side.sum()
    assert {(joint_list, count) for (joint_list, _), count in marked.items()} == {
        ("Blue and White", 10), ("Democratic Camp", 0), ("Yamina", 0),
        ("Labor-Gesher-Meretz", 3), ("Yamina re-formed", 3)}


def test_seventeen_allied_pairs_have_posts_on_both_sides(allied):
    both_sides = allied[(allied[["a_before", "b_before", "a_after", "b_after"]] > 0).all(axis=1)]
    assert len(both_sides) == 17
    assert both_sides[~both_sides.testable].set_index("pair").reason.to_dict() == NOT_TESTABLE


def test_formation_dates_and_re_alliances(pairs):
    lists = pairs.groupby("joint_list").agg(formed=("before_end", "unique"), re_alliance=("re_alliance", "unique"))
    assert {name: [str(day.date()) for day in days] for name, days in lists.formed.items()} == {
        "Blue and White": ["2019-02-21"], "Democratic Camp": ["2019-07-25"], "Yamina": ["2019-07-29"],
        "Labor-Gesher-Meretz": ["2020-01-13"], "Yamina re-formed": ["2020-01-15"]}
    assert {name for name, flag in lists.re_alliance.items() if list(flag) == [True]} == {"Yamina re-formed"}


def test_before_windows_are_cut_to_the_days_both_pages_exist(raw_posts, allied):
    days = (allied.before_end - allied.before_start).dt.days.set_axis(allied.case)
    assert days[days != 45].to_dict() == {"Blue and White: Benny Gantz - Yair Lapid": 27,
                                          "Blue and White: Moshe Bogie Ya'alon - Yair Lapid": 41}
    first_post = raw_posts.groupby("page").time.min().dt.normalize()
    with_posts = allied[(allied.a_before > 0) & (allied.b_before > 0)]
    for row in with_posts.itertuples():
        assert row.before_start == max(row.before_end - pd.Timedelta(days=45), first_post[row.a], first_post[row.b])


def test_every_politician_in_the_plan_has_a_page(raw_posts, pairs):
    assert set(pairs.a) | set(pairs.b) <= set(raw_posts.page)


def test_no_pair_is_two_kinds_in_one_case(pairs):
    assert not pairs.duplicated(["case", "pair"]).any()
