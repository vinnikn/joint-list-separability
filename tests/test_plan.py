"""The study plan, checked on the pair table that comes out."""
from dataclasses import replace
from types import SimpleNamespace

import pandas as pd
import pytest

from joint_lists.plan import JointList, StudyPlan

SETTINGS = SimpleNamespace(window_days=10, days_left_out=0, min_posts=3, cap=5)
FORMED = pd.Timestamp("2019-05-20")


def posts_of(cells):
    """Posts from page -> (posts in the before window, posts in the after window), one a day out from the date."""
    rows = [(page, FORMED + pd.Timedelta(days=day))
            for page, (before, after) in cells.items() for day in [*range(-before, 0), *range(after)]]
    return pd.DataFrame(rows, columns=["page", "time"])


# Oak (Ada, Avi) and Elm (Eli) form Forest; River and Lake run unchanged; Hill was itself formed in this wave.
# Forest, River and Hill recommended Blum. Lake recommended nobody. In the next election River backed Katz.
PLAN = StudyPlan(
    joint_lists=(JointList("Forest", "2019-05-20", 1, {"Oak": ("Ada", "Avi"), "Elm": ("Eli",)}),
                 JointList("Hill", "2019-05-25", 1, {"Rock": ("Hen",), "Sand": ("Hod",)}, re_alliance=True)),
    unchanged_lists={1: {"River": ("Rina", "Ron"), "Lake": ("Lea",)}, 2: {"Sea": ("Sami",)}},
    sides={1: {"Forest": "Blum", "Hill": "Blum", "River": "Blum", "Lake": None}, 2: {"Sea": "Blum", "River": "Katz"}},
)
CELLS = {"Ada": (4, 8), "Avi": (2, 8), "Eli": (9, 6), "Hen": (9, 9), "Hod": (9, 9),
         "Rina": (5, 5), "Ron": (4, 4), "Lea": (6, 3), "Sami": (9, 9)}


def forest(cells=CELLS, plan=PLAN, settings=SETTINGS):
    pairs = plan.pair_table(posts_of(cells), settings)
    return pairs[pairs.joint_list == "Forest"]


def kinds(pairs):
    return {(row.a, row.b): row.kind for row in pairs.itertuples()}


def with_sides(**changed):
    return replace(PLAN, sides={1: PLAN.sides[1] | changed})


def test_who_is_an_allied_a_comparison_a_neighbour_and_a_standing_pair():
    assert kinds(forest()) == {
        ("Ada", "Eli"): "allied", ("Avi", "Eli"): "allied",
        ("Lea", "Rina"): "comparison", ("Lea", "Ron"): "comparison",
        ("Ada", "Rina"): "neighbour", ("Ada", "Ron"): "neighbour",
        ("Avi", "Rina"): "neighbour", ("Avi", "Ron"): "neighbour",
        ("Eli", "Rina"): "neighbour", ("Eli", "Ron"): "neighbour",
        ("Rina", "Ron"): "standing", ("Ada", "Avi"): "standing",
    }


def neighbours(plan):
    pairs = forest(plan=plan)
    return pairs[pairs.kind == "neighbour"]


def test_a_politician_on_a_list_with_no_side_is_in_no_neighbour_pair():
    assert "Lea" not in {*neighbours(PLAN).a, *neighbours(PLAN).b}
    assert neighbours(with_sides(Forest=None)).empty  # not even with Lake, which has no side either


def test_a_politician_on_a_list_formed_in_the_same_wave_is_not_a_neighbour():
    assert not {"Hen", "Hod"} & {*neighbours(PLAN).a, *neighbours(PLAN).b}


def test_neighbour_pairs_follow_the_side_in_that_election():
    assert neighbours(with_sides(River="Katz")).empty
    lake = neighbours(with_sides(River="Katz", Lake="Blum"))
    assert set(lake.pair) == {"Ada - Lea", "Avi - Lea", "Eli - Lea"}


def test_every_neighbour_pair_of_a_joint_list_is_used_for_each_of_its_testable_allied_pairs():
    pairs = forest(CELLS | {"Avi": (9, 9)})
    used = pairs[pairs.kind == "neighbour"].groupby("case").pair.agg(set)
    assert list(used.index) == ["Forest: Ada - Eli", "Forest: Avi - Eli"]
    assert used.iloc[0] == used.iloc[1] and len(used.iloc[0]) == 6


def test_pairs_whose_two_lists_share_a_side_are_marked():
    def marked(plan):
        pairs = forest(plan=plan)
        return pairs[pairs.kind == "comparison"].set_index("pair").same_side.to_dict()
    assert marked(PLAN) == {"Lea - Rina": False, "Lea - Ron": False}
    assert marked(with_sides(Lake="Blum")) == {"Lea - Rina": True, "Lea - Ron": True}
    assert marked(with_sides(River=None)) == {"Lea - Rina": False, "Lea - Ron": False}  # no side is not a shared side


def test_a_list_missing_from_the_side_table_is_an_error_and_not_a_list_with_no_side():
    plan = replace(PLAN, sides={1: {"Forest": "Blum", "Hill": "Blum", "River": "Blum"}})
    with pytest.raises(KeyError, match="Lake"):
        forest(plan=plan)


def test_a_pair_is_sampled_at_its_smallest_cell_up_to_the_cap():
    more = CELLS | {"Ada": (9, 9)}
    assert forest().set_index("pair").loc["Ada - Eli", "size"] == 4
    assert forest(more).set_index("pair").loc["Ada - Eli", "size"] == 5


def test_an_allied_pair_below_the_minimum_is_not_testable_and_has_no_references():
    row = forest().set_index("pair").loc["Avi - Eli"]
    assert not row.testable
    assert row.reason == "fewer than 3 posts: Avi before (2)"
    assert pd.isna(row["size"])
    assert set(forest().case) == {"Forest: Ada - Eli", "Forest: Avi - Eli"}
    assert (forest().case == "Forest: Avi - Eli").sum() == 1


def test_other_pairs_need_the_allied_pairs_sample_size_in_every_cell():
    pairs = forest().set_index("pair")
    assert pairs.loc["Rina - Ron", ["testable", "reason", "size"]].tolist() == [True, "", 4]
    assert pairs.loc["Lea - Ron", ["testable", "reason", "size"]].tolist() == [False, "fewer than 4 posts: Lea after (3)", 4]


def test_windows_are_half_open_and_meet_at_the_formation_date():
    row = forest().iloc[0]
    assert [str(day.date()) for day in (row.before_start, row.before_end, row.after_start, row.after_end)] == [
        "2019-05-10", "2019-05-20", "2019-05-20", "2019-05-30"]
    edges = pd.DataFrame({"page": "Ada", "time": pd.to_datetime(
        ["2019-05-09 23:59:59", "2019-05-10", "2019-05-19 23:59:59", "2019-05-20", "2019-05-29 23:59:59", "2019-05-30"], format="ISO8601")})
    row = PLAN.pair_table(edges, SETTINGS).set_index("pair").loc["Ada - Eli"]
    assert (row.a_before, row.a_after) == (2, 2)


def test_days_left_out_shorten_both_windows_and_do_not_move_them():
    settings = SimpleNamespace(**vars(SETTINGS) | {"days_left_out": 3})
    row = forest({name: (9, 9) for name in CELLS}, settings=settings).iloc[0]
    assert [str(day.date()) for day in (row.before_start, row.before_end, row.after_start, row.after_end)] == [
        "2019-05-10", "2019-05-17", "2019-05-23", "2019-05-30"]
    assert (row.a_before, row.a_after) == (6, 6)  # one post a day, the formation date's own among those left out
    late = replace(PLAN, page_starts={"Ada": "2019-05-14"})
    row = forest({name: (9, 9) for name in CELLS}, late, settings).iloc[0]
    assert (str(row.before_start.date()), str(row.before_end.date()), row.a_before) == ("2019-05-14", "2019-05-17", 3)


def test_the_before_window_starts_when_both_pages_exist():
    plan = replace(PLAN, page_starts={"Ada": "2019-05-14", "Rina": "2019-05-18"})
    pairs = forest({name: (9, 9) for name in CELLS}, plan)
    of_ada, of_avi = (pairs[pairs.case == f"Forest: {name} - Eli"] for name in ("Ada", "Avi"))
    assert set(of_ada.before_start) == {pd.Timestamp("2019-05-14")}  # its comparison and standing pairs too
    assert set(of_ada.a_before) == {6}
    assert set(of_avi.before_start) == {pd.Timestamp("2019-05-10")}


def test_re_alliances_are_marked():
    pairs = PLAN.pair_table(posts_of(CELLS), SETTINGS)
    assert pairs.groupby("joint_list").re_alliance.unique().map(list).to_dict() == {"Forest": [False], "Hill": [True]}
