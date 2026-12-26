"""The reading rule on small tables written by hand, without running a study."""
import numpy as np
import pandas as pd
import pytest

from joint_lists.reading import changes, clear_direction, leave_one_out, read

ELEVEN = [i / 100 for i in range(11)]  # its 10th percentile is 0.01 and its 90th 0.09
MIDDLE = (0.1, 0.9)  # the middle 80%


def case(allied, comparison, name="Forest: Ada - Eli", neighbour=()):
    """A change table for one case. `allied` gives the change on each classifier; the other pairs change alike on both."""
    rows = [("allied", "Ada - Eli", level, change) for level, change in zip(("baseline", "proposed"), allied)]
    rows += [(kind, f"pair {i}", level, change) for kind, group in (("comparison", comparison), ("neighbour", neighbour))
             for i, change in enumerate(group) for level in ("baseline", "proposed")]
    return pd.DataFrame(rows, columns=["kind", "pair", "level", "change"]).assign(case=name)


def test_the_band_runs_from_the_10th_to_the_90th_percentile():
    table = read(case((0, 0), ELEVEN), MIDDLE, "linear")
    assert table.comparison_low.tolist() == pytest.approx([0.01, 0.01])
    assert table.comparison_high.tolist() == pytest.approx([0.09, 0.09])
    assert table.comparison_pairs.tolist() == [11, 11]


def test_the_interpolation_method_is_the_one_named():
    """Of three changes, the 10th percentile lies a fifth of the way from the first to the second."""
    three = [0.0, 0.1, 0.3]
    assert read(case((0, 0), three), MIDDLE, "linear").comparison_low[0] == pytest.approx(0.02)
    assert read(case((0, 0), three), MIDDLE, "lower").comparison_low[0] == 0.0
    assert read(case((0, 0), three), MIDDLE, "higher").comparison_low[0] == 0.1


@pytest.mark.parametrize("allied, places, direction", [
    ((-0.02, -0.01), ["below", "below"], "convergence"),
    ((0.10, 0.20), ["above", "above"], "divergence"),
    ((-0.02, 0.05), ["below", "inside"], "none"),
    ((0.05, 0.20), ["inside", "above"], "none"),
    ((-0.02, 0.20), ["below", "above"], "none"),
    ((0.05, 0.05), ["inside", "inside"], "none"),
])
def test_a_change_counts_only_if_it_is_outside_in_the_same_direction_on_both_classifiers(allied, places, direction):
    table = read(case(allied, ELEVEN), MIDDLE, "linear")
    assert table.comparison_place.tolist() == places
    assert table.comparison_direction.tolist() == [direction, direction]


def test_a_change_equal_to_the_edge_of_the_band_is_inside():
    assert read(case((0.2, 0.3), [0.2, 0.3]), MIDDLE, "nearest").comparison_place.tolist() == ["inside", "inside"]


def test_without_comparison_pairs_there_is_no_band_to_lie_outside():
    table = read(case((-0.5, -0.5), []), MIDDLE, "linear")
    assert table.comparison_place.tolist() == ["no band", "no band"]
    assert table.comparison_direction.tolist() == ["none", "none"]
    assert table.comparison_pairs.tolist() == [0, 0]


@pytest.mark.parametrize("allied, neighbour, verdict, direction", [
    ((-0.02, -0.02), ELEVEN, "clear change", "convergence"),
    ((0.10, 0.20), ELEVEN, "clear change", "divergence"),
    ((-0.02, -0.02), [-0.1, 0.0, 0.1], "no clear change", "none"),  # as large a change as the neighbour pairs'
    ((-0.02, -0.02), [-0.3, -0.2], "no clear change", "none"),  # above the neighbour band, below the comparison band
    ((-0.02, 0.05), ELEVEN, "no clear change", "none"),
    ((-0.02, -0.02), [], "no clear change", "none"),
])
def test_a_clear_change_lies_outside_both_bands_in_the_same_direction_on_both_classifiers(
        allied, neighbour, verdict, direction):
    table = read(case(allied, ELEVEN, neighbour=neighbour), MIDDLE, "linear")
    assert table.verdict.tolist() == [verdict] * 2
    assert table.direction.tolist() == [direction] * 2


def test_the_table_says_which_band_is_missing():
    no_neighbours = read(case((-0.5, -0.5), ELEVEN), MIDDLE, "linear")
    assert no_neighbours.comparison_direction.tolist() == ["convergence"] * 2
    assert no_neighbours.neighbour_place.tolist() == ["no band"] * 2
    assert no_neighbours.neighbour_pairs.tolist() == [0, 0] and no_neighbours.neighbour_width.isna().all()
    no_comparison = read(case((-0.5, -0.5), [], neighbour=ELEVEN), MIDDLE, "linear")
    assert no_comparison.neighbour_place.tolist() == ["below"] * 2
    assert no_comparison.comparison_place.tolist() == ["no band"] * 2
    assert no_comparison.verdict.tolist() == ["no clear change"] * 2


def test_each_band_is_reported_with_its_width_and_the_number_of_pairs_it_rests_on():
    table = read(case((0, 0), ELEVEN, neighbour=[0.0, 0.1, 0.3]), MIDDLE, "linear")
    assert table.comparison_width.tolist() == pytest.approx([0.08, 0.08])
    assert table.neighbour_low.tolist() == pytest.approx([0.02, 0.02])
    assert table.neighbour_high.tolist() == pytest.approx([0.26, 0.26])
    assert table.neighbour_width.tolist() == pytest.approx([0.24, 0.24])
    assert table.neighbour_pairs.tolist() == [3, 3]


def test_the_rule_reads_whole_columns_of_changes_with_or_without_neighbour_pairs():
    comparison = np.array(["convergence", "convergence", "divergence", "none"])
    neighbour = np.array(["convergence", "divergence", "divergence", "none"])
    assert clear_direction(comparison).tolist() == comparison.tolist()
    assert clear_direction(comparison, neighbour).tolist() == ["convergence", "none", "divergence", "none"]


def among(allied, comparison, name="Forest: Ada - Eli"):
    """A change table for one case whose comparison pairs are named by their politicians. All change alike on both levels."""
    rows = [("allied", "Ada", "Eli", allied)] + [("comparison", *pair, change) for pair, change in comparison.items()]
    table = pd.DataFrame(rows, columns=["kind", "a", "b", "change"]).assign(case=name)
    return table.merge(pd.DataFrame({"level": ["baseline", "proposed"]}), how="cross")


def test_the_comparison_band_is_given_with_each_politician_left_out_and_whether_the_verdict_changes():
    """Rina's two pairs change most, one each way. Ada and Eli's fall is inside the band only while they are in it."""
    table = leave_one_out(among(-0.2, {("Lea", "Rina"): -0.5, ("Rina", "Sami"): 0.5, ("Lea", "Sami"): 0.0,
                                       ("Hila", "Lea"): 0.01, ("Hila", "Sami"): -0.01}), MIDDLE, "linear")
    assert table.level.tolist() == ["baseline", "proposed"] * 4
    table = table[table.level == "baseline"].set_index("left_out")
    assert table.pairs.to_dict() == {"Hila": 3, "Lea": 2, "Rina": 3, "Sami": 2}
    assert table.loc["Rina", ["low", "high", "width"]].tolist() == pytest.approx([-0.008, 0.008, 0.016])
    assert table.loc["Hila", ["low", "high", "width"]].tolist() == pytest.approx([-0.4, 0.4, 0.8])
    assert table.direction.to_dict() == {"Hila": "none", "Lea": "convergence", "Rina": "convergence", "Sami": "none"}
    assert table.verdict_changes.to_dict() == {"Hila": False, "Lea": True, "Rina": True, "Sami": False}


def test_leaving_out_the_only_comparison_pairs_leaves_no_band_and_so_no_verdict_outside_it():
    table = leave_one_out(among(-0.2, {("Lea", "Rina"): 0.0}), MIDDLE, "linear")
    assert table.place.eq("no band").all() and table.pairs.eq(0).all() and table.verdict_changes.all()


def test_only_the_politicians_of_a_cases_own_comparison_pairs_are_left_out_of_it():
    """Ada is allied in one case and in a comparison pair of the other; the third has no comparison pairs."""
    table = leave_one_out(pd.concat([among(0, {("Lea", "Rina"): 0.0}, "one"), among(0, {("Ada", "Sami"): 0.0}, "two"),
                                     among(0, {}, "three")]), MIDDLE, "linear")
    assert table.groupby("case").left_out.unique().map(list).to_dict() == {"one": ["Lea", "Rina"], "two": ["Ada", "Sami"]}


def test_the_table_says_what_share_of_the_shuffled_changes_lies_below_the_observed_one():
    """On the baseline one of four lies below and one is equal, which counts half; on the proposed approach all do."""
    changes = pd.concat([case((-0.1, 0.3), ELEVEN), case((0.0, 0.0), ELEVEN, "not shuffled")])
    shuffled = pd.DataFrame({"case": "Forest: Ada - Eli", "shuffle": [0, 1, 2, 3] * 2,
                             "level": ["baseline"] * 4 + ["proposed"] * 4, "change": [-0.2, 0.1 - 0.2, 0.0, 0.1] * 2})
    table = read(changes, MIDDLE, "linear", shuffled)
    assert table.shuffles.tolist() == [4, 4, 0, 0]
    np.testing.assert_allclose(table.share_shuffled_below, [0.375, 1.0, np.nan, np.nan])


def test_each_case_is_read_against_its_own_comparison_pairs():
    table = read(pd.concat([case((-0.02, -0.02), ELEVEN, "one"), case((-0.02, -0.02), [-0.1, 0.0, 0.1], "two")]), MIDDLE, "linear")
    assert table.groupby("case").comparison_direction.first().to_dict() == {"one": "convergence", "two": "none"}


def test_a_change_is_the_mean_over_the_samples_and_its_spread_their_standard_deviation():
    """One pair in two cases that differ in their dates and size, each with its own scores."""
    days = pd.to_datetime(["2019-01-07", "2019-02-21", "2019-04-07"])
    later = days + pd.Timedelta(days=180)
    pairs = pd.DataFrame([
        {"case": name, "joint_list": name, "re_alliance": False, "kind": "comparison", "pair": "Lea - Rina",
         "a": "Lea", "b": "Rina",
         "same_side": True, "size": size, "testable": testable, "before_start": dates[0], "before_end": dates[1],
         "after_start": dates[1], "after_end": dates[2]}
        for name, dates, size, testable in (("Forest", days, 20, True), ("Hill", later, 18, True), ("Lake", later, 18, False))])
    scores = [(20, days, "before", [0.6, 0.8]), (20, days, "after", [0.5, 0.9]),
              (18, later, "before", [0.9, 0.9]), (18, later, "after", [0.7, 0.7])]
    results = pd.DataFrame([
        {"pair": "Lea - Rina", "window": window, "start": dates[int(window == "after")], "end": dates[1 + int(window == "after")],
         "size": size, "level": "baseline", "sample": i, "accuracy": accuracy, "auc": accuracy / 2}
        for size, dates, window, accuracies in scores for i, accuracy in enumerate(accuracies)])
    table = changes(pairs, results).set_index("case")
    assert list(table.index) == ["Forest", "Hill"]
    assert table.kind.eq("comparison").all()
    numbers = table[["before", "after", "change", "spread", "auc_before", "auc_after", "auc_change", "auc_spread"]]
    # Forest's two samples change by -0.1 and +0.1, Hill's both by -0.2.
    np.testing.assert_allclose(numbers, [[0.7, 0.7, 0, 0.02**0.5, 0.35, 0.35, 0, 0.005**0.5],
                                         [0.9, 0.7, -0.2, 0, 0.45, 0.35, -0.1, 0]], atol=1e-12)
