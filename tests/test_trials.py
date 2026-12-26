"""The trials of the first experiment, on invented changes: each table has one row per usable pair, span and size."""
from datetime import date

import numpy as np
import pandas as pd
import pytest

from joint_lists.settings import FirstExperiment
from joint_lists.trials import run_trials
from small_study import small_settings

SPAN, OTHER_SPAN = "2019-04-08", "2019-09-13"


def experiment(**changes) -> FirstExperiment:
    return FirstExperiment(**{
        "spans": ((date(2019, 4, 8), date(2019, 6, 10)), (date(2019, 9, 13), date(2019, 11, 29))), "trials": 2000,
        "comparison_pairs": (7,), "neighbour_pairs": (), "planted_direction": "convergence", "planted_step": 0.01,
        "planted_largest": 0.50, "flagged_share": 0.8} | changes)


def pairs(baseline, proposed=None, span=SPAN, same_side=False) -> pd.DataFrame:
    """One pair for each change, all of different politicians."""
    baseline = np.asarray(baseline, dtype=float)
    names = [f"{span} {same_side} {i}" for i in range(len(baseline))]
    return pd.DataFrame({"span": span, "size": 18, "pair": names, "a": [f"{n} a" for n in names],
                         "b": [f"{n} b" for n in names], "same_side": same_side, "baseline": baseline,
                         "proposed": baseline if proposed is None else proposed})


def limits(table, **changes):
    """The table of limits of both spans together, or of `span` alone, by comparison pairs and neighbour pairs."""
    span = changes.pop("span", "both")
    found = run_trials(table, [18], experiment(**changes), small_settings()).limits
    return found[found["span"] == span].set_index(["comparison_pairs", "neighbour_pairs"])


def test_the_limit_is_the_smallest_planted_change_that_brings_enough_stand_ins_below_the_band():
    """Half the pairs rise by 0.042 and half fall by it, so the band of 35 of them runs from one to the other. A pair that
    fell leaves it at once, and one that rose needs more than 0.084."""
    table = limits(pairs([0.042, -0.042] * 30), comparison_pairs=(35,))
    assert table.detection_limit[35, 0] == 0.09 and table.false_alarm_rate[35, 0] == 0


def test_changes_that_are_all_the_same_raise_no_false_alarm():
    row = limits(pairs([0.1] * 20)).loc[(7, 0)]
    assert row.false_alarm_rate == 0 and row.detection_limit == 0.01


def test_changes_that_differ_by_chance_alone_raise_false_alarms_at_the_rate_the_band_implies():
    """The band of 11 pairs runs from their second lowest change to their second highest. The stand-in is as likely to be
    in any place among the 12, so it is one of the two lowest in 1/6 of trials and one of the two highest in 1/6."""
    changes = np.random.default_rng(3).normal(size=40)
    row = limits(pairs(changes), comparison_pairs=(11,), trials=10_000).loc[(11, 0)]
    assert row.false_alarm_rate == pytest.approx(1 / 3, abs=0.02)
    assert row.false_alarm_rate_convergence == pytest.approx(1 / 6, abs=0.02)


def test_classifiers_that_disagree_raise_no_false_alarm():
    changes = np.random.default_rng(3).normal(size=40)
    assert limits(pairs(changes, -changes)).false_alarm_rate[7, 0] == 0


def test_a_limit_beyond_the_largest_planted_change_is_said_to_be_so():
    row = limits(pairs([0.042, -0.042] * 30), comparison_pairs=(35,), planted_largest=0.05).loc[(35, 0)]
    assert pd.isna(row.detection_limit) and row.note.startswith("not reached") and row.trials == 2000


def test_with_neighbour_pairs_a_change_must_leave_their_band_too():
    """The same-side pairs fall by 0.095, so a stand-in among pairs that do not change must fall by more."""
    table = limits(pd.concat([pairs([0.0] * 400), pairs([-0.095] * 10, same_side=True)]), neighbour_pairs=(3,))
    assert table.detection_limit.to_dict() == {(7, 0): 0.01, (7, 3): 0.10}


def test_the_pairs_of_one_trial_come_from_one_span():
    """Every pair of one span falls by 0.3 and none of the other does. Mixed, they would raise false alarms."""
    row = limits(pd.concat([pairs([-0.3] * 20), pairs([0.0] * 20, span=OTHER_SPAN)])).loc[(7, 0)]
    assert row.false_alarm_rate == 0 and row.detection_limit == 0.01 and row.usable_pairs == 40 and row.politicians == 80


def test_a_span_with_too_few_pairs_supplies_no_trial_and_is_reported():
    table = pd.concat([pairs([0.0] * 7), pairs([0.0] * 20, span=OTHER_SPAN)])
    both, alone = (limits(table, span=span).loc[(7, 0)] for span in ("both", SPAN))
    assert both.usable_pairs == 20 and both.trials == 2000
    assert alone.trials == 0 and pd.isna(alone.detection_limit) and pd.isna(alone.false_alarm_rate)
    for row in (both, alone):
        assert f"too few pairs in {SPAN}: 7 usable, 8 needed" in row.note


def test_too_few_same_side_pairs_are_reported_with_their_number():
    """The stand-in may be a same-side pair itself, so three neighbour pairs need four."""
    table = pd.concat([pairs([0.0] * 20), pairs([0.0] * 3, same_side=True)])
    row = limits(table, neighbour_pairs=(3,)).loc[(7, 3)]
    assert row.trials == 0 and "3 same-side, 4 needed" in row.note


def test_a_size_at_which_a_span_has_no_usable_pair_is_reported():
    found = run_trials(pairs([0.0] * 20), [18, 25], experiment(), small_settings()).limits.set_index(["span", "size"])
    assert found.trials["both", 25] == 0 and f"{SPAN}: 0 usable" in found.note["both", 25]
    assert f"{OTHER_SPAN}: 0 usable" in found.note["both", 18]


def test_the_stand_in_is_never_among_its_own_comparison_pairs():
    """Of twelve pairs eleven are drawn, so the two lowest and the two highest always lie outside the band of the others."""
    row = limits(pairs(range(12)), comparison_pairs=(11,), trials=10_000).loc[(11, 0)]
    assert row.false_alarm_rate == pytest.approx(1 / 3, abs=0.02)


def test_no_pair_is_both_a_neighbour_and_a_comparison_pair_in_one_trial():
    """Of eleven pairs all are drawn. Four are same-side: one falls by 1 and three by 0.1. Whichever of the four is not a
    neighbour pair must be a comparison pair, so the lower of the two bands always reaches down to -0.4 at least, and a
    planted change of 0.2 is flagged only if the stand-in is the pair that fell by 1."""
    table = pd.concat([pairs([0.0] * 7), pairs([-1.0, -0.1, -0.1, -0.1], same_side=True)])
    shares = run_trials(table, [18], experiment(neighbour_pairs=(3,), trials=10_000), small_settings()).shares
    one = shares[(shares["span"] == "both") & (shares.neighbour_pairs == 3)].set_index("planted")
    assert one.flagged[0.2] == pytest.approx(1 / 11, abs=0.02)
    row = limits(table.iloc[1:], neighbour_pairs=(3,)).loc[(7, 3)]
    assert row.trials == 0 and "10 usable, 11 needed" in row.note


def test_the_share_flagged_is_given_at_every_planted_size():
    shares = run_trials(pairs([0.042, -0.042] * 30), [18], experiment(comparison_pairs=(35,)), small_settings()).shares
    one = shares[shares["span"] == "both"].set_index("planted")
    assert list(one.index) == [round(0.01 * i, 2) for i in range(51)]
    assert one.flagged[0.08] == pytest.approx(0.5, abs=0.05) and one.flagged[0.09] == 1


def test_the_same_seed_gives_the_same_tables_with_any_number_of_workers():
    table = pairs(np.random.default_rng(3).normal(size=40))
    one, two = (run_trials(table, [18], experiment(trials=200), small_settings(), workers=n) for n in (1, 2))
    pd.testing.assert_frame_equal(one.limits, two.limits)
    pd.testing.assert_frame_equal(one.shares, two.shares)
