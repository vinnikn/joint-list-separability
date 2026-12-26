"""The main-run command from end to end, in a rehearsal: invented posts, invented names, a repository of its own."""
import pandas as pd
import pytest

from joint_lists.main_run import with_limits
from joint_lists.paths import REPO
from rehearsal import INVENTED, command, make_rehearsal, written

# Two allied politicians of Blue and White (the third has no posts), two on their side, two on the other.
PAGES = ["Benny Gantz", "Yair Lapid", "Avi Gabbay", "Tamar Zandberg", "Benjamin Netanyahu", "Miri Regev"]
MAIN_RUN_TABLES = tuple(f"results/main_run_{name}" for name in (
    "cross_posts.csv", "scores.csv.gz", "changes.csv", "shuffled_level.csv", "shuffled_changes.csv.gz", "left_out.csv",
    "reading.csv"))
POSTS = written(PAGES, [("2019-01-25", "2019-02-21", 24), ("2019-02-21", "2019-04-07", 27)])


def tables(repository) -> dict[str, pd.DataFrame]:
    return {name.removeprefix("results/main_run_").split(".")[0]: pd.read_csv(repository / name)
            for name in MAIN_RUN_TABLES if (repository / name).exists()}


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory):
    root = tmp_path_factory.mktemp("rehearsal")
    repository = make_rehearsal(root, POSTS)
    done = command(root, "main-run", "--workers", "2")
    assert done.returncode == 0, done.stdout + done.stderr
    return root, repository, done.stdout, tables(repository)


def test_the_command_writes_every_table(rehearsed):
    _, repository, printed, found = rehearsed
    assert len(found) == len(MAIN_RUN_TABLES)
    assert "scoring: 22 of 22" in printed and "shuffling: 3 of 3" in printed


def test_the_scores_join_the_pair_table_of_every_kind_of_pair(rehearsed):
    found = rehearsed[3]
    pairs, scores = found["cross_posts"], found["scores"]
    testable = pairs[pairs.testable]
    assert testable.kind.value_counts().to_dict() == {"comparison": 5, "neighbour": 4, "allied": 1, "standing": 1}
    for window in ("before", "after"):
        joined = testable.merge(scores[scores.window == window], left_on=["pair", f"{window}_start", f"{window}_end", "size"],
                                right_on=["pair", "start", "end", "size"])
        assert joined.groupby("pair").size().tolist() == [2 * 4] * 11  # samples and levels
    assert len(scores) == 11 * 2 * 2 * 4


def test_the_change_table_has_the_separability_of_every_pair_and_marks_its_kind(rehearsed):
    changes = rehearsed[3]["changes"]
    assert len(changes) == 11 * 4 and changes[["before", "after", "auc_before", "auc_after"]].notna().all(axis=None)
    assert {"kind", "same_side", "re_alliance"} <= set(changes) and changes.same_side.any() and not changes.same_side.all()


def test_the_reading_table_has_the_bands_the_shuffles_and_the_detection_limit(rehearsed):
    found = rehearsed[3]
    reading = found["reading"]
    pair = f"{INVENTED['Benny Gantz']} - {INVENTED['Yair Lapid']}"
    assert reading.pair.tolist() == [pair] * 4 and reading.comparison_pairs.eq(5).all() and reading.neighbour_pairs.eq(4).all()
    assert reading[["comparison_width", "neighbour_width", "verdict", "detection_limit", "false_alarm_rate"]].notna().all(axis=None)
    assert reading.limit_is_for.eq("nearest case tried").all()
    assert reading.set_index("level").shuffles.to_dict() == {"shuffled": 0, "non_text": 0, "baseline": 3, "proposed": 3}
    assert len(found["shuffled_changes"]) == 3 * 2
    assert len(found["left_out"]) == 4 * 4  # the politicians in the comparison pairs, and the levels


def test_the_shuffled_level_is_given_for_every_pair_and_window(rehearsed):
    level, scores = rehearsed[3]["shuffled_level"], rehearsed[3]["scores"]
    keys = ["pair", "window", "start", "end", "size"]
    expected = scores[scores.level == "shuffled"].groupby(keys)[["accuracy", "auc"]].mean()
    pd.testing.assert_frame_equal(level.set_index(keys).sort_index()[["accuracy", "auc"]], expected)
    assert len(level) == 22 and level.samples.eq(2).all()
    assert level.departs.equals((level.accuracy - 0.5).abs() > 0.05)


def test_the_cross_post_table_has_shares_of_every_pair_before_and_after(rehearsed):
    shares = rehearsed[3]["cross_posts"].query("kind == 'allied'").set_index("a")
    allied = shares.loc[INVENTED["Benny Gantz"]]
    assert (allied.share_before, allied.share_after) == (0, 2 / 54)
    assert "fewer than 15 posts" in shares.loc[INVENTED["Moshe Bogie Ya'alon"]].reason


def test_a_second_run_writes_the_same_tables(rehearsed):
    root, repository, _, _ = rehearsed
    before = {name: (repository / name).read_bytes() for name in MAIN_RUN_TABLES}
    again = command(root, "main-run")
    assert again.returncode == 0, again.stdout + again.stderr
    assert {name: (repository / name).read_bytes() for name in before} == before


def test_an_error_after_the_scoring_loses_no_scores(tmp_path):
    repository = make_rehearsal(tmp_path, POSTS, broken="\n\ndef _shuffled_changes(*_):\n    raise RuntimeError('the power went')\n")
    broken = command(tmp_path, "main-run", "--workers", "2")
    assert broken.returncode != 0 and "the power went" in broken.stderr
    assert set(tables(repository)) == {"cross_posts", "scores", "changes", "shuffled_level"}


def test_the_limit_is_that_of_the_same_case_or_else_of_the_nearest_one_tried():
    """The joint lists' own numbers."""
    cases = [(25, 35, 6), (18, 7, 6), (21, 7, 3), (25, 7, 2), (22, 11, 16), (23, 11, 12), (25, 11, 8), (24, 11, 8)]
    table = with_limits(pd.DataFrame(cases, columns=["size", "comparison_pairs", "neighbour_pairs"]),
                        pd.read_csv(REPO / "results/first_experiment_limits.csv"))
    assert table.detection_limit.fillna(0).tolist() == [0.16, 0.17, 0.16, 0.15, 0.16, 0.16, 0.16, 0]
    assert table.limit_neighbour_pairs.fillna(0).tolist() == [6, 6, 3, 3, 16, 8, 8, 0]
    assert table.limit_is_for.tolist() == ["this case"] * 3 + ["nearest case tried", "this case", "nearest case tried",
                                                               "this case", "no case tried at this size"]


def test_the_limit_is_that_of_the_trials_on_both_spans():
    tried = pd.DataFrame({"span": ["2019-04-08", "2019-09-13", "both"], "size": 21, "comparison_pairs": 7, "neighbour_pairs": 3,
                          "detection_limit": [0.14, 0.17, 0.16], "false_alarm_rate": [0.3, 0.1, 0.2]})
    table = with_limits(pd.DataFrame({"size": [21], "comparison_pairs": [7], "neighbour_pairs": [3]}), tried)
    assert (table.detection_limit.item(), table.false_alarm_rate.item()) == (0.16, 0.2)
