"""The checks after the main run, from end to end in a rehearsal: invented posts, invented names, a repository of its own."""
from functools import cache

import numpy as np
import pandas as pd
import pytest

from joint_lists.one_change import beside_main_run, check_tables
from joint_lists.paths import REPO
from joint_lists.settings import load_settings
from joint_lists.study import run_study
from rehearsal import INVENTED, command, make_rehearsal, written
from small_study import small_settings
from synthetic import vocabulary, word_vectors, write_posts
from test_main_run import MAIN_RUN_TABLES, PAGES
from test_plan import PLAN

POSTS = written(PAGES, [("2019-01-25", "2019-02-21", 30), ("2019-02-21", "2019-04-07", 33)])
CHECKS = load_settings(REPO / "settings.toml").one_change
SETTINGS_CHANGED = {"unmasked text": ("mask_branding", "True", "False"), "30-day windows": ("window_days", "45", "30"),
                    "week around the formation date left out": ("days_left_out", "0", "7"),
                    "folds blocked by week": ("fold_blocks", "post", "week"), "cross-posts kept": ("remove_cross_posts", "True", "False"),
                    "DictaBERT": ("language_model", "onlplab/alephbert-base 1745fb3", "dicta-il/dictabert 8884c6d"),
                    "hashtag markers removed": ("hashtag_marker", "True", "False")}
TABLES = {"pairs": ".csv", "scores": ".csv.gz", "changes": ".csv", "shuffled_level": ".csv", "reading": ".csv"}
MARKS = ["check", "setting", "main_run_value", "check_value"]


def table(repository, check, name) -> pd.DataFrame:
    return pd.read_csv(repository / f"results/{check_tables(check)}{name}{TABLES[name]}")


@pytest.fixture(scope="module")
def rehearsed(tmp_path_factory):
    """A main run and every check after it, in the order of the settings file."""
    root = tmp_path_factory.mktemp("rehearsal")
    repository = make_rehearsal(root, POSTS)
    too_early = command(root, "one-change", "DictaBERT")
    main = command(root, "main-run", "--workers", "2")
    assert main.returncode == 0, main.stdout + main.stderr
    before = {name: (repository / name).read_bytes() for name in MAIN_RUN_TABLES}
    for check in CHECKS:
        done = command(root, "one-change", check, "--workers", "2")
        assert done.returncode == 0, done.stdout + done.stderr
    return root, repository, before, too_early


def test_a_check_waits_for_the_main_run_and_leaves_its_tables_as_they_are(rehearsed):
    _, repository, before, too_early = rehearsed
    assert too_early.returncode != 0 and "comes after the main run" in too_early.stderr
    assert {name: (repository / name).read_bytes() for name in before} == before


@pytest.mark.parametrize("check", CHECKS)
def test_every_row_says_which_one_setting_differs(rehearsed, check):
    repository = rehearsed[1]
    beside = pd.read_csv(repository / "results/one_change_beside_main_run.csv", keep_default_na=False)
    for found in (*(table(repository, check, name) for name in TABLES), beside[beside.check == check]):
        assert len(found) and found[MARKS].astype(str).drop_duplicates().values.tolist() == [[check, *SETTINGS_CHANGED[check]]]


@pytest.mark.parametrize("check", CHECKS)
def test_the_shuffled_changes_are_left_out_and_their_columns_empty(rehearsed, check):
    repository = rehearsed[1]
    reading = table(repository, check, "reading")
    assert reading[["shuffles", "share_shuffled_below"]].isna().all(axis=None) and reading.verdict.notna().all()
    assert not list((repository / "results").glob(f"{check_tables(check)}*shuffled_changes*"))


def test_checks_that_change_no_date_or_count_give_the_same_pairs_as_the_main_run_and_each_gives_other_scores(rehearsed):
    repository = rehearsed[1]
    main_pairs, main_scores = (pd.read_csv(repository / f"results/main_run_{name}") for name in ("cross_posts.csv", "scores.csv.gz"))
    counted = ["case", "pair", "before_start", "before_end", "after_start", "after_end", "a_before", "b_before", "a_after", "b_after", "size", "testable"]
    same = [check for check in CHECKS if table(repository, check, "pairs")[counted].equals(main_pairs[counted])]
    assert same == ["unmasked text", "folds blocked by week", "DictaBERT", "hashtag markers removed"]
    keys = ["pair", "window", "level", "sample"]
    main = main_scores.set_index(keys).accuracy
    levels = {check: main.index[(table(repository, check, "scores").set_index(keys).accuracy.reindex(main.index) != main)]
              .get_level_values("level").unique().tolist() for check in CHECKS}
    assert levels["DictaBERT"] == []  # the rehearsal's stand-in is the same for both models
    assert all(levels[check] for check in CHECKS if check not in ("DictaBERT", "unmasked text", "hashtag markers removed"))  # no invented post has a hashtag


def test_the_windows_and_folds_of_each_check(rehearsed):
    repository = rehearsed[1]
    pair = f"{INVENTED['Benny Gantz']} - {INVENTED['Yair Lapid']}"
    windows = {check: table(repository, check, "pairs").query("pair == @pair").iloc[0][
        ["before_start", "before_end", "after_start", "after_end"]].tolist() for check in CHECKS}
    main = ["2019-01-25", "2019-02-21", "2019-02-21", "2019-04-07"]
    assert windows.pop("30-day windows") == ["2019-01-25", "2019-02-21", "2019-02-21", "2019-03-23"]
    assert windows.pop("week around the formation date left out") == ["2019-01-25", "2019-02-14", "2019-02-28", "2019-04-07"]
    assert all(dates == main for dates in windows.values())
    kept = table(repository, "cross-posts kept", "pairs").query("pair == @pair").iloc[0]
    assert (kept.a_after, kept.b_after) == (33, 33)  # one post each is a copy of the other's
    assert "folds" in table(repository, "folds blocked by week", "scores") and "folds" not in table(repository, "DictaBERT", "scores")


def test_the_table_beside_the_main_run_has_both_results(rehearsed):
    repository = rehearsed[1]
    beside = pd.read_csv(repository / "results/one_change_beside_main_run.csv", keep_default_na=False).set_index("check")
    assert beside.index.tolist() == list(CHECKS)  # one testable allied pair
    main = pd.read_csv(repository / "results/main_run_reading.csv").set_index("level")
    for check, row in beside.iterrows():
        reading = table(repository, check, "reading").set_index("level")
        for level in ("baseline", "proposed"):
            assert float(row[f"main_run_change_{level}"]) == main.change[level]
            assert float(row[f"change_{level}"]) == reading.change[level]
        assert row.main_run_verdict.startswith(main.verdict.iloc[0]) and row.verdict.startswith(reading.verdict.iloc[0])
    assert beside.loc["DictaBERT", "differences"] == ""
    assert "posts sampled instead of 25" in beside.loc["30-day windows", "differences"]


def test_a_check_made_again_writes_the_same_tables_and_keeps_its_place_in_the_shared_one(rehearsed):
    root, repository, *_ = rehearsed
    results = {path: path.read_bytes() for path in (repository / "results").iterdir()}
    again = command(root, "one-change", "unmasked text")
    assert again.returncode == 0, again.stdout + again.stderr
    assert {path: path.read_bytes() for path in (repository / "results").iterdir()} == results
    unknown = command(root, "one-change", "unmasked")
    assert unknown.returncode != 0 and "unmasked text; 30-day windows" in unknown.stderr


def forest(cells, settings, plan=PLAN):
    """A study of the invented plan with so many posts of each politician before and after 20 May 2019."""
    everyone = vocabulary(0, 200)
    posts = pd.concat([write_posts(page, everyone + vocabulary(i, 60), start, end, n)
                       for i, (page, of_page) in enumerate(cells.items(), 1)
                       for (start, end), n in zip((("2019-04-05", "2019-05-20"), ("2019-05-20", "2019-07-04")), of_page)], ignore_index=True)
    return run_study(posts, plan, settings, word_vectors, shuffle=False)


CELLS = {"Ada": (30, 30), "Avi": (30, 30), "Eli": (30, 30), "Rina": (30, 30), "Ron": (18, 30), "Lea": (30, 30)}
MAIN = cache(lambda: forest(CELLS, small_settings(samples=2)))


def beside(cells, settings=None, main_cells=CELLS) -> pd.DataFrame:
    main = MAIN() if main_cells is CELLS else forest(main_cells, small_settings(samples=2))
    settings = settings or small_settings(samples=2)
    return beside_main_run(forest(cells, settings), settings, main.pairs, main.changes, main.reading).set_index("pair")


def test_a_pair_of_the_main_run_that_is_no_longer_testable_keeps_its_row_with_the_reason():
    found = beside(CELLS | {"Ada": (14, 30)})
    assert found.index.tolist() == ["Ada - Eli", "Avi - Eli"]
    row = found.loc["Ada - Eli"]
    assert (row.main_run_testable, row.testable, row.verdict) == (True, False, "not testable")
    assert row.differences == "not testable: fewer than 15 posts: Ada before (14)"
    assert row.main_run_size == 20 and pd.isna(row["size"]) and pd.isna(row.comparison_pairs) and np.isnan(row.change_baseline)
    assert found.loc["Avi - Eli"].differences == "1 neighbour pair lost, with fewer than 20 posts in a cell"  # Ada's


def test_another_size_and_the_reference_pairs_it_brings_or_costs_are_named():
    smaller = beside(CELLS | {"Ada": (17, 30)}).loc["Ada - Eli"]
    assert (smaller.main_run_size, smaller["size"]) == (20, 17)
    assert (smaller.main_run_comparison_pairs, smaller.comparison_pairs, smaller.main_run_neighbour_pairs, smaller.neighbour_pairs) == (1, 2, 3, 6)
    assert smaller.differences == ("17 posts sampled instead of 20: Ada has 17 before; 1 comparison pair gained, with 17 posts in every cell; "
                                   "3 neighbour pairs gained, with 17 posts in every cell")
    fewer = beside(CELLS | {"Lea": (30, 19)}).loc["Ada - Eli"]
    assert (fewer["size"], fewer.comparison_pairs) == (20, 0)
    assert fewer.verdict == "no clear change"
    assert fewer.differences == "1 comparison pair lost, with fewer than 20 posts in a cell"


def test_a_pair_that_only_a_check_can_test_has_a_row_too():
    row = beside(CELLS, main_cells=CELLS | {"Avi": (30, 9)}).loc["Avi - Eli"]
    assert (row.main_run_testable, row.testable, row.main_run_verdict) == (False, True, "not testable")
    assert row.differences == "not testable in the main run: fewer than 15 posts: Avi after (9)"


def test_a_clear_change_is_told_with_its_direction():
    """Ada and Eli have words of their own before the date and write with the same ones after it. Nobody else changes."""
    settings, dates = small_settings(samples=2), (("2019-04-05", "2019-05-20"), ("2019-05-20", "2019-07-04"))
    posts = pd.concat([write_posts(page, vocabulary(0 if after and page in ("Ada", "Eli") else i), *dates[after], 30)
                       for i, page in enumerate(CELLS, 1) for after in (0, 1)], ignore_index=True)
    check, main = run_study(posts, PLAN, settings, word_vectors, shuffle=False), MAIN()
    row = beside_main_run(check, settings, main.pairs, main.changes, main.reading).set_index("pair").loc["Ada - Eli"]
    assert (row.main_run_verdict, row.verdict) == ("no clear change", "clear change towards convergence")


def test_samples_that_weeks_do_not_split_into_five_are_counted_and_a_pair_without_any_keeps_its_row():
    weekly = small_settings(samples=2, fold_blocks="week")
    posts_in_a_few_days = forest_in_days(weekly, "2019-05-20", "2019-05-25")
    main = MAIN()
    found = beside_main_run(posts_in_a_few_days, weekly, main.pairs, main.changes, main.reading).set_index("pair").loc["Ada - Eli"]
    assert (found.testable, found.verdict) == (True, "not scored") and np.isnan(found.change_baseline)
    assert "2 of 2 samples after could not be split" in found.differences
    assert "1 comparison pair lost, whose weeks could not be split" in found.differences
    three_weeks = forest_in_days(weekly, "2019-05-26", "2019-06-16")
    found = beside_main_run(three_weeks, weekly, main.pairs, main.changes, main.reading).set_index("pair").loc["Ada - Eli"]
    assert found.differences == "2 of 2 samples after in fewer than 5 folds"


def forest_in_days(settings, start, end):
    """The same posts before the date, and all posts after it dated from `start` up to `end`."""
    words = vocabulary(0, 200)
    posts = pd.concat([write_posts(page, words, *dates, n) for page, of_page in CELLS.items()
                       for dates, n in zip((("2019-04-05", "2019-05-20"), (start, end)), of_page)], ignore_index=True)
    return run_study(posts, PLAN, settings, word_vectors, shuffle=False)
