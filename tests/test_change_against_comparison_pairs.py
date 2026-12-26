"""Changes across a formation date, read against comparison pairs, through the entry that runs the study."""
import pandas as pd

from joint_lists.plan import JointList, StudyPlan
from joint_lists.study import run_study
from small_study import small_settings
from synthetic import vocabulary, word_vectors, write_posts

BEFORE, AFTER = ("2019-01-07", "2019-02-21"), ("2019-02-21", "2019-04-07")

# The shape of the study's own plan with invented politicians: a list formed in the first wave, whose politicians
# split up and form it again in the second, among lists that run unchanged. Gil's page starts inside a before window.
UNCHANGED = {"River": ("Rina",), "Lake": ("Lea", "Liav"), "Sea": ("Sami",), "Hill": ("Hila",)}
PLAN = StudyPlan(
    joint_lists=(JointList("Forest", "2019-02-21", 1, {"Oak": ("Ada", "Gil"), "Elm": ("Eli",)}),
                 JointList("Forest re-formed", "2019-07-29", 2, {"Oak": ("Ada",), "Elm": ("Eli",)}, re_alliance=True)),
    unchanged_lists={1: UNCHANGED, 2: UNCHANGED},
    sides={wave: {"Forest": "Blum", "Forest re-formed": "Blum", "River": "Blum", "Lake": "Katz", "Sea": "Katz",
                  "Hill": None} for wave in (1, 2)},
    page_starts={"Gil": "2019-01-25"},
)


def study(*posts, workers=1, **changes):
    return run_study(pd.concat(posts, ignore_index=True), PLAN, small_settings(**changes), word_vectors, workers=workers)


def unchanged(n=40, windows=(BEFORE, AFTER)):
    """Everyone on an unchanged list, each with a vocabulary of their own that does not change."""
    pages = [page for members in UNCHANGED.values() for page in members]
    return [write_posts(page, vocabulary(100 + i), *window, n) for i, page in enumerate(pages) for window in windows]


def allied(done, pair="Ada - Eli"):
    """The allied pair's row for the first list."""
    return done.pairs[(done.pairs.case == f"Forest: {pair}") & (done.pairs.kind == "allied")].iloc[0]


def test_a_pair_short_of_posts_in_one_cell_is_reported_with_the_reason_and_not_scored():
    eli = [write_posts("Eli", vocabulary(2), *window, 30) for window in (BEFORE, AFTER)]
    ada = [write_posts("Ada", vocabulary(1), *BEFORE, 14), write_posts("Ada", vocabulary(1), *AFTER, 30)]
    done = study(*ada, *eli, samples=2)
    assert not allied(done).testable
    assert allied(done).reason == "fewer than 15 posts: Ada before (14)"
    assert done.results.empty and done.changes.empty and done.reading.empty

    done = study(write_posts("Ada", vocabulary(1), "2019-01-10", "2019-01-11", 1), *ada, *eli, samples=2)
    assert allied(done).testable
    assert set(done.results.pair) == {"Ada - Eli"}


def test_a_comparison_pair_short_of_the_allied_pairs_size_is_not_scored():
    partners = [write_posts(page, vocabulary(i), *window, 40)
              for i, page in enumerate(("Ada", "Eli")) for window in (BEFORE, AFTER)]
    short = write_posts("Sami", vocabulary(9), *BEFORE, 19), write_posts("Sami", vocabulary(9), *AFTER, 40)
    enough = [write_posts(page, vocabulary(8), *window, 20) for page in ("Hila", "Rina") for window in (BEFORE, AFTER)]
    done = study(*partners, *short, *enough, samples=2)
    comparison = done.pairs[(done.pairs.kind == "comparison") & done.pairs.testable]
    assert set(comparison.pair) == {"Hila - Rina"}
    assert not done.results.pair.str.contains("Sami").any()
    assert set(done.results["size"]) == {20} and set(done.results["sample"]) == {0, 1}


def partners(before, after, n=40):
    """Ada and Eli, each with the vocabulary given for them before and after the date."""
    return [write_posts(page, vocabulary(seeds[i]), *window, n)
            for i, page in enumerate(("Ada", "Eli")) for seeds, window in ((before, BEFORE), (after, AFTER))]


def reading(done, joint_list="Forest"):
    return done.reading[done.reading.joint_list == joint_list].set_index("level")


def test_a_pair_whose_vocabularies_merge_lies_below_the_band_of_comparison_pairs_that_do_not_change():
    read = reading(study(*partners(before=(1, 2), after=(3, 3)), *unchanged(), samples=4))
    assert list(read.index) == ["shuffled", "non_text", "baseline", "proposed"]
    text = read.loc[["baseline", "proposed"]]
    assert text.change.lt(-0.3).all() and text.comparison_low.gt(-0.1).all()
    assert text.comparison_place.eq("below").all()
    assert read.comparison_direction.eq("convergence").all()
    assert read.comparison_pairs.eq(9).all()  # five politicians on four lists, less the pair on one list


def test_a_pair_that_does_not_change_lies_inside_a_band_of_pairs_that_change_both_ways():
    """Rina, Lea and Sami come to share words after the date; Rina, Liav and Hila shared theirs and stop."""
    seeds = {"Rina": (1, 4), "Lea": (2, 4), "Sami": (3, 4), "Liav": (1, 5), "Hila": (1, 6)}
    comparison = [write_posts(page, vocabulary(100 + seed), *window, 40)
                  for page, pair in seeds.items() for seed, window in zip(pair, (BEFORE, AFTER))]
    read = reading(study(*partners(before=(1, 2), after=(1, 2)), *comparison, samples=4)).loc[["baseline", "proposed"]]
    assert read.comparison_low.lt(-0.2).all() and read.comparison_high.gt(0.2).all()
    assert read.comparison_place.eq("inside").all() and read.comparison_direction.eq("none").all()


def test_the_tables_are_the_same_for_any_number_of_workers():
    second_wave = ("2019-06-14", "2019-07-29"), ("2019-07-29", "2019-09-12")
    posts = [*partners(before=(1, 2), after=(3, 3)), *unchanged(), *unchanged(windows=second_wave),
             *(write_posts(page, vocabulary(3), *window, 25) for page in ("Ada", "Eli") for window in second_wave),
             *(write_posts("Gil", vocabulary(5), *window, 60) for window in (BEFORE, AFTER))]
    one, three = (study(*posts, samples=2, shuffles=3, workers=workers) for workers in (1, 3))
    assert one.reading.case.nunique() == 3
    for table in ("results", "pairs", "changes", "shuffled", "reading", "left_out"):
        pd.testing.assert_frame_equal(getattr(one, table), getattr(three, table), check_exact=True)
