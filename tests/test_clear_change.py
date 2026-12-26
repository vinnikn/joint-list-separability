"""The verdict, the shuffle and the bands without one politician, through the entry that runs the study."""
import pandas as pd
import pytest

from joint_lists.plan import JointList, StudyPlan
from joint_lists.study import run_study
from small_study import small_settings
from synthetic import vocabulary, word_vectors, write_posts

WINDOWS = ("2019-01-07", "2019-02-21"), ("2019-02-21", "2019-04-07")
CLASSIFIERS = ["baseline", "proposed"]

# Ada and Eli join. Rina and Ruth run on a list on their side, so each makes a neighbour pair with both, and Hila on a
# list of the other side, so she makes a comparison pair with Rina and one with Ruth.
PLAN = StudyPlan(
    joint_lists=(JointList("Forest", "2019-02-21", 1, {"Oak": ("Ada",), "Elm": ("Eli",)}),),
    unchanged_lists={1: {"River": ("Rina", "Ruth"), "Hill": ("Hila",)}},
    sides={1: {"Forest": "Blum", "River": "Blum", "Hill": "Katz"}},
)
SHARED = vocabulary(50)
ALMOST_SHARED = SHARED + vocabulary(51, 12)


def study(after, posts=(20, 60), **changes):
    """Everyone has a vocabulary of their own before the date, and keeps it unless `after` gives another."""
    own = {page: vocabulary(i) for i, page in enumerate(("Ada", "Eli", "Rina", "Ruth", "Hila"))}
    table = pd.concat([write_posts(page, words, *window, n) for vocabularies in [(own, own | after)]
                       for page in own for words, window, n in zip((v[page] for v in vocabularies), WINDOWS, posts)])
    return run_study(table, PLAN, small_settings(**{"samples": 3} | changes), word_vectors)


@pytest.fixture(scope="module")
def converged():
    """Ada and Eli come to share a vocabulary, and nobody else does."""
    return study({"Ada": SHARED, "Eli": SHARED}, shuffles=12)


def on_classifiers(done):
    return done.reading.set_index("level").loc[CLASSIFIERS]


def test_partners_who_converge_while_no_other_pair_changes_get_a_clear_change(converged):
    read = converged.reading
    assert read.verdict.eq("clear change").all() and read.direction.eq("convergence").all()
    assert read.neighbour_pairs.eq(4).all() and read.comparison_pairs.eq(2).all()


def test_partners_who_converge_as_much_as_their_neighbour_pairs_get_no_clear_change():
    """Rina takes up the shared vocabulary too, so Ada comes as close to her as to Eli, or closer."""
    read = on_classifiers(study({"Ada": SHARED, "Rina": SHARED, "Eli": ALMOST_SHARED}))
    assert read.change.lt(-0.05).all()
    assert read.comparison_direction.eq("convergence").all()
    assert read.neighbour_place.eq("inside").all()
    assert read.verdict.eq("no clear change").all()


def test_a_convergence_lies_below_the_changes_that_shuffled_dates_give(converged):
    read = converged.reading.set_index("level")
    assert read.shuffles.to_dict() == {"shuffled": 0, "non_text": 0, "baseline": 12, "proposed": 12}
    assert read.share_shuffled_below[CLASSIFIERS].eq(0).all()


def test_only_allied_pairs_are_shuffled_and_only_on_the_two_classifiers(converged):
    assert set(converged.shuffled.case) == {"Forest: Ada - Eli"} and set(converged.shuffled.level) == set(CLASSIFIERS)
    assert converged.shuffled.groupby("level").shuffle.apply(list).map(sorted).tolist() == [list(range(12))] * 2


def test_dates_are_shuffled_within_a_politician_so_partners_who_never_change_stay_apart():
    """Had posts passed from one politician to the other, the shuffled windows would score lower and unevenly."""
    done = study({}, shuffles=5)
    assert done.shuffled.change.abs().max() < 0.1


def test_the_number_of_samples_per_shuffle_is_read_from_the_settings(converged):
    """One sample is 40 posts told apart or not, so the change of one is a multiple of 1/40 and a mean over four is not."""
    more = study({"Ada": SHARED, "Eli": SHARED}, shuffles=12, shuffle_samples=4)
    whole = [(done.shuffled.change * 40).round(6) % 1 == 0 for done in (converged, more)]
    assert whole[0].all() and not whole[1].all()
    pd.testing.assert_frame_equal(more.results, converged.results)


def test_the_study_gives_the_comparison_band_without_each_politician(converged):
    table = converged.left_out[converged.left_out.level == "baseline"].set_index("left_out")
    assert table.pairs.to_dict() == {"Hila": 0, "Rina": 1, "Ruth": 1}
    assert table.verdict_changes.to_dict() == {"Hila": True, "Rina": False, "Ruth": False}
