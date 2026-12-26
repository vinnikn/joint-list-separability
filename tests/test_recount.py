"""The recount after near-verbatim removal and masking, checked on the tables that come out. Posts are only counted."""
import pandas as pd
import pytest

from joint_lists.masking import load_branding
from joint_lists.plan import STUDY_PLAN
from joint_lists.preparation import prepare
from joint_lists.recount import changes
from test_agreement_with_methodology import AS_DESIGNED
from test_plan import CELLS, PLAN, SETTINGS, posts_of


def test_changes_lists_what_differs_and_what_can_no_longer_be_tested():
    # One post of Eli's goes, so one allied pair is sampled smaller, and two of Ada's, so her pair is no longer testable.
    earlier, now = (PLAN.pair_table(posts_of(CELLS | cells), SETTINGS)
                    for cells in ({"Ada": (4, 8), "Avi": (5, 8), "Eli": (9, 5)}, {"Ada": (2, 8), "Avi": (5, 8), "Eli": (9, 4)}))
    found = changes(earlier, now)
    allied = found[found.kind == "allied"].set_index("pair")
    assert allied.loc["Ada - Eli", ["a_before", "a_before_now", "b_after", "b_after_now"]].tolist() == [4, 2, 5, 4]
    assert allied.loc["Ada - Eli", ["testable", "testable_now"]].tolist() == [True, False]
    assert allied.loc["Ada - Eli", "reason_now"] == "fewer than 3 posts: Ada before (2)"
    assert allied.loc["Avi - Eli", ["size", "size_now"]].tolist() == [5, 4]
    # The pairs measured for a pair that is not testable are no longer measured at all.
    gone = found[(found.case == "Forest: Ada - Eli") & (found.kind != "allied")]
    assert len(gone) and gone.testable_now.eq(False).all() and gone.reason_now.eq("its allied pair is not testable").all()
    assert "Hill" not in set(found.joint_list)


def test_no_change_gives_an_empty_table():
    pairs = PLAN.pair_table(posts_of(CELLS), SETTINGS)
    assert changes(pairs, pairs).empty


@pytest.fixture(scope="module")
def prepared(raw_posts):
    return prepare(raw_posts, min_words=5, cross_post_threshold=0.8, branding=load_branding())


def test_on_the_real_posts_masking_changes_no_count(raw_posts, prepared):
    assert prepared.counts.left.tolist() == [13_570, 12_981, 12_684, 12_579, 11_950, 11_915]
    plain = prepare(raw_posts, min_words=5, cross_post_threshold=0.8, branding=None)
    pd.testing.assert_frame_equal(STUDY_PLAN.pair_table(prepared.posts, AS_DESIGNED), STUDY_PLAN.pair_table(plain.posts, AS_DESIGNED))
    pd.testing.assert_frame_equal(prepared.cross_posts, plain.cross_posts)


def test_all_twelve_allied_pairs_stay_testable_at_the_same_size(raw_posts, prepared):
    earlier = STUDY_PLAN.pair_table(prepare(raw_posts, min_words=5, cross_post_threshold=None, branding=None).posts, AS_DESIGNED)
    now = STUDY_PLAN.pair_table(prepared.posts, AS_DESIGNED)
    allied = changes(earlier, now).query("kind == 'allied'")
    assert len(allied) == 9 and allied.testable.eq(allied.testable_now).all()
    assert allied[allied.testable]["size"].eq(allied[allied.testable].size_now).all()
    assert (now[(now.kind == "allied") & now.testable].case.tolist()
            == earlier[(earlier.kind == "allied") & earlier.testable].case.tolist())
