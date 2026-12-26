"""Cross-posts, checked on the prepared posts, the count table and the share that come out. All posts are invented."""
import numpy as np
import pandas as pd
import pytest

from joint_lists.cross_post_shares import cross_post_shares
from joint_lists.preparation import prepare, prepare_as_set
from small_study import OnePair, small_settings
from synthetic import vocabulary, write_posts

THRESHOLD = 0.8
JANUARY = pd.Timestamp("2019-01-01"), pd.Timestamp("2019-02-01")


def table(*rows):
    """Posts from (page, day in January 2019, text)."""
    return pd.DataFrame({
        "post_id": [str(i) for i in range(len(rows))],
        "page": [page for page, _, _ in rows],
        "time": [pd.Timestamp(2019, 1, day) for _, day, _ in rows],
        "text": [text for _, _, text in rows],
        "media": "Photo",
    })


def share(posts, a="Dana", b="Omer", start=JANUARY[0], end=JANUARY[1], threshold=THRESHOLD):
    prepared = prepare(posts, min_words=5, cross_post_threshold=threshold, branding=None)
    return cross_post_shares(posts, prepared, OnePair(20, a, b, start, end), small_settings()).share_before.item()


def test_a_copy_and_a_lightly_edited_copy_are_counted_in_the_share_and_removed():
    own = pd.concat([write_posts("Dana", vocabulary(1), "2019-01-01", "2019-02-01", 8),
                     write_posts("Omer", vocabulary(2), "2019-01-01", "2019-02-01", 8)])
    copied, edited = write_posts("Dana", vocabulary(3), "2019-01-01", "2019-02-01", 2, seed=1).text
    shared = table(("Dana", 3, copied), ("Omer", 4, copied), ("Dana", 5, edited), ("Omer", 6, edited + "!"))
    posts = pd.concat([own, shared], ignore_index=True)

    prepared = prepare(posts, min_words=5, cross_post_threshold=THRESHOLD, branding=None)
    assert share(posts) == 4 / 20
    assert set(prepared.posts.post_id) == set(own.post_id)
    assert prepared.counts.set_index("step").dropped[["text on more than one page", "near-verbatim on another page"]].tolist() == [2, 2]


def test_cross_posts_kept_changes_nothing_but_the_removal_of_cross_posts():
    copied, edited = "today we are all going out to vote together", "nothing like any of the others at all"
    posts = table(("Dana", 3, copied), ("Omer", 4, copied), ("Dana", 5, edited), ("Omer", 6, edited + "!"),
                  ("Dana", 7, copied), ("Omer", 8, "only four words here"), ("Omer", 9, ""), ("Rina", 9, "#vote for all of us today"))
    settings = small_settings(remove_cross_posts=False)
    prepared = prepare_as_set(posts, settings)
    assert prepared.posts.post_id.tolist() == ["0", "1", "2", "3", "7"]  # the repeat on one page is still dropped
    assert prepared.posts.text.iloc[-1] == "[hashtag] for all of us today"
    assert prepared.counts.step.tolist() == ["raw posts", "no text", "repeat copy on one page", "under 5 words"]
    assert prepared.counts.dropped.tolist() == [0, 1, 1, 1]
    removed = prepare_as_set(posts, small_settings())
    assert removed.posts.post_id.tolist() == ["7"]
    pd.testing.assert_frame_equal(prepared.cross_posts, removed.cross_posts)


def test_a_near_copy_of_a_post_that_an_earlier_step_drops_is_removed_too():
    posts = table(("Dana", 3, "today we are all going out to vote together"), ("Omer", 4, "today we are all going out to vote together"),
                  ("Rina", 5, "today we are all going out to vote together!"), ("Rina", 6, "nothing like any of the others at all"))
    assert prepare(posts, min_words=5, cross_post_threshold=THRESHOLD, branding=None).posts.post_id.tolist() == ["3"]


def test_near_copies_on_one_page_are_not_cross_posts():
    posts = table(("Dana", 3, "today we are all going out to vote together"), ("Dana", 4, "today we are all going out to vote together!"),
                  ("Omer", 5, "nothing like any of the others at all"))
    prepared = prepare(posts, min_words=5, cross_post_threshold=THRESHOLD, branding=None)
    assert len(prepared.posts) == 3
    assert prepared.cross_posts.empty


def test_an_overlap_exactly_at_the_threshold_is_enough():
    # "abcdefgh" has four five-grams, all of them among the five of "abcdefghi": 4 / 5.
    posts = table(("Dana", 3, "abcdefgh"), ("Omer", 4, "abcdefghi"))
    assert share(posts, threshold=0.8) == 1
    assert share(posts, threshold=0.81) == 0


def test_overlap_is_of_sets_so_a_repeated_text_adds_only_what_is_new():
    # "abcabcabc" has the five-grams abcab, bcabc, cabca, abcab, bcabc: three different ones, as "abcabca" has.
    assert share(table(("Dana", 3, "abcabcabc"), ("Omer", 4, "abcabca")), threshold=1) == 1


def test_a_text_too_short_for_a_five_gram_matches_only_an_identical_one():
    assert share(table(("Dana", 3, "vote"), ("Omer", 4, "vote"))) == 1
    assert share(table(("Dana", 3, "vote"), ("Omer", 4, "Vote"))) == 0


def test_the_share_is_of_all_posts_in_the_dates_and_only_of_copies_between_the_two_pages():
    copy = "today we are all going out to vote together"
    posts = table(
        ("Dana", 1, copy), ("Dana", 2, copy),  # a repeat copy counts as the post it is
        ("Dana", 3, ""), ("Omer", 3, "https://example.org/only-a-link"),  # no text: counted, never a cross-post
        ("Dana", 4, "a text that Dana shares with Rina alone"), ("Rina", 4, "a text that Dana shares with Rina alone"),
        ("Omer", 10, copy + "!"), ("Omer", 11, "nothing like any of the others at all"),
    )
    tenth = pd.Timestamp("2019-01-10")
    assert share(posts, end=tenth) == 2 / 5
    assert share(posts, start=tenth) == 1 / 2
    assert share(posts, "Dana", "Rina") == 2 / 5
    assert share(posts, "Omer", "Rina") == 0
    assert np.isnan(share(posts, start=pd.Timestamp("2019-01-20")))


@pytest.mark.parametrize("threshold", [0.5, 0.8])
def test_the_matches_are_those_of_comparing_every_two_texts_directly(threshold):
    rng = np.random.default_rng(5)
    originals = write_posts("Dana", vocabulary(4, words=30), "2019-01-01", "2019-02-01", 700, length=(1, 25)).text
    edited = ["".join(letter for letter in text if rng.random() > rate)
              for text, rate in zip(originals, rng.uniform(0, 0.12, len(originals)))]
    posts = table(*[("Dana", 3, text) for text in originals], *[("Omer", 4, text) for text in edited])

    def grams(text):
        return {text[at:at + 5] for at in range(len(text) - 4)}

    texts = [(grams(text), text) for text in (" ".join(text.split()) for text in posts.text)]
    expected = {(str(i), str(700 + j)) for i, (one, text) in enumerate(texts[:700]) for j, (other, copy) in enumerate(texts[700:])
                if text and (text == copy or one and other and len(one & other) / len(one | other) >= threshold)}
    found = prepare(posts, min_words=5, cross_post_threshold=threshold, branding=None).cross_posts
    pairs = set(zip(found.post_id, found.other_post_id))
    assert 100 < len(expected) < 1400
    assert pairs == expected | {(b, a) for a, b in expected}
