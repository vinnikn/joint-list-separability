"""The check added after the results were known: nothing is left where a hashtag stood."""
import pandas as pd
import pytest

from joint_lists.masking import without_hashtag_markers
from joint_lists.preparation import prepare


@pytest.mark.parametrize("masked, left", [
    ("we go on [hashtag]", "we go on"),
    ("we [hashtag] go on", "we go on"),
    ("we go on \u200f\u2067\u202b[hashtag]\u202c\u2069", "we go on"),
    ("[hashtag] [hashtag] we go on!", "we go on!"),
    ("\u200fwe go on with [party]", "\u200fwe go on with [party]"),
])
def test_the_marker_goes_with_the_direction_marks_that_touch_it_and_nothing_else_changes(masked, left):
    assert without_hashtag_markers(masked) == left


def test_no_post_is_dropped_and_only_posts_with_a_hashtag_change():
    posts = pd.DataFrame({"post_id": ["1", "2", "3"], "page": ["A", "A", "B"],
                          "time": pd.to_datetime(["2030-01-01", "2030-01-02", "2030-01-03"]),
                          "text": ["one two three four #tag", "one two three four five", "see www.example.org one two @name #tag #other"],
                          "media": "Photo"})
    kept, removed = (prepare(posts, min_words=5, cross_post_threshold=None, branding=[], hashtag_marker=marker)
                     for marker in (True, False))
    assert kept.posts.text.tolist() == ["one two three four [hashtag]", "one two three four five", "see [link] one two [mention] [hashtag] [hashtag]"]
    assert removed.posts.text.tolist() == ["one two three four", "one two three four five", "see [link] one two [mention]"]
    assert removed.posts.post_id.tolist() == kept.posts.post_id.tolist() and removed.counts.equals(kept.counts)
    assert kept.posts.attrs["prepared"]["hashtag_marker"] and not removed.posts.attrs["prepared"]["hashtag_marker"]
