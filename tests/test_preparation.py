"""Preparation, checked on the posts and the count table that come out."""
import pandas as pd

from joint_lists.preparation import prepare


def table(*rows):
    """Posts from (page, day in January 2019, text)."""
    return pd.DataFrame({
        "post_id": [str(i) for i in range(len(rows))],
        "page": [page for page, _, _ in rows],
        "time": [pd.Timestamp(2019, 1, day) for _, day, _ in rows],
        "text": [text for _, _, text in rows],
        "media": "Photo",
    })


def test_each_step_drops_its_own_posts_and_is_counted():
    prepared = prepare(table(
        ("Dana", 9, "one text that Dana posts twice"),
        ("Dana", 2, "one  text that\nDana posts twice https://example.org/x"),  # the earlier copy
        ("Dana", 3, "https://example.org/only-a-link"),
        ("Dana", 4, ""),
        ("Dana", 5, "a text found on both of the pages"),
        ("Omer", 6, "a text found on both of the pages https://example.org/y"),
        ("Omer", 7, "only four words here"),
        ("Omer", 8, "exactly five words are enough"),
    ), min_words=5, cross_post_threshold=None, branding=None)
    assert prepared.counts.dropped.tolist() == [0, 2, 2, 1, 1]
    assert prepared.counts.left.tolist() == [8, 6, 4, 3, 2]
    assert prepared.posts.post_id.tolist() == ["1", "7"]
    assert prepared.posts.text.tolist() == ["one text that Dana posts twice", "exactly five words are enough"]
    assert prepared.posts.columns.tolist() == ["post_id", "page", "time", "text", "media"]


def test_the_real_posts_give_the_counts_of_the_methodology(raw_posts):
    assert prepare(raw_posts, min_words=5, cross_post_threshold=None, branding=None).counts.left.tolist() == [13_570, 12_981, 12_684, 12_579, 11_950]
