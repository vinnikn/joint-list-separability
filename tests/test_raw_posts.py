def test_the_raw_posts_are_the_ones_the_study_started_from(raw_posts):
    assert len(raw_posts) == 13_570
    assert raw_posts.page.nunique() == 26
    assert raw_posts.post_id.is_unique
