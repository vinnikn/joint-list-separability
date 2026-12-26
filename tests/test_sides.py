"""The side table, checked against the recommendations recorded in checks/pm_recommendations.md."""
from joint_lists.sides import load_sides

RECORDED = {  # the lists the study's politicians ran on
    "April 2019": {
        "Netanyahu": {"Likud", "Shas", "Kulanu", "Yisrael Beiteinu", "New Right", "Union of Right-Wing Parties"},
        "Gantz": {"Blue and White", "Labor", "Meretz"},
        None: {"Zehut", "Gesher", "Hadash-Ta'al"}},
    "September 2019": {
        "Netanyahu": {"Likud", "Shas", "Yamina"},
        "Gantz": {"Blue and White", "Labor-Gesher", "Democratic Camp", "Joint List"},
        None: {"Yisrael Beiteinu"}},
    "March 2020": {
        "Netanyahu": {"Likud", "Shas", "Yamina"},
        "Gantz": {"Blue and White", "Labor-Gesher-Meretz", "Yisrael Beiteinu", "Joint List"},
        None: set()},
}


def test_each_list_has_the_side_it_recommended():
    sides = load_sides()
    assert set(sides) == set(RECORDED)
    for election, by_side in RECORDED.items():
        for side, lists in by_side.items():
            assert {name: sides[election][name] for name in lists} == dict.fromkeys(lists, side)


def test_a_list_not_recorded_is_absent_and_not_a_list_with_no_side():
    assert "Otzma Yehudit" not in load_sides()["September 2019"]
