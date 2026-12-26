"""Commenter overlap, checked on the tables that come out of invented comment files and an invented pair table."""
import csv
from pathlib import Path

import pandas as pd
import pytest

from joint_lists.commenter_overlap import commenter_overlap, pairs_of_the_main_run
from joint_lists.raw_comments import comment_files, load_comments

BEFORE, AFTER = "Jan 5, 2020 @ 10:00:00.000", "Feb 5, 2020 @ 10:00:00.000"
HEADER = ["Date", "PageName", "Post_ID", "Comment_ID", "Publisher_ID", "Publisher", "Data", "Contain"]
LIST = "Labor-Gesher-Meretz"


def people(first, last):
    """Accounts number `first` up to but not including `last`, as identifiers that are easy to find in a file."""
    return [f"77700{number:05d}" for number in range(first, last)]


def write(folder, name, rows, start=0):
    """A comment file. A row is (date, page, account)."""
    path = Path(folder) / "comments" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as file:
        out = csv.writer(file)
        out.writerow(HEADER)
        out.writerows([date, page, "1", str(880_000_000 + start + number), account, f"Name of {account}", "Some words, said", "text"]
                      for number, (date, page, account) in enumerate(rows))
    return folder


def pair(a, b, kind="allied", testable=True, case=None, joint_list=LIST):
    return {"case": case or f"{joint_list}: {a} - {b}", "pair": f"{a} - {b}", "kind": kind, "joint_list": joint_list,
            "re_alliance": False, "a": a, "b": b, "same_side": True, "testable": testable,
            "before_start": pd.Timestamp("2020-01-01"), "before_end": pd.Timestamp("2020-02-01"),
            "after_start": pd.Timestamp("2020-02-01"), "after_end": pd.Timestamp("2020-03-01")}


def run(folder, pairs, hyperactive_share=0.01):
    return commenter_overlap(load_comments(folder), pd.DataFrame(pairs), hyperactive_share=hyperactive_share,
                             band=(0.1, 0.9), percentile_method="linear")


def comments_on(page, date, accounts, times=1):
    return [(date, page, account) for account in accounts for _ in range(times)]


def test_overlap_is_the_share_of_either_pages_commenters_who_comment_on_both(tmp_path):
    # Before: 100 on Ada's page, 60 on Eli's, 40 of them on both, so 40 of 120. After: 50 and 50, all the same people.
    write(tmp_path, "comments_2020_01.csv", comments_on("Ada", BEFORE, people(0, 100), times=2)
          + comments_on("Eli", BEFORE, people(60, 120)))
    write(tmp_path, "comments_2020_02.csv", comments_on("Ada", AFTER, people(0, 50)) + comments_on("Eli", AFTER, people(0, 50)), 500)
    row = run(tmp_path, [pair("Ada", "Eli")]).pairs.query("version == 'all accounts'").iloc[0]
    assert row[["comments_a_before", "comments_b_before", "commenters_a_before", "commenters_b_before"]].tolist() == [200, 60, 100, 60]
    assert (row.shared_before, row.shared_after) == (40, 50)
    assert (row.overlap_before, row.overlap_after, row.change) == (0.333, 1.0, 0.667)
    assert (row.largest_before, row.largest_after) == (0.6, 1.0)


def test_a_comment_counts_by_its_own_date_and_a_windows_end_is_outside_it(tmp_path):
    ada = [("Jan 1, 2020 @ 00:00:00.000", "Ada", who) for who in people(0, 40)]
    ada += [("Feb 1, 2020 @ 00:00:00.000", "Ada", who) for who in people(40, 60)]
    ada += [("Dec 31, 2019 @ 23:59:59.000", "Ada", who) for who in people(60, 90)] + [("Mar 1, 2020 @ 00:00:00.000", "Ada", who) for who in people(60, 90)]
    write(tmp_path, "comments_2020_01.csv", ada)
    row = run(tmp_path, [pair("Ada", "Eli")]).pairs.iloc[0]
    assert (row.commenters_a_before, row.commenters_a_after) == (40, 20)
    assert row.overlap_before == 0 and row.largest_before == 0


def test_comments_without_an_account_are_counted_and_belong_to_nobody(tmp_path):
    nobody = [(BEFORE, page, account) for page in ("Ada", "Eli") for account in ["", " "] * 10]
    write(tmp_path, "comments_2020_01.csv", nobody + comments_on("Ada", BEFORE, people(0, 30)) + comments_on("Eli", BEFORE, people(20, 50)))
    found = run(tmp_path, [pair("Ada", "Eli")])
    row = found.pairs.iloc[0]
    assert (row.comments_a_before, row.commenters_a_before, row.shared_before, row.overlap_before) == (30, 30, 10, 0.2)
    assert found.accounts.set_index("period").loc["whole collection", ["comments", "without_account", "accounts"]].tolist() == [100, 40, 50]


def test_the_most_active_one_percent_of_all_accounts_is_left_out_everywhere(tmp_path):
    # 2,000 accounts. Twenty of them write five comments each on a third page, outside every window, and one on each page
    # inside. By their comments inside the windows alone they would not stand out.
    busy = people(0, 20)
    write(tmp_path, "comments_2020_01.csv", comments_on("Ada", BEFORE, busy + people(20, 100)) + comments_on("Eli", BEFORE, busy + people(100, 180)))
    write(tmp_path, "comments_2020_03.csv", comments_on("Gad", "Mar 9, 2020 @ 10:00:00.000", busy, times=5)
          + comments_on("Gad", "Mar 9, 2020 @ 10:00:00.000", people(180, 2000)), 5000)
    found = run(tmp_path, [pair("Ada", "Eli")])
    everyone, without = (found.pairs.set_index("version").loc[name] for name in ("all accounts", "without hyperactive"))
    assert (everyone.shared_before, everyone.overlap_before) == (20, 0.111)
    assert (without.shared_before, without.commenters_a_before, without.overlap_before) == (0, 80, 0.0)
    whole = found.accounts.set_index("period").loc["whole collection"]
    assert (whole.accounts, whole.hyperactive_accounts, whole.hyperactive_comments, whole.hyperactive_from) == (2000, 20, 140, 2)


def test_accounts_equally_active_are_treated_alike(tmp_path):
    """One percent of 1,000 is ten, but fifteen share the tenth place, so only the five above them go."""
    rows = comments_on("Ada", BEFORE, people(0, 5), times=9) + comments_on("Ada", BEFORE, people(5, 20), times=4)
    write(tmp_path, "comments_2020_01.csv", rows + comments_on("Ada", BEFORE, people(20, 1000)))
    found = run(tmp_path, [pair("Ada", "Eli")])
    whole = found.accounts.set_index("period").loc["whole collection"]
    assert whole.hyperactive_from == 5 and whole.hyperactive_comments == 50  # 45, rounded
    assert found.pairs.set_index("version").loc["without hyperactive", "commenters_a_before"] == 1000  # 995, rounded


def a_case(case, change_of):
    """Comments and pairs in which each pair (two pages of its own) goes from an overlap of 0 to about change_of[pair]."""
    rows, pairs, first = [], [], 0
    for number, (kind, share) in enumerate(change_of):
        a, b, shared = f"{case} A{number}", f"{case} B{number}", round(share * 100)
        rows += comments_on(a, BEFORE, people(first, first + 100)) + comments_on(b, BEFORE, people(first + 100, first + 200))
        # 100 commenters in all after the date, `shared` of them on both pages.
        rows += comments_on(a, AFTER, people(first, first + 50 + shared // 2)) + comments_on(b, AFTER, people(first + 50 + shared // 2 - shared, first + 100))
        pairs.append(pair(a, b, kind=kind, case=f"{LIST}: {case}"))
        first += 200
    return rows, pairs


def test_an_allied_change_is_placed_against_the_middle_80_percent_of_its_comparison_pairs(tmp_path):
    # Comparison changes of 0, 0.1, 0.2, 0.3 and 0.4: their middle 80% is 0.04 to 0.36.
    steps = [("comparison", share) for share in (0.0, 0.1, 0.2, 0.3, 0.4)]
    high, inside = a_case("High", [("allied", 0.6), *steps]), a_case("Inside", [("allied", 0.2), *steps, ("neighbour", 0.9)])
    write(tmp_path, "comments_2020_01.csv", high[0] + inside[0])
    lone = pair("High A0", "Inside A0", testable=False)
    found = run(tmp_path, high[1] + inside[1] + [lone]).reading.query("version == 'all accounts'").set_index("case")
    assert found.loc[f"{LIST}: High", ["change", "comparison_low", "comparison_high", "comparison_pairs", "place"]].tolist() == [0.6, 0.04, 0.36, 5, "above"]
    assert found.loc[f"{LIST}: Inside", "place"] == "inside"
    assert found.loc[lone["case"], ["testable", "comparison_pairs", "place"]].tolist() == [False, 0, "no band"]
    assert len(found) == 3 and not {"verdict", "direction"} & set(found)


def test_the_pairs_are_those_of_the_two_lists_of_january_2020_and_the_main_runs_comparison_pairs():
    measured = pairs_of_the_main_run()
    assert set(measured.joint_list) == {"Labor-Gesher-Meretz", "Yamina re-formed"} and set(measured.kind) == {"allied", "comparison"}
    allied = measured[measured.kind == "allied"].groupby("joint_list").testable.agg(["sum", "size"])
    assert allied.loc["Labor-Gesher-Meretz"].tolist() == [3, 8] and allied.loc["Yamina re-formed"].tolist() == [4, 4]
    comparison = measured[measured.kind == "comparison"]
    assert comparison.testable.all() and comparison.groupby("case").size().tolist() == [11] * 7
    assert measured.before_start.min() == pd.Timestamp("2019-11-29") and measured.after_end.max() == pd.Timestamp("2020-02-29")


def test_every_comment_is_read_once_whichever_way_its_month_is_stored(tmp_path):
    whole = comments_on("Ada", BEFORE, people(0, 40))
    write(tmp_path / "month", "comments_2019_04.csv", whole)
    (tmp_path / "comments").mkdir()
    (tmp_path / "month/comments").rename(tmp_path / "comments/comments_2019_04.csv")  # a folder named like the file in it
    write(tmp_path, "comments_2019_04_part1.csv", whole[:30])
    write(tmp_path, "comments_2019_04_part2.csv", whole[30:], start=30)
    (tmp_path / "comments/comments_2019_04.csv.zip").write_bytes(b"a copy")
    write(tmp_path, "comments_2020_02_part1.csv", comments_on("Ada", AFTER, people(0, 30)), start=100)
    write(tmp_path, "comments_2020_02_part2.csv", comments_on("Ada", AFTER, people(0, 30)), start=120)  # ten again
    assert len(load_comments(tmp_path)) == 40 + 50


def test_no_identifier_name_or_text_reaches_a_table(tmp_path):
    write(tmp_path, "comments_2020_01.csv", comments_on("Ada", BEFORE, people(0, 100), times=3) + comments_on("Eli", BEFORE, people(98, 160)))
    comments = load_comments(tmp_path)
    assert list(comments) == ["page", "time", "account"] and comments.account.max() < 160  # running numbers from here on
    found = run(tmp_path, [pair("Ada", "Eli"), pair("Ada", "Eli", kind="comparison")])
    for table in (found.pairs, found.reading, found.accounts):
        written = table.to_csv()
        assert not any(trace in written for trace in ("77700", "8800", "Name of", "Some words"))
        # Every number in it is a rounded total, a share, or one of two named exceptions that count no person.
        for name in table.select_dtypes("number").columns.difference(["hyperactive_from", "comparison_pairs"]):
            shares = name.startswith(("overlap", "largest", "change", "comparison_"))
            assert shares or (table[name] % 10 == 0).all(), name
    assert found.pairs.iloc[0].shared_before == 0  # two people, who are not told


@pytest.mark.parametrize("damage", [
    lambda text: text.replace("Jan 5, 2020", "Jan 50, 2020", 1),
    lambda text: text.replace(',"Some words, said",text', ',Some "words, said",text,more,"and', 1)])
def test_no_error_message_shows_an_account(tmp_path, damage):
    write(tmp_path, "comments_2020_01.csv", comments_on("Ada", BEFORE, people(0, 20)))
    file = tmp_path / "comments/comments_2020_01.csv"
    file.write_text(damage(file.read_text(encoding="utf-8")), encoding="utf-8")
    with pytest.raises(ValueError, match="cannot be read") as error:
        load_comments(tmp_path)
    assert error.value.__context__ is None and "777" not in str(error.value) and "words" not in str(error.value)


def test_the_real_collection_is_read_from_one_set_of_files_per_month(raw_posts):
    names = [path.name for path in comment_files()]
    assert len({name[9:16] for name in names}) == 15 and len(names) == 20
    assert [name for name in names if "2019_04" in name] == ["comments_2019_04.csv"]
