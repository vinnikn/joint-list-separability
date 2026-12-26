"""Commenter overlap: whether an allied pair's pages come to share more commenters. The study's secondary question.

For the allied pairs of the two joint lists formed in January 2020 and the comparison pairs that the main run measured
for them, over the main run's windows. Commenters have identifiers only from 15 August 2019, so no earlier list can be
measured. It is a description: a change is set beside those of the comparison pairs, and nothing is called clear.

Commenter overlap is, in one window, the number of accounts that comment on both pages over the number that comment on
either. What that leaves open was settled here before any overlap was computed, each time
with the plainest reading:

- An account is a Publisher_ID. The same number is used on every page, names are not looked at, and two accounts of one
  person are two.
- A comment belongs to the window in which it was itself written, whenever its post was: the measure is of those who
  comment within a window. Comments and posts are dated by the same clock, and a window's end is outside it.
- Every comment on a page counts, also under posts that the preparation of the texts drops, since no text is compared.
- A page's own account is not marked in the data and is not guessed from names. If it comments it counts like any other,
  which is at most one account per page among hundreds or thousands.
- A comment without an identifier belongs to nobody. It is left out and counted in the table of accounts. No identifier
  in the files stands for many people: none has more than eight spellings of its name.
- Hyperactive accounts are the most active one percent of all accounts, by their number of comments on all pages in the
  whole collection. So one account is or is not hyperactive, the same in every pair and window. Accounts with equally many
  comments are treated alike: where the one percent would cut through them, all of them stay in.

Only totals leave this module. Counts of accounts and comments are rounded to the nearest ten and shares to a tenth of a
point, so that neither a small count nor the difference between the counts with and without hyperactive accounts tells of a
single person. Places are found before rounding.

How far two pages can overlap depends on their numbers of commenters: at most the smaller over the larger, which stands
beside each share as `largest`. The collection does not hold every comment, and what it holds differs between pages.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .paths import REPO
from .raw_comments import NONE
from .reading import bands, place

LISTS = ("Labor-Gesher-Meretz", "Yamina re-formed")
WINDOWS = ("before", "after")
COUNTS = ("comment", "shared", "without_account", "accounts", "hyperactive_accounts", "hyperactive_comments")
ALL, WITHOUT = "all accounts", "without hyperactive"
_PAIR = ["case", "pair", "kind", "joint_list", "re_alliance", "a", "b", "same_side", "testable",
         "before_start", "before_end", "after_start", "after_end"]


@dataclass(frozen=True)
class Overlap:
    pairs: pd.DataFrame  # one row per case, pair and `version`: the totals and the overlap in each window, and the change
    reading: pd.DataFrame  # one row per allied pair and `version`: its change, and where it lies among its comparison pairs'
    accounts: pd.DataFrame  # over all pages, one row for the whole collection and one for each list's windows, named in the
    #                         column `period`: comments and accounts, and the hyperactive ones among them


def pairs_of_the_main_run() -> pd.DataFrame:
    """From the main run's pair table: the allied pairs of the two lists, testable or not, and the comparison pairs it scored."""
    pairs = pd.read_csv(REPO / "results/main_run_cross_posts.csv", parse_dates=[f"{window}_{end}" for window in WINDOWS for end in ("start", "end")])
    wanted = pairs.joint_list.isin(LISTS) & ((pairs.kind == "allied") | (pairs.kind == "comparison") & pairs.testable)
    return pairs.loc[wanted, _PAIR].reset_index(drop=True)


def commenter_overlap(comments: pd.DataFrame, pairs: pd.DataFrame, *, hyperactive_share: float, band: tuple[float, float],
                      percentile_method: str) -> Overlap:
    """The tables, rounded, from `load_comments` and a pair table such as the main run's."""
    known = comments[comments.account != NONE]
    least = _hyperactive_from(known.account.value_counts(), hyperactive_share)
    hyperactive = known.account.map(known.account.value_counts()) >= least
    rows = []
    for version, used in ((ALL, known), (WITHOUT, known[~hyperactive])):
        cells = {}
        for pair in pairs[_PAIR].to_dict("records"):
            row = pair | {"version": version}
            for window in WINDOWS:
                start, end = pair[f"{window}_start"], pair[f"{window}_end"]
                for page in (pair["a"], pair["b"]):
                    if (page, start, end) not in cells:
                        cells[page, start, end] = used.account[(used.page == page) & (used.time >= start) & (used.time < end)]
                row |= {f"{name}_{window}": value for name, value in _measure(
                    cells[pair["a"], start, end], cells[pair["b"], start, end]).items()}
            rows.append(row | {"change": row["overlap_after"] - row["overlap_before"]})
    stretches = {"whole collection": (pd.Timestamp.min, pd.Timestamp.max)} | {
        f"{pair.joint_list}, {window}": (getattr(pair, f"{window}_start"), getattr(pair, f"{window}_end"))
        for pair in pairs.drop_duplicates("joint_list").itertuples() for window in WINDOWS}
    totals = []
    for stretch, (start, end) in stretches.items():
        inside = (comments.time >= start) & (comments.time < end)
        theirs, busy = known.account[inside[known.index]], known.account[hyperactive & inside[known.index]]
        totals.append({"period": stretch, "comments": int(inside.sum()), "without_account": int(inside.sum()) - len(theirs),
                       "accounts": theirs.nunique(), "hyperactive_accounts": busy.nunique(),
                       "hyperactive_comments": len(busy), "hyperactive_from": least})
    table = pd.DataFrame(rows)
    return Overlap(_rounded(table), _rounded(_reading(table, band, percentile_method)), _rounded(pd.DataFrame(totals)))


def _reading(table: pd.DataFrame, band: tuple[float, float], percentile_method: str) -> pd.DataFrame:
    """Each allied pair's change against the band of its comparison pairs' changes, by the functions that read the main run.

    A pair that is not testable has no comparison pairs in the main run, so it has no band.
    """
    allied = table[table.kind == "allied"]
    compared = table[(table.kind == "comparison") & table.change.notna()].rename(columns={"version": "level"})
    found = bands(compared, band, percentile_method).reindex(pd.MultiIndex.from_frame(allied[["case", "version"]])).set_axis(allied.index)
    return allied[["case", "joint_list", "re_alliance", "pair", "testable", "version", "overlap_before", "overlap_after", "change"]].assign(
        comparison_low=found.low, comparison_high=found.high, comparison_pairs=found.pairs.fillna(0).astype(int),
        place=place(allied.change, found.low, found.high)).reset_index(drop=True)


def _hyperactive_from(comments_of: pd.Series, share: float) -> int:
    """The fewest comments of a hyperactive account: the smallest number that at most `share` of the accounts reach."""
    ordered = np.sort(comments_of.to_numpy())[::-1]
    allowed = int(share * len(ordered) + 1e-9)
    if allowed == len(ordered):
        return 0
    return int(ordered[allowed]) + 1  # above the first account that must stay in, so all who equal it stay in


def _measure(a: pd.Series, b: pd.Series) -> dict:
    """Two pages' totals in one window, and their overlap. Missing if neither has a commenter."""
    of_a, of_b = np.unique(a), np.unique(b)
    shared = len(np.intersect1d(of_a, of_b, assume_unique=True))
    either, larger = len(of_a) + len(of_b) - shared, max(len(of_a), len(of_b))
    return {"comments_a": len(a), "comments_b": len(b), "commenters_a": len(of_a), "commenters_b": len(of_b),
            "shared": shared, "overlap": shared / either if either else np.nan,
            "largest": min(len(of_a), len(of_b)) / larger if larger else np.nan}


def _rounded(table: pd.DataFrame) -> pd.DataFrame:
    """Counts to the nearest ten, a half going up, and shares to a tenth of a point."""
    counts = [name for name in table if name.startswith(COUNTS)]
    shares = table.select_dtypes("float").columns.difference(counts)
    return table.assign(**{name: (table[name] + 5) // 10 * 10 for name in counts}, **{name: table[name].round(3) for name in shares})
