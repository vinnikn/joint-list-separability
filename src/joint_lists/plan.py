"""The study plan: which joint lists formed when, who was on them, and which pairs that gives."""
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import combinations

import pandas as pd

from .sides import load_sides

Lists = Mapping[str, tuple[str, ...]]  # list or constituent party -> its politicians, by page name

COLUMNS = ["case", "pair", "kind", "joint_list", "re_alliance", "a", "b",
           "before_start", "before_end", "after_start", "after_end",
           "a_before", "b_before", "a_after", "b_after", "size", "testable", "reason", "same_side"]


@dataclass(frozen=True)
class JointList:
    name: str
    formed: str  # formation date
    wave: int
    constituents: Lists  # those who were together before the formation date share an entry
    re_alliance: bool = False
    ran_as: str = ""  # its name in the side table, where that is not the name above


@dataclass(frozen=True)
class StudyPlan:
    joint_lists: tuple[JointList, ...]
    unchanged_lists: Mapping[int, Lists]  # wave -> lists running in that election that did not form in that wave
    sides: Mapping[int, Mapping[str, str | None]]  # wave -> list -> its side in that election, None for no side
    page_starts: Mapping[str, str] = field(default_factory=dict)  # only for pages that start inside a before window

    def pair_table(self, posts: pd.DataFrame, settings) -> pd.DataFrame:
        """One row per pair and case. A case is an allied pair with the pairs measured over its dates at its size.

        Reads window_days, days_left_out, min_posts and cap from the settings. An allied pair is testable if every cell has
        min_posts posts; the pairs measured for it are testable if every cell has the allied pair's sample size.
        An allied pair that is not testable has no sample size, so no other pairs are measured for it.
        same_side says whether the lists the two ran on in that election share a side.

        The check with days left out removes the days_left_out days on each side of the formation date, which is itself the first
        day of the after window. The windows shrink and do not move: their outer ends stay window_days from the date. So
        with 45 and 7 each window holds at most 38 days, the before window ending 7 days before the date and the after
        window starting 7 days after it. Moved windows would reach past election day, which the design rules out: two
        lists formed 47 days before theirs. Cells, sizes and testability are counted anew on what is left.
        """
        times = {page: group.time for page, group in posts.groupby("page")}
        rows = []
        for joint_list in self.joint_lists:
            unchanged = self.unchanged_lists.get(joint_list.wave, {})
            side = self._sides(joint_list, unchanged)
            allied_politicians = [page for members in joint_list.constituents.values() for page in members]
            others = [("comparison", a, b) for a, b in _across(unchanged)]
            others += [("neighbour", *sorted((a, b))) for a in allied_politicians
                       for members in unchanged.values() for b in members if on_one_side(side[a], side[b])]
            others += [("standing", a, b) for a, b in _within(unchanged) + _within(joint_list.constituents)]
            for a, b in _across(joint_list.constituents):
                windows = self._windows(joint_list, a, b, settings.window_days, settings.days_left_out)
                case = {"case": f"{joint_list.name}: {_name(a, b)}", "joint_list": joint_list.name,
                        "re_alliance": joint_list.re_alliance, **windows}
                allied = case | measure("allied", a, b, times, windows, settings.min_posts)
                smallest = min(allied[cell] for cell in ("a_before", "b_before", "a_after", "b_after"))
                size = min(smallest, settings.cap) if allied["testable"] else None
                rows.append(allied | {"size": size, "same_side": on_one_side(side[a], side[b])})
                if size:
                    rows += [case | measure(kind, x, y, times, windows, size)
                             | {"size": size, "same_side": on_one_side(side[x], side[y])} for kind, x, y in others]
        return pd.DataFrame(rows, columns=COLUMNS).astype({"size": "Int64"})

    def _sides(self, joint_list: JointList, unchanged: Lists) -> dict[str, str | None]:
        """Politician -> the side of the list they ran on. A list missing from the side table is an error."""
        def side(name: str) -> str | None:
            if name not in self.sides.get(joint_list.wave, {}):
                raise KeyError(f"{name} is not in the side table for wave {joint_list.wave}")
            return self.sides[joint_list.wave][name]
        ran = {page: side(name) for name, members in unchanged.items() for page in members}
        joint_side = side(joint_list.ran_as or joint_list.name)
        return ran | {page: joint_side for members in joint_list.constituents.values() for page in members}

    def _windows(self, joint_list: JointList, a: str, b: str, days: int, left_out: int) -> dict[str, pd.Timestamp]:
        formed, span, gap = pd.Timestamp(joint_list.formed), pd.Timedelta(days=days), pd.Timedelta(days=left_out)
        starts = [pd.Timestamp(self.page_starts[page]) for page in (a, b) if page in self.page_starts]
        return {"before_start": max([formed - span, *starts]), "before_end": formed - gap,
                "after_start": formed + gap, "after_end": formed + span}


def _within(lists: Lists) -> list[tuple[str, str]]:
    """Every two politicians in the same entry."""
    return [tuple(sorted(pair)) for members in lists.values() for pair in combinations(members, 2)]


def _across(lists: Lists) -> list[tuple[str, str]]:
    """Every two politicians in different entries."""
    return [tuple(sorted((a, b))) for first, second in combinations(lists.values(), 2) for a in first for b in second]


def on_one_side(one: str | None, other: str | None) -> bool:
    """Whether two lists are on one side. Two lists with no side are not."""
    return one is not None and one == other


def _name(a: str, b: str) -> str:
    return f"{a} - {b}"


def measure(kind: str, a: str, b: str, times: dict[str, pd.Series], windows: dict, needed: int) -> dict:
    """The pair's four cells, and whether each holds the posts needed."""
    cells = {}
    for window in ("before", "after"):
        for side, page in (("a", a), ("b", b)):
            time = times.get(page, pd.Series(dtype="datetime64[us]"))
            inside = (time >= windows[f"{window}_start"]) & (time < windows[f"{window}_end"])
            cells[f"{side}_{window}"] = int(inside.sum())
    short = [f"{page} {window} ({cells[f'{side}_{window}']})" for side, page in (("a", a), ("b", b))
             for window in ("before", "after") if cells[f"{side}_{window}"] < needed]
    return {"pair": _name(a, b), "kind": kind, "a": a, "b": b, **cells, "testable": not short,
            "reason": f"fewer than {needed} posts: {', '.join(short)}" if short else ""}


ELECTIONS = {1: "April 2019", 2: "September 2019", 3: "March 2020"}  # wave -> election, as the side table names it

# The study's own plan, by page name as the dataset spells it.
_BLUE_AND_WHITE = ("Benny Gantz", "Yair Lapid", "Moshe Bogie Ya'alon", "Gabi Ashkenazi")

STUDY_PLAN = StudyPlan(
    joint_lists=(
        # Gantz's and Ya'alon's parties had agreed to run together on 29 Jan 2019. Ashkenazi came with no party.
        JointList("Blue and White", "2019-02-21", 1, {
            "Israel Resilience and Telem": ("Benny Gantz", "Moshe Bogie Ya'alon"),
            "Yesh Atid": ("Yair Lapid",)}),
        JointList("Democratic Camp", "2019-07-25", 2, {
            "Israel Democratic Party": ("Ehud Barak",),
            "Meretz": ("Tamar Zandberg", "Nitzan Horowitz"),
            "Green Movement": ("Stav Shaffir",)}),  # party not in the sources; her page starts after the date
        JointList("Yamina", "2019-07-29", 2, {
            "New Right": ("Ayelet Shaked", "Naftali Bennett"),
            "Union of Right-Wing Parties": ("Bezazel Smotrich", "Rafi Peretz")}),
        JointList("Labor-Gesher-Meretz", "2020-01-13", 3, {
            "Labor-Gesher": ("Amir Peretz", "Orly Levy-Abkasis", "Itzik Shmuli", "Merav Michaeli"),
            "Meretz": ("Nitzan Horowitz", "Tamar Zandberg")}),
        # R. Peretz with Smotrich is not counted as an allied pair: when Yamina split in two in October
        # 2019 their parties stayed together. Jewish Home's deal of 20 Dec 2019 with Otzma Yehudit is ignored.
        JointList("Yamina re-formed", "2020-01-15", 3, {
            "New Right": ("Ayelet Shaked", "Naftali Bennett"),
            "Jewish Home and National Union": ("Rafi Peretz", "Bezazel Smotrich")}, re_alliance=True, ran_as="Yamina"),
    ),
    unchanged_lists={
        1: {"Likud": ("Benjamin Netanyahu", "Miri Regev"),
            "New Right": ("Naftali Bennett", "Ayelet Shaked"),
            "Labor": ("Avi Gabbay", "Amir Peretz", "Itzik Shmuli", "Merav Michaeli", "Stav Shaffir"),
            "Meretz": ("Tamar Zandberg", "Nitzan Horowitz"),
            "Kulanu": ("Moshe kahalon",),
            "Yisrael Beiteinu": ("Avigdor Liberman",),
            "Zehut": ("Moshe Feiglin",),
            "Gesher": ("Orly Levy-Abkasis",),
            "Shas": ("Aryeh Deri",)},
        # Zehut is left out: it withdrew on 3 Sep 2019, inside the windows.
        2: {"Likud": ("Benjamin Netanyahu", "Miri Regev", "Moshe kahalon"),
            "Blue and White": _BLUE_AND_WHITE,
            "Yisrael Beiteinu": ("Avigdor Liberman",),
            "Shas": ("Aryeh Deri",)},
        3: {"Likud": ("Benjamin Netanyahu", "Miri Regev"),
            "Blue and White": _BLUE_AND_WHITE,
            "Yisrael Beiteinu": ("Avigdor Liberman",),
            "Shas": ("Aryeh Deri",)},
    },
    sides={wave: load_sides()[election] for wave, election in ELECTIONS.items()},
    # The day of each page's first raw post.
    page_starts={"Benny Gantz": "2019-01-25", "Moshe Bogie Ya'alon": "2019-01-11"},
)
