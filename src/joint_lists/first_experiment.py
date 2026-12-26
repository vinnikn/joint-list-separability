"""The first experiment: how large a change the reading rule can see, measured on the development spans.

Fixed before any number was seen, besides what settings.toml fixes and what trials.py says of a trial:

- The pairs are all pairs of politicians that are not in one of the pilot's listmate groups. No two politicians
  who were ever an allied pair are in different groups, so no allied pair is among them.
- The mock date is the middle of a span. Its windows are 31 days on each side in the first span and 38 in the second;
  both spans have an odd number of days, and the last day is left out so that the two windows are equally long.
- A pair is usable at a sample size if each of its four cells holds that many posts. The sample sizes are those of the
  allied pairs in the study's pair table on the same prepared posts.
- Pairs share a side if their lists did in the election before the span: April 2019 for the first, September 2019 for the
  second. A politician whose list has no side, or none on record, or who ran on no list, is in no same-side pair.

Two caveats belong to every number that comes out. The spans allow windows shorter than 45 days, which probably
understates the limit. And trials draw pairs at random, although real comparison sets reuse a few politicians.
"""
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from itertools import combinations

import pandas as pd

from .plan import COLUMNS, ELECTIONS, STUDY_PLAN, measure, on_one_side
from .scorer import Embedder
from .settings import Settings, SettingsFile
from .sides import load_sides
from .study import WINDOWS, run_study
from .trials import run_trials

LISTMATES = (  # as in checks/noise_check.py
    frozenset({"Benny Gantz", "Yair Lapid", "Moshe Bogie Ya'alon", "Gabi Ashkenazi"}),
    frozenset({"Ayelet Shaked", "Naftali Bennett", "Rafi Peretz", "Bezazel Smotrich", "Itamar Ben-Gvir"}),
    frozenset({"Amir Peretz", "Orly Levy-Abkasis", "Itzik Shmuli", "Merav Michaeli", "Nitzan Horowitz", "Tamar Zandberg",
               "Ehud Barak", "Stav Shaffir", "Avi Gabbay", "Tzipi Livni"}),
    frozenset({"Benjamin Netanyahu", "Miri Regev", "Moshe kahalon"}),
)

# Politicians of the dataset who ran in an election but are not in the study plan's lists for its wave.
_ALSO_RAN = {
    1: {"Gabi Ashkenazi": "Blue and White", "Rafi Peretz": "Union of Right-Wing Parties",
        "Bezazel Smotrich": "Union of Right-Wing Parties", "Itamar Ben-Gvir": "Union of Right-Wing Parties",
        "Ayman Odeh": "Hadash-Ta'al"},
    2: {"Amir Peretz": "Labor-Gesher", "Orly Levy-Abkasis": "Labor-Gesher", "Itzik Shmuli": "Labor-Gesher",
        "Merav Michaeli": "Labor-Gesher", "Ayman Odeh": "Joint List"},
}


def _sides_in(wave: int) -> dict[str, str | None]:
    """Politician -> the side of the list they ran on. Those who ran on no list or on one not on record are absent."""
    ran = {page: name for name, members in STUDY_PLAN.unchanged_lists[wave].items() for page in members}
    ran |= {page: joint_list.ran_as or joint_list.name for joint_list in STUDY_PLAN.joint_lists if joint_list.wave == wave
            for members in joint_list.constituents.values() for page in members}
    sides = load_sides()[ELECTIONS[wave]]
    return {page: sides[name] for page, name in (ran | _ALSO_RAN[wave]).items()}


MOCK_PLAN_SIDES = _sides_in(1), _sides_in(2)  # for the first and the second span


@dataclass(frozen=True)
class MockPlan:
    """A study plan around mock dates, with no allied pair in it. A case is a span at a sample size."""
    spans: tuple[tuple[date, date], ...]  # first day, and the day after the last
    sizes: tuple[int, ...]
    listmates: tuple[frozenset[str], ...]
    sides: tuple[Mapping[str, str | None], ...]  # for each span: politician -> side

    def pair_table(self, posts: pd.DataFrame, settings) -> pd.DataFrame:
        """The columns of the study's pair table, and `span`, the span's first day as text."""
        times = {page: group.time for page, group in posts.groupby("page")}
        pairs = [(a, b) for a, b in combinations(sorted(times), 2) if not any({a, b} <= group for group in self.listmates)]
        rows = []
        for (first, end), side in zip(self.spans, self.sides, strict=True):
            half = pd.Timedelta(days=(end - first).days // 2)
            mock = pd.Timestamp(first) + half
            windows = {"before_start": mock - half, "before_end": mock, "after_start": mock, "after_end": mock + half}
            for size in self.sizes:
                case = {"case": f"mock date {mock:%Y-%m-%d}, {size} posts", "joint_list": "", "re_alliance": False,
                        "span": first.isoformat(), "size": size, **windows}
                rows += [case | measure("comparison", a, b, times, windows, size)
                         | {"same_side": on_one_side(side.get(a), side.get(b))} for a, b in pairs]
        return pd.DataFrame(rows, columns=[*COLUMNS, "span"])


def mock_plan(posts: pd.DataFrame, file: SettingsFile) -> MockPlan:
    """The first experiment's own plan. It counts the allied pairs' posts, for their sample sizes, and scores nothing."""
    sizes = STUDY_PLAN.pair_table(posts, file.study)["size"].dropna().unique()
    return MockPlan(file.first_experiment.spans, tuple(sorted(int(size) for size in sizes)), LISTMATES, MOCK_PLAN_SIDES)


@dataclass(frozen=True)
class FirstExperimentTables:
    scores: pd.DataFrame  # per usable pair, span, size, window and level: means over the samples, and their number
    limits: pd.DataFrame  # the detection limits and false-alarm rates; see trials.Trials
    shares: pd.DataFrame  # the share of trials flagged at each planted size; see trials.Trials
    shuffled: pd.DataFrame  # the shuffled level per sample size, and whether it is within the settings' tolerance


def run_first_experiment(posts: pd.DataFrame, plan: MockPlan, file: SettingsFile, embedder: Embedder, *,
                         workers: int = 1) -> FirstExperimentTables:
    """Score the plan's pairs through `run_study` and run the trials. `posts` are prepared as the settings say.

    Only posts dated in the plan's spans are handed on. A span that overlaps a window of the study is refused, and so is
    a pair table with a window that reaches outside the spans.
    """
    posts = _only_in_spans(posts, plan, file.study)
    _refuse_windows_outside_spans(plan.pair_table(posts, file.study), plan)
    study = run_study(posts, plan, file.study, embedder, workers=workers)
    keys = ["case", "span", "size", "pair", "a", "b", "same_side"]
    results = study.results.assign(case=study.results.merge(
        _case_of(study.pairs), on=["window", "start", "end", "size"], how="left", validate="many_to_one").case.to_numpy())
    scores = study.pairs[keys].merge(
        results.groupby(["case", "pair", "window", "start", "end", "level"], sort=False)
        .agg(accuracy=("accuracy", "mean"), auc=("auc", "mean"), samples=("sample", "size")).reset_index(), on=["case", "pair"])
    changes = study.changes.pivot(index=["case", "pair"], columns="level", values="change").reset_index()
    usable = study.pairs[keys].merge(changes, on=["case", "pair"])
    trials = run_trials(usable, plan.sizes, file.first_experiment, file.study, workers=workers)
    return FirstExperimentTables(scores.drop(columns="case"), trials.limits, trials.shares, _shuffled_level(results, file))


WINDOW_DAYS = 45  # the study's windows; a shorter window in the settings uncovers no day


def inside_a_window(time: pd.Series, settings: Settings) -> pd.Series:
    """Which times lie inside a window of any joint list of the study."""
    days = pd.Timedelta(days=max(WINDOW_DAYS, settings.window_days))
    inside = pd.Series(False, index=time.index)
    for formed in {pd.Timestamp(joint_list.formed) for joint_list in STUDY_PLAN.joint_lists}:
        inside |= (time >= formed - days) & (time < formed + days)
    return inside


def _only_in_spans(posts: pd.DataFrame, plan: MockPlan, settings: Settings) -> pd.DataFrame:
    days = pd.Series([day for first, end in plan.spans for day in pd.date_range(first, end, inclusive="left")])
    if inside_a_window(days, settings).any():
        raise ValueError(f"a development span overlaps a study window: {plan.spans}")
    in_a_span = pd.Series(False, index=posts.index)
    for first, end in plan.spans:
        in_a_span |= (posts.time >= pd.Timestamp(first)) & (posts.time < pd.Timestamp(end))
    return posts[in_a_span]


def _refuse_windows_outside_spans(pairs: pd.DataFrame, plan: MockPlan) -> None:
    for window in WINDOWS:
        for start, end in pairs[[f"{window}_start", f"{window}_end"]].drop_duplicates().itertuples(index=False):
            if not any(start >= pd.Timestamp(first) and end <= pd.Timestamp(last) for first, last in plan.spans):
                raise ValueError(f"the window from {start} to {end} reaches outside the development spans")


def _case_of(pairs: pd.DataFrame) -> pd.DataFrame:
    """The case that each window, by its dates and sample size, belongs to."""
    return pd.concat([pairs[["case", "size"]].assign(window=window, start=pairs[f"{window}_start"], end=pairs[f"{window}_end"])
                      for window in WINDOWS]).drop_duplicates()


def _shuffled_level(results: pd.DataFrame, file: SettingsFile) -> pd.DataFrame:
    """The shuffled level's mean accuracy over all pairs, windows and samples at each sample size."""
    shuffled = results[results.level == "shuffled"]
    table = shuffled.groupby("size").agg(accuracy=("accuracy", "mean"), scores=("accuracy", "size")).reset_index()
    table.insert(1, "pairs", [len(shuffled[shuffled["size"] == size][["case", "pair"]].drop_duplicates()) for size in table["size"]])
    tolerance = file.shuffled_level.tolerance
    return table.assign(tolerance=tolerance, within=(table.accuracy - 0.5).abs() <= tolerance)
