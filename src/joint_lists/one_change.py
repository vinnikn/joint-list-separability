"""The checks after the main run: the main run once more with one setting changed, and its result beside the main run's.

`one_change` makes the check that a [one_change] table of settings.toml names. It takes the main run's path: the same
preparation, plan, embedder, `run_study`, samples and seed, with the settings of that table, which differ from the main
run's in one. What each change means is written where the code acts on it, and was fixed before any check was run:

unmasked text                          The posts keep their names, slogans, hashtags, links and mentions: preparation.py.
30-day windows                         Windows of 30 days on each side of the formation date: plan.py. The before windows of
                                       Blue and White are cut to the days both pages exist, as in the main run.
week around the formation date left out  The windows lose the seven days next to the date and do not move: plan.py.
folds blocked by week                  The posts of a calendar week are in one fold: scorer.py, `_week_folds`.
cross-posts kept                       Identical and near-verbatim cross-posts stay in: preparation.py.
DictaBERT                              Its vectors in place of AlephBERT's, by the same representation: embedder.py.
hashtag markers removed                Nothing shows that a post had a hashtag: preparation.py. This check was not planned. It
                                       was added after the main run, its error analysis and the six checks above had been
                                       read, because of what they show of one politician's hashtag. It stands in
                                       settings.ADDED_LATER, since settings.toml was fixed before the main run.

Pairs are counted anew. With other posts or windows an allied pair can stop being testable or become so, its sample size
can change, and with it which comparison and neighbour pairs hold enough posts. `beside_main_run` says so for each.

Left out, against the main run:

- The shuffled changes. They take most of a run's time and no part in the verdict. The columns `shuffles` and
  `share_shuffled_below` of the reading table are empty. The setting stays as it is.
- The detection limit. The first experiment measured it with the main run's settings, and it does not hold for others.
- The cross-post shares and the comparison bands without one politician.

The tables, results/one_change_<check>_<table>, are written as soon as they are complete, over those that were there. In every row, `check` names the
check, `setting` the one setting that differs, and `main_run_value` and `check_value` its two values.

pairs           Every pair and case with its cells, size, and the reason where it is not testable.
scores          One row per pair, window, dates, size, level and sample. By week also the number of folds.
changes         Per case, testable pair of every kind and level: separability before and after, the change and its spread.
shuffled_level  Per pair and window: the shuffled-label level, and whether it departs from 50%.
reading         Per testable allied pair and level: its change, both bands and the verdict.

One table is shared, results/one_change_beside_main_run.csv, in which each check has its rows; see `beside_main_run`.
"""
import io
import re

import numpy as np
import pandas as pd

from .embedder import language_model
from .main_run import progress_to, say_with_time, writer_of_scores
from .outputs import write_table
from .paths import REPO
from .plan import STUDY_PLAN
from .preparation import prepare_as_set
from .raw_posts import load_raw_posts
from .reading import CLASSIFIERS
from .settings import LanguageModel, Settings, load_settings
from .study import WINDOWS, Study, run_study

BESIDE = "results/one_change_beside_main_run.csv"
MAIN_RUN_TABLES = tuple(f"results/main_run_{table}.csv" for table in ("cross_posts", "changes", "reading"))
CELLS = {"a_before": ("a", "before"), "b_before": ("b", "before"), "a_after": ("a", "after"), "b_after": ("b", "after")}


def one_change(name: str, workers: int) -> None:
    """Make the check of this name. `workers` is the number of processes that score."""
    file = load_settings()
    if name not in file.one_change:
        raise SystemExit(f"There is no check '{name}'. The checks are: {'; '.join(file.one_change)}.")
    if missing := [name for name in MAIN_RUN_TABLES if not (REPO / name).exists()]:
        raise SystemExit(f"The check '{name}' comes after the main run, and {', '.join(missing)} is not there.")
    settings, say = file.one_change[name], say_with_time()
    marks = {"check": name, **difference(settings, file.study)}

    def write(table_name: str, table: pd.DataFrame, gzip: bool = False) -> None:
        say(f"wrote {write_table(_marked(table, marks), check_tables(name) + table_name, gzip=gzip)}")

    prepared = prepare_as_set(load_raw_posts(), settings)
    embedder = language_model(settings.language_model)
    embedder(list(prepared.posts.text))
    say(f"{name}: {marks['setting']} is {marks['check_value']} instead of {marks['main_run_value']}; "
        f"{len(prepared.posts):,} posts prepared and embedded")

    study = run_study(prepared.posts, STUDY_PLAN, settings, embedder, workers=workers, shuffle=False,
                      finished=writer_of_scores(write, file.shuffled_level.pair_tolerance), progress=progress_to(say))
    write("pairs", study.pairs)
    write("reading", study.reading.assign(shuffles=pd.NA, share_shuffled_below=pd.NA))
    main_run = (pd.read_csv(REPO / table, float_precision="round_trip") for table in MAIN_RUN_TABLES)
    beside = _marked(beside_main_run(study, settings, *main_run), marks)
    put_beside(beside, name)
    say(f"put {len(beside)} rows in {REPO / BESIDE}")
    say(f"the check '{name}' is finished")


def check_tables(name: str) -> str:
    """What the names of the tables of a check start with, in results/."""
    return f"one_change_{re.sub('[^a-z0-9]+', '_', name.lower())}_"


def put_beside(rows: pd.DataFrame, name: str) -> None:
    """Put a check's rows in the shared table: where its earlier rows stood, or at the end if it had none."""
    file = REPO / BESIDE
    rows = pd.read_csv(io.StringIO(rows.to_csv(index=False)), dtype=str, keep_default_na=False)  # as the file holds them
    if file.exists():
        earlier = pd.read_csv(file, dtype=str, keep_default_na=False)
        its = np.flatnonzero(earlier.check == name)
        at = its[0] if len(its) else len(earlier)
        rows = pd.concat([earlier.iloc[:at], rows, earlier.iloc[at:][earlier.check.iloc[at:] != name]], ignore_index=True)
    rows.to_csv(file, index=False)


def difference(settings: Settings, main_run: Settings) -> dict[str, str]:
    """The one setting in which these differ from the main run's, with both values."""
    differ = [name for name in Settings.__dataclass_fields__ if getattr(settings, name) != getattr(main_run, name)]
    if len(differ) != 1:
        raise ValueError(f"a check changes one setting, not {len(differ)}: {', '.join(differ)}")
    return {"setting": differ[0], "main_run_value": _text(getattr(main_run, differ[0])), "check_value": _text(getattr(settings, differ[0]))}


def _text(value) -> str:
    return f"{value.name} {value.revision[:7]}" if isinstance(value, LanguageModel) else str(value)


def _marked(table: pd.DataFrame, marks: dict[str, str]) -> pd.DataFrame:
    return pd.concat([pd.DataFrame(marks, index=table.index), table], axis=1)


def beside_main_run(study: Study, settings: Settings, main_pairs: pd.DataFrame, main_changes: pd.DataFrame,
                    main_reading: pd.DataFrame) -> pd.DataFrame:
    """`study` is the check's, made with `settings`; the others are the main run's tables.

    One row per allied pair that is testable in the main run or in the check, so none of the main run's is dropped.

    Every column but the first four and the last comes twice, for the main run with main_run_ before it and for the check:

    testable, size                      From the pair tables. The size is missing where the pair is not testable.
    comparison_pairs, neighbour_pairs   How many reference pairs of each kind are scored.
    change_baseline, change_proposed    Accuracy after less accuracy before.
    verdict      "clear change" with its direction, "no clear change", "not testable", or, for a testable pair of which
                 no sample could be split by week in one of the windows, "not scored".

    `differences` says in words what differs besides the setting, and why: a pair that is not testable, another sample
    size and the cell that sets it, reference pairs lost or gained, samples in fewer folds or in none. It is empty if
    the pair has the same size and the same reference pairs. The posts can still be others, and with a changed window
    or preparation they mostly are.
    """
    runs = [_of_a_run(main_pairs, main_changes, main_reading), _of_a_run(study.pairs, study.changes, study.reading)]
    rows = []
    for case in dict.fromkeys(case for run in runs for case, pair in run.items() if pair["testable"]):
        main, now = (run[case] for run in runs)
        row = {name: now["pair_row"][name] for name in ("joint_list", "re_alliance", "case", "pair")}
        for name in ("testable", "size", "comparison_pairs", "neighbour_pairs", *(f"change_{level}" for level in CLASSIFIERS), "verdict"):
            row |= {f"main_run_{name}": main[name], name: now[name]}
        rows.append(row | {"differences": "; ".join(_differences(main, now, study.results, settings))})
    table = pd.DataFrame(rows)
    return table.astype({name: "Int64" for name in table if name.endswith(("size", "_pairs"))})


def _of_a_run(pairs: pd.DataFrame, changes: pd.DataFrame, reading: pd.DataFrame) -> dict[str, dict]:
    """Allied case -> what one run says of it."""
    found = {}
    for case, of_case in pairs.groupby("case", sort=False):
        pair = of_case[of_case.kind == "allied"].iloc[0]
        read = reading[reading.case == case].set_index("level")
        scored = {kind: set(changes.pair[(changes.case == case) & (changes.kind == kind)]) for kind in ("comparison", "neighbour")}
        if not pair.testable:
            verdict = "not testable"
        elif read.empty:
            verdict = "not scored"
        else:
            verdict = " towards ".join([read.verdict.iloc[0], *[way for way in read.direction[:1] if way != "none"]])
        found[case] = {
            "pair_row": pair, "testable": bool(pair.testable), "size": int(pair["size"]) if pair.testable else pd.NA, "verdict": verdict,
            **{f"{kind}_pairs": len(theirs) if pair.testable else pd.NA for kind, theirs in scored.items()}, "scored": scored,
            "testable_pairs": set(of_case.pair[of_case.testable]),
            **{f"change_{level}": float("nan") if read.empty else read.change[level] for level in CLASSIFIERS}}
    return found


def _differences(main: dict, now: dict, results: pd.DataFrame, settings: Settings) -> list[str]:
    if not now["testable"]:
        return [f"not testable: {now['pair_row'].reason}"]
    said = []
    if not main["testable"]:
        said.append(f"not testable in the main run: {main['pair_row'].reason}")
    elif now["size"] != main["size"]:
        smallest = min(now["pair_row"][cell] for cell in CELLS)
        page, window = next(CELLS[cell] for cell in CELLS if now["pair_row"][cell] == smallest)
        why = f"{now['pair_row'][page]} has {smallest} {window}" if smallest == now["size"] else "every cell holds more, and that is the cap"
        said.append(f"{now['size']} posts sampled instead of {main['size']}: {why}")
    if main["testable"]:
        for kind in ("comparison", "neighbour"):
            lost, gained = main["scored"][kind] - now["scored"][kind], now["scored"][kind] - main["scored"][kind]
            unsplit = lost & now["testable_pairs"]
            if short := len(lost) - len(unsplit):
                said.append(f"{_pairs(short, kind)} lost, with fewer than {now['size']} posts in a cell")
            if unsplit:
                said.append(f"{_pairs(len(unsplit), kind)} lost, whose weeks could not be split")
            if gained:
                said.append(f"{_pairs(len(gained), kind)} gained, with {now['size']} posts in every cell")
    return said + _by_week(now["pair_row"], results, settings)


def _pairs(number: int, kind: str) -> str:
    return f"{number} {kind} pair{'s' * (number != 1)}"


def _by_week(pair: pd.Series, results: pd.DataFrame, settings: Settings) -> list[str]:
    """How many of the pair's own samples have fewer folds than settings.folds, or none. Nothing for a study not blocked by week."""
    if "folds" not in results:
        return []
    said, samples, most = [], settings.samples, settings.folds
    for window in WINDOWS:
        of_pair = results[(results.pair == pair.pair) & (results.window == window) & (results.start == pair[f"{window}_start"])
                          & (results.end == pair[f"{window}_end"]) & (results["size"] == pair["size"])].drop_duplicates("sample")
        if fewer := int((of_pair.folds < most).sum()):
            said.append(f"{fewer} of {samples} samples {window} in fewer than {most} folds")
        if none := samples - len(of_pair):
            said.append(f"{none} of {samples} samples {window} could not be split")
    return said
