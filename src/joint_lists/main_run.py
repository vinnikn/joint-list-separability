"""The main run: every pair of the study scored inside its windows with the study's settings, and the tables it writes.

Loading, preparing and embedding the posts come first, then the scoring. Each table is written as soon as it is
complete, over the one that was there. An error after the scoring therefore loses no scores, but an error, or a stop, during the scoring or the
shuffling loses everything that step had done: nothing is saved in part.

cross_posts       Every pair and case, testable or not, with its cells, kind and marks, and its cross-post share before
                  and after. This is also the pair table that the scores join.
scores            One row per pair, window, dates, size, level and sample: accuracy and area under the ROC curve. Joins
                  the pair table on pair, window, start, end and size.
changes           Per case, testable pair of every kind and level: separability before and after, the change and its
                  spread, with kind, same_side and re_alliance. The column `before` is how far apart each pair starts.
shuffled_level    Per pair, window, dates and size: the mean of the shuffled-label level, and whether it departs from 50%
                  by more than the settings' pair_tolerance.
shuffled_changes  Per allied pair, shuffle and classifier: the change after shuffling the before and after labels.
left_out          The comparison band of each allied pair without each politician in turn. Its column verdict_changes
                  speaks of the comparison band's direction only and not of the verdict; see reading.leave_one_out.
reading           Per testable allied pair and level: its change, both bands with their widths, where it lies among the
                  shuffled changes, the verdict, and the detection limit of the first experiment. See `with_limits`.
                  The verdict, the detection limit and the false-alarm rate belong to the two classifiers together and
                  are repeated on every level's row. Read them from the baseline and proposed rows; on the shuffled and
                  non_text rows they say nothing of that level.

Leave the code alone until the run has ended: a process that starts later to score would load edited code. All draws derive from the settings' seed, so a second run on the same code
and the same vectors gives the same numbers.
"""
import time
from collections.abc import Callable

import numpy as np
import pandas as pd

from .cross_post_shares import cross_post_shares
from .embedder import language_model
from .outputs import write_table
from .paths import REPO
from .plan import STUDY_PLAN
from .preparation import prepare_as_set
from .raw_posts import load_raw_posts
from .settings import load_settings
from .study import run_study
from .trials import BOTH

PROGRESS_EVERY = 60  # seconds


def main_run(workers: int) -> None:
    """The main run. `workers` is the number of processes that score."""
    say = say_with_time()

    def write(name: str, table: pd.DataFrame, gzip: bool = False) -> None:
        say(f"wrote {write_table(table, f'main_run_{name}', gzip=gzip)}")

    file = load_settings()
    limits = pd.read_csv(REPO / "results/first_experiment_limits.csv")
    raw = load_raw_posts()
    prepared = prepare_as_set(raw, file.study)
    embedder = language_model(file.study.language_model)
    embedder(list(prepared.posts.text))
    say(f"{len(prepared.posts):,} posts prepared and embedded")

    write("cross_posts", cross_post_shares(raw, prepared, STUDY_PLAN, file.study))
    study = run_study(prepared.posts, STUDY_PLAN, file.study, embedder, workers=workers,
                      finished=writer_of_scores(write, file.shuffled_level.pair_tolerance), progress=progress_to(say))
    write("left_out", study.left_out)
    write("reading", with_limits(study.reading, limits))
    say("the main run is finished")


def say_with_time() -> Callable[[str], None]:
    """Prints a text with the minutes since this moment before it."""
    started = time.perf_counter()

    def say(text: str) -> None:
        print(f"[{(time.perf_counter() - started) / 60:5.1f} min] {text}", flush=True)
    return say


def writer_of_scores(write: Callable[..., None], tolerance: float) -> Callable[[str, pd.DataFrame], None]:
    """For run_study's `finished`: hands each table to `write` as soon as it is complete, under the name of its file."""
    def finished(name: str, table: pd.DataFrame) -> None:
        if name == "results":
            write("scores", table, gzip=True)
            write("shuffled_level", shuffled_level(table, tolerance))
        elif name == "changes":
            write("changes", table)
        elif name == "shuffled":
            write("shuffled_changes", table, gzip=True)
    return finished


def shuffled_level(results: pd.DataFrame, tolerance: float) -> pd.DataFrame:
    """The shuffled-label level of every pair and window: means over the samples, and whether accuracy departs from 50%."""
    table = results[results.level == "shuffled"].groupby(["pair", "window", "start", "end", "size"], sort=False).agg(
        accuracy=("accuracy", "mean"), auc=("auc", "mean"), samples=("sample", "size")).reset_index()
    return table.assign(tolerance=tolerance, departs=(table.accuracy - 0.5).abs() > tolerance)


def with_limits(reading: pd.DataFrame, limits: pd.DataFrame) -> pd.DataFrame:
    """The reading table with what the first experiment found for each allied pair's size and numbers of reference pairs.

    detection_limit, false_alarm_rate   Of the full rule, on the trials of both spans.
    limit_comparison_pairs, limit_neighbour_pairs   The numbers of reference pairs of the case that was tried.
    limit_is_for   "this case" if they are the allied pair's own, else "nearest case tried": at the same size, the
                   nearest number of comparison pairs, then the nearest number of neighbour pairs, the smaller if two
                   are as near. The limit is missing if no case was tried at the size.
    """
    tried = limits[(limits.span == BOTH) & (limits.neighbour_pairs > 0) & limits.detection_limit.notna()]
    rows = []
    for pair in reading.itertuples():
        at_size = tried[tried["size"] == pair.size]
        if at_size.empty:
            rows.append((np.nan, np.nan, np.nan, np.nan, "no case tried at this size"))
            continue
        nearest = min(at_size.itertuples(), key=lambda case: (
            abs(case.comparison_pairs - pair.comparison_pairs), abs(case.neighbour_pairs - pair.neighbour_pairs),
            case.comparison_pairs, case.neighbour_pairs))
        same = (nearest.comparison_pairs, nearest.neighbour_pairs) == (pair.comparison_pairs, pair.neighbour_pairs)
        rows.append((nearest.detection_limit, nearest.false_alarm_rate, nearest.comparison_pairs, nearest.neighbour_pairs,
                     "this case" if same else "nearest case tried"))
    columns = ["detection_limit", "false_alarm_rate", "limit_comparison_pairs", "limit_neighbour_pairs", "limit_is_for"]
    return reading.join(pd.DataFrame(rows, columns=columns, index=reading.index))


def progress_to(say: Callable[[str], None]) -> Callable[[str, int, int], None]:
    """Says how far the scoring is, at most once a minute and at the end of each step."""
    last = [time.perf_counter()]

    def progress(what: str, done: int, total: int) -> None:
        if done == total or time.perf_counter() - last[0] >= PROGRESS_EVERY:
            last[0] = time.perf_counter()
            say(f"{what}: {done:,} of {total:,}")
    return progress
