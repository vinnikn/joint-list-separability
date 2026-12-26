"""The one entry through which every pair is scored."""
from collections.abc import Callable, Iterator
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from threadpoolctl import threadpool_limits

from . import reading
from .randomness import generator
from .scorer import LEVELS, Embedder, Watch, score
from .settings import Settings

WINDOWS = ("before", "after")
RESULTS = {"pair": str, "window": str, "start": "datetime64[us]", "end": "datetime64[us]", "size": int, "level": str,
           "sample": int, "accuracy": float, "auc": float}
SHUFFLED = {"case": str, "pair": str, "shuffle": int, "level": str, "change": float}


@dataclass(frozen=True)
class Study:
    """What a run gives. `results` has one row per pair, window, level and sample.

    A pair can be scored over several dates and at several sizes, so rows join the pair table on
    pair, window, start, end and size.
    """
    results: pd.DataFrame  # with fold_blocks = "week" also the number of folds, and no row for a sample that cannot be split
    pairs: pd.DataFrame  # the plan's pair table: every pair and case, with the reason where a pair is not testable
    changes: pd.DataFrame  # every testable pair's change, whatever its kind; see reading.changes
    shuffled: pd.DataFrame  # one row per allied pair, shuffle and classifier: the change after shuffling; see _shuffle.
    #                         Empty if the study was run without shuffles.
    reading: pd.DataFrame  # each testable allied pair's change, where it lies and the verdict; see reading.read
    left_out: pd.DataFrame  # the comparison band without each politician; not the verdict; see reading.leave_one_out


def nothing(*_) -> None:
    pass


def run_study(posts: pd.DataFrame, plan, settings: Settings, embedder: Embedder, *, workers: int = 1, shuffle: bool = True,
              finished: Callable[[str, pd.DataFrame], None] = nothing,
              progress: Callable[[str, int, int], None] = nothing) -> Study:
    """Score every testable pair in the plan's pair table in each of its windows, and read the changes.

    `embedder` turns texts into one row of numbers each, for the proposed approach. It is called once, in this process,
    with every distinct text of the posts in the windows, before anything is scored.

    `workers` is the number of processes that score, each on one thread. It is not a setting: the tables are the same
    for any number.

    shuffle=False leaves out the shuffled changes, which take most of a run's time and no part in the verdict. The
    reading table then counts no shuffles and says nothing of where a change lies among them; everything else is the
    same. It is not a setting either: settings.shuffles stays as it is, and is not acted on. The checks after the main
    run use it. With folds blocked by week it has to be False, because shuffling mixes the weeks of both windows.

    A long run can be followed. `finished` is called with the name and the table of results, changes and shuffled, each
    as soon as it is complete, and `progress` with what is being done, how many parts of it are done and how many there are.
    """
    if shuffle and settings.shuffles and settings.fold_blocks == "week":
        raise ValueError("with folds blocked by week there are no shuffled changes: run the study with shuffle=False")
    pairs = plan.pair_table(posts, settings)
    cells = [(cell, *(posts_within(posts, page, cell.start, cell.end) for page in (cell.a, cell.b)))
             for cell in windows_of(pairs[pairs.testable]).itertuples(index=False)]
    vectors = embed_once({text for _, *pages in cells for page in pages for text in page.text}, embedder)
    rows = in_parallel([delayed(score_cell)(cell._asdict(), *pages, vectors_of(pages, vectors), settings)
                        for cell, *pages in cells], workers, "scoring", progress)
    columns = RESULTS | ({"folds": int} if settings.fold_blocks == "week" else {})
    results = pd.DataFrame([row for of_cell in rows for row in of_cell], columns=list(columns)).astype(columns)
    finished("results", results)
    changes = reading.changes(pairs, results)
    finished("changes", changes)
    if shuffle:
        shuffled = _shuffled_changes(posts, pairs, vectors, settings, workers, progress)
        finished("shuffled", shuffled)
    else:
        shuffled = pd.DataFrame(columns=list(SHUFFLED)).astype(SHUFFLED)
    return Study(results, pairs, changes, shuffled, reading.read(changes, settings.band, settings.percentile_method, shuffled),
                 reading.leave_one_out(changes, settings.band, settings.percentile_method))


def in_parallel(tasks: list, workers: int, what: str, progress: Callable[[str, int, int], None]) -> Iterator:
    """What each task gives, in the order of the tasks."""
    for number, done in enumerate(Parallel(n_jobs=workers, return_as="generator")(tasks), 1):
        progress(what, number, len(tasks))
        yield done


def score_cell(cell: dict, posts_a: pd.DataFrame, posts_b: pd.DataFrame, vectors: dict[str, np.ndarray],
               settings: Settings, levels: tuple[str, ...] = LEVELS, watch: Watch | None = None) -> list[dict]:
    """Every sample of one pair in one window. What is drawn depends on the seed and on `where` alone. For `levels` and
    `watch` see scorer.score."""
    where = {name: cell[name] for name in ("pair", "window", "start", "end", "size")}
    rows = []
    with threadpool_limits(1):
        for sample in range(settings.samples):
            rng = generator(settings.seed, *where.values(), sample)
            scores = score(posts_a, posts_b, cell["size"], settings, lambda texts: np.array([vectors[t] for t in texts]), rng,
                           levels, watch)
            rows += [where | {"sample": sample} | row for row in scores]
    return rows


def _shuffled_changes(posts: pd.DataFrame, pairs: pd.DataFrame, vectors: dict[str, np.ndarray], settings: Settings,
                      workers: int, progress: Callable[[str, int, int], None]) -> pd.DataFrame:
    """Every testable allied pair's changes after shuffling. The posts are those of its cells, already scored above."""
    allied = pairs[pairs.testable & (pairs.kind == "allied")].dropna(subset=["before_start", "after_start"])
    tasks = []
    for pair in allied.itertuples(index=False):
        cells = [[posts_within(posts, page, getattr(pair, f"{window}_start"), getattr(pair, f"{window}_end"))
                  for window in WINDOWS] for page in (pair.a, pair.b)]
        of_pair = pair._asdict(), cells, vectors_of([cell for page in cells for cell in page], vectors), settings
        tasks += [delayed(_shuffle)(*of_pair, number) for number in range(settings.shuffles)]
    rows = [row for of_shuffle in in_parallel(tasks, workers, "shuffling", progress) for row in of_shuffle]
    return pd.DataFrame(rows, columns=list(SHUFFLED)).astype(SHUFFLED)


def _shuffle(pair: dict, cells: list[list[pd.DataFrame]], vectors: dict[str, np.ndarray], settings: Settings,
             number: int) -> list[dict]:
    """One change of an allied pair whose posts have had their before and after labels shuffled within each politician.

    `cells` holds each politician's before posts and after posts. Each politician's posts keep their author and are dealt
    out anew to two cells of the same sizes. Both windows are then sampled and scored as the real ones are, at the
    pair's size, on the two classifiers only.

    The change is a mean over settings.shuffle_samples samples, and the observed change one over settings.samples. If
    the shuffles have fewer, their changes scatter more than the observed change would by chance. The observed change
    then lies less far out among them than it would with equal numbers, so the comparison errs towards calling a change
    ordinary. With more samples it would err the other way.
    """
    dates = [pair[f"{window}_{end}"] for window in WINDOWS for end in ("start", "end")]
    rng = generator(settings.seed, "shuffle", pair["pair"], *dates, pair["size"], number)
    dealt = []
    for before, after in cells:
        both = pd.concat([before, after])
        order = rng.permutation(len(both))
        dealt.append((both.iloc[order[:len(before)]], both.iloc[order[len(before):]]))
    accuracy = {window: dict.fromkeys(reading.CLASSIFIERS, 0.0) for window in WINDOWS}
    with threadpool_limits(1):
        for window, *pages in zip(WINDOWS, *dealt):
            for _ in range(settings.shuffle_samples):
                for row in score(*pages, pair["size"], settings, lambda texts: np.array([vectors[t] for t in texts]), rng,
                                 reading.CLASSIFIERS):
                    accuracy[window][row["level"]] += row["accuracy"] / settings.shuffle_samples
    return [{"case": pair["case"], "pair": pair["pair"], "shuffle": number, "level": level,
             "change": accuracy["after"][level] - accuracy["before"][level]} for level in reading.CLASSIFIERS]


def windows_of(pairs: pd.DataFrame) -> pd.DataFrame:
    """One row per pair, window, dates and size, however many cases it occurs in. A window without dates is left out."""
    windows = pd.concat([
        pairs[["pair", "a", "b", "size"]].assign(
            window=window, start=pairs[f"{window}_start"], end=pairs[f"{window}_end"])
        for window in WINDOWS])
    return windows.dropna(subset=["start", "end"]).drop_duplicates()


def posts_within(posts: pd.DataFrame, page: str, start, end) -> pd.DataFrame:
    """The page's posts from `start` up to but not including `end`, in an order that does not depend on the table's."""
    return posts[(posts.page == page) & (posts.time >= start) & (posts.time < end)].sort_values("post_id")


def vectors_of(pages: list[pd.DataFrame], vectors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The vectors of these posts' texts alone, to send to a worker."""
    return {text: vectors[text] for page in pages for text in page.text}


def embed_once(texts: set[str], embedder: Embedder) -> dict[str, np.ndarray]:
    """The vector of every text, each computed once."""
    ordered = sorted(texts)
    return dict(zip(ordered, np.asarray(embedder(ordered)))) if ordered else {}
