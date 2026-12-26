"""The trials of the first experiment: how large a change the reading rule flags, and how often it does so for nothing.

What a trial is, fixed before any number was seen:

- All its pairs come from one span, as the reference pairs of a real case share their dates.
- The stand-in is drawn at random from all usable pairs of the spans that can supply the case. The neighbour pairs are
  drawn from the other same-side pairs of its span, and the comparison pairs from all the pairs left in it. No pair is
  drawn twice in one trial. The neighbour pairs are drawn before the comparison pairs so that these cannot use them up;
  this makes every choice of different pairs equally likely.
- A span can supply a case if it has enough pairs whatever the stand-in is. The stand-in may be a same-side pair, so K
  neighbour pairs need K + 1 same-side pairs, and C comparison pairs with them need C + K + 1 pairs in all. A case that
  no span can supply is reported with the numbers there are, and no rule is relaxed to fill it.
- A planted change lowers (or, for divergence, raises) the stand-in's change by the same amount on both classifiers.
  Every planted size is tried on the same trials.
- With no planted change, any clear change is a false alarm. With one, only a clear change in its direction counts.
- The detection limit is the smallest planted change flagged in at least `flagged_share` of the trials. If the largest
  is not, there is no number.

The draws derive from the settings' seed, the case and the spans that supply it. Two rows of the table that rest on the
same spans therefore rest on the same trials.
"""
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import reading
from .randomness import generator
from .settings import FirstExperiment, Settings

BOTH = "both"
LIMITS = ["span", "size", "comparison_pairs", "neighbour_pairs", "detection_limit", "false_alarm_rate",
          "false_alarm_rate_convergence", "false_alarm_rate_divergence", "trials", "supplied_by", "usable_pairs",
          "same_side_pairs", "politicians", "note"]
CASE = LIMITS[:4]


@dataclass(frozen=True)
class Trials:
    """`span` is "both" for the main table, whose trials come from every span that can supply the case, or one span.

    limits  One row per span, size, number of comparison pairs and number of neighbour pairs, 0 for the rule without
            them. usable_pairs, same_side_pairs and politicians count what the trials drew from, in the spans named in
            supplied_by; a pair usable in two spans counts twice, a politician once.
    shares  For each case that was tried and each planted size: `flagged`, the share of trials with a clear change in the
            planted direction, and `any_clear_change`, the share with one in either.
    """
    limits: pd.DataFrame
    shares: pd.DataFrame


def run_trials(pairs: pd.DataFrame, sizes: Iterable[int], experiment: FirstExperiment, settings: Settings, *,
               workers: int = 1) -> Trials:
    """Every case at each sample size in `sizes`.

    `pairs` has one row per usable pair, span and size: span (its first day, as text), size, pair, a, b, same_side and
    the change on each classifier.
    """
    pairs = pairs.sort_values(["span", "size", "pair"], ignore_index=True)
    spans = [first.isoformat() for first, _ in experiment.spans]
    rows, tasks = [], {}
    for scope in (BOTH, *spans):
        for size in sizes:
            for neighbours in (0, *experiment.neighbour_pairs):
                for comparisons in experiment.comparison_pairs:
                    within = {span: pairs[(pairs["span"] == span) & (pairs["size"] == size)]
                              for span in spans if scope in (BOTH, span)}
                    lacking = {span: _lacks(span, of_span, comparisons, neighbours) for span, of_span in within.items()}
                    supply = tuple(span for span in within if not lacking[span])
                    key = (int(size), comparisons, neighbours, supply)
                    pool = pd.concat([within[span] for span in supply]) if supply else pairs.iloc[:0]
                    if supply:
                        tasks[key] = delayed(_shares)(pool, comparisons, neighbours, experiment, settings, key)
                    rows.append((key, {
                        "span": scope, "size": size, "comparison_pairs": comparisons, "neighbour_pairs": neighbours,
                        "supplied_by": " and ".join(supply), "usable_pairs": len(pool),
                        "same_side_pairs": int(pool.same_side.sum()), "politicians": len({*pool.a, *pool.b}),
                        "trials": experiment.trials if supply else 0, "note": "; ".join(filter(None, lacking.values()))}))
    done = dict(zip(tasks, Parallel(n_jobs=workers)(tasks.values())))
    limits = [row | _limit(done[key], experiment, row["note"]) if key in done else row for key, row in rows]
    shares = [done[key].assign(**{name: row[name] for name in CASE}) for key, row in rows if key in done]
    return Trials(pd.DataFrame(limits).reindex(columns=LIMITS),
                  pd.concat(shares, ignore_index=True)[[*CASE, "planted", "flagged", "any_clear_change"]] if shares
                  else pd.DataFrame(columns=[*CASE, "planted", "flagged", "any_clear_change"]))


def _lacks(span: str, of_span: pd.DataFrame, comparisons: int, neighbours: int) -> str:
    """Why the pairs of one span cannot supply the case, or "" if they can."""
    same_side, needed = int(of_span.same_side.sum()), comparisons + neighbours + 1
    faults = [f"{len(of_span)} usable, {needed} needed"] if len(of_span) < needed else []
    if neighbours and same_side < neighbours + 1:
        faults.append(f"{same_side} same-side, {neighbours + 1} needed")
    return f"too few pairs in {span}: {', '.join(faults)}" if faults else ""


def _shares(pool: pd.DataFrame, comparisons: int, neighbours: int, experiment: FirstExperiment, settings: Settings,
            identity: tuple) -> pd.DataFrame:
    """The share of trials of one case with a clear change, at each planted size."""
    rng = generator(settings.seed, "trials", *identity)
    span, same_side = pool["span"].to_numpy(), pool.same_side.to_numpy(dtype=bool)
    stand_in = rng.integers(len(pool), size=experiment.trials)
    free = span[stand_in][:, None] == span
    free[np.arange(experiment.trials), stand_in] = False
    neighbour = _draw(free & same_side, neighbours, rng)
    np.put_along_axis(free, neighbour, False, axis=1)
    comparison = _draw(free, comparisons, rng)

    steps = round(experiment.planted_largest / experiment.planted_step)
    planted = np.round(np.arange(steps + 1) * experiment.planted_step, 10)
    sign = {"convergence": -1, "divergence": 1}[experiment.planted_direction]
    change = {level: pool[level].to_numpy() for level in reading.CLASSIFIERS}
    sets = [drawn for drawn, number in ((comparison, comparisons), (neighbour, neighbours)) if number]
    bands = [_bands(change, drawn, settings) for drawn in sets]
    rows = []
    for size in planted:
        directions = [reading.direction(*(reading.place(change[level][stand_in] + sign * size, *band[level])
                                          for level in reading.CLASSIFIERS)) for band in bands]
        clear = reading.clear_direction(*directions)
        rows.append({"planted": size, "flagged": np.mean(clear == experiment.planted_direction),
                     "any_clear_change": np.mean(clear != "none"), "convergence": np.mean(clear == "convergence"),
                     "divergence": np.mean(clear == "divergence")})
    return pd.DataFrame(rows)


def _draw(free: np.ndarray, number: int, rng: np.random.Generator) -> np.ndarray:
    """In each row, `number` different columns among those that are free, each choice equally likely."""
    return np.argsort(np.where(free, rng.random(free.shape), 2.0), axis=1)[:, :number]


def _bands(change: dict[str, np.ndarray], drawn: np.ndarray, settings: Settings) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The low and high end of the band of each trial's drawn pairs, on each classifier."""
    trial = np.repeat(np.arange(len(drawn)), drawn.shape[1])
    found = {}
    for level in reading.CLASSIFIERS:
        table = pd.DataFrame({"case": trial, "level": level, "change": change[level][drawn.ravel()]})
        band = reading.bands(table, settings.band, settings.percentile_method)
        found[level] = band.low.to_numpy(), band.high.to_numpy()
    return found


def _limit(shares: pd.DataFrame, experiment: FirstExperiment, note: str) -> dict:
    """The detection limit and the false-alarm rates that the shares of one case give."""
    nothing, tried = shares.iloc[0], shares.iloc[1:]
    found = tried[tried.flagged >= experiment.flagged_share]
    if found.empty:
        note = "; ".join(filter(None, [
            f"not reached: {tried.flagged.iloc[-1]:.1%} flagged at {experiment.planted_largest}", note]))
    return {"detection_limit": np.nan if found.empty else found.planted.iloc[0], "false_alarm_rate": nothing.any_clear_change,
            "false_alarm_rate_convergence": nothing.convergence, "false_alarm_rate_divergence": nothing.divergence, "note": note}
