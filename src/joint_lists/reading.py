"""From scores to changes, and from changes to what is read off them.

Four steps, each a function of tables alone, so that each can be used without running a study:

changes  Every pair's change in each case, from the pair table and the scores.
against  Where each allied pair's change lies against the band of the reference pairs of one kind in its case.
read     The reading table: the allied pairs' changes with what `against` says of them, and the verdict.
leave_one_out  The comparison band again with each politician left out in turn. The neighbour band is not made again.

`against` needs only the columns case, kind, level and change. Its parts `bands`, `place` and `direction`, and
`clear_direction`, which gives the verdict, work on whole columns, for a caller that tries many changes against the
same bands.
"""
import numpy as np
import pandas as pd

CLASSIFIERS = ("baseline", "proposed")  # the levels that must agree

_PAIR = ["case", "joint_list", "re_alliance", "kind", "pair", "a", "b", "same_side", "size"]
LEFT_OUT = ["case", "level", "left_out", "low", "high", "width", "pairs", "place", "direction", "verdict_changes"]


def changes(pairs: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """One row per case, pair and level, for every testable pair of every kind that is scored in both windows.

    before, after  Mean accuracy over the samples in each window.
    change         after less before. Below zero, the two politicians became harder to tell apart.
    spread         The standard deviation, over the samples, of one sample's change: the accuracy of an after sample
                   less that of the before sample with the same number. The two are drawn independently.

    The spread reflects sampling only: how much a change depends on which of the pair's posts were drawn and how they
    were split into folds. It is not the uncertainty of the mean change and says nothing of how much the change would
    differ had the politicians written other posts, so it takes no part in the reading. It is smallest where a cell
    holds hardly more posts than are drawn, because the samples are then nearly the same posts. With a single sample it
    is missing.

    The columns that start with auc_ say the same of the area under the ROC curve.
    """
    samples = pairs.loc[pairs.testable, ["case", "pair", "size", "before_start", "before_end", "after_start", "after_end"]]
    for window, also_on in (("before", []), ("after", ["level", "sample"])):
        scores = results[results.window == window].drop(columns="window").rename(columns={
            "start": f"{window}_start", "end": f"{window}_end", "accuracy": window, "auc": f"auc_{window}"})
        samples = samples.merge(scores, on=["pair", "size", f"{window}_start", f"{window}_end", *also_on])
    samples = samples.assign(change=samples.after - samples.before, auc_change=samples.auc_after - samples.auc_before)
    means = samples.groupby(["case", "pair", "level"], sort=False).agg(**{
        f"{of}{name}": (f"{of}{column}", how) for of in ("", "auc_") for name, column, how in (
            ("before", "before", "mean"), ("after", "after", "mean"), ("change", "change", "mean"),
            ("spread", "change", "std"))})
    return pairs[_PAIR].merge(means.reset_index(), on=["case", "pair"])


def read(changes: pd.DataFrame, band: tuple[float, float], percentile_method: str, shuffled: pd.DataFrame | None = None) -> pd.DataFrame:
    """The reading table: one row per testable allied pair and level, its change and where that lies.

    comparison_, neighbour_  The columns of `against`, for the pairs of that kind in the pair's case.
    direction                That of a clear change, "convergence" or "divergence", else "none"; see `clear_direction`.
    verdict                  "clear change" or "no clear change". The latter is not a finding of no change. It is also
                             the verdict where a band is missing, and then that band's place says "no band".

    shuffles                 The number of shuffled changes in `shuffled`, a table of case, level and change.
    share_shuffled_below     The share of them that lie below the observed change, a tie counting half; see
                             `share_below`. Missing on a level that was not shuffled.

    The shuffled changes take no part in the verdict. Direction and verdict belong to the case and are repeated on each of its levels.
    """
    table = changes[changes.kind == "allied"].drop(columns="kind")
    for kind in ("comparison", "neighbour"):
        table = table.join(against(changes, kind, band, percentile_method).add_prefix(f"{kind}_"), on=["case", "level"])
    table["direction"] = clear_direction(table.comparison_direction, table.neighbour_direction)
    table["verdict"] = np.where(table.direction == "none", "no clear change", "clear change")
    of = {} if shuffled is None else {key: group.to_numpy() for key, group in shuffled.groupby(["case", "level"]).change}
    among = [of.get(key, np.array([])) for key in zip(table.case, table.level)]
    table["shuffles"] = [len(group) for group in among]
    table["share_shuffled_below"] = [share_below(change, group) for change, group in zip(table.change, among)]
    return table.reset_index(drop=True)


def leave_one_out(changes: pd.DataFrame, band: tuple[float, float], percentile_method: str) -> pd.DataFrame:
    """Each allied pair's change against its comparison pairs less those of one politician, for each politician in them.

    One row per case, politician left out and level, with the columns of `against`. verdict_changes says whether the
    direction in which the change lies outside the comparison band differs from the one with every pair in. Where no
    pair is left there is no band, so a change that lay outside it no longer does.

    Despite its name, verdict_changes speaks of the comparison band's direction only. The verdict also asks for a change
    outside the neighbour band, which is not made again here. So a change that comes to lie outside the comparison band
    is not by that a clear change: `read` has the neighbour band to set beside it.
    """
    tables = []
    for case, of_case in changes.groupby("case", sort=False):
        whole = against(of_case, "comparison", band, percentile_method).direction
        comparison = of_case[of_case.kind == "comparison"]
        for politician in sorted({*comparison.a, *comparison.b}):
            theirs = (of_case.kind == "comparison") & ((of_case.a == politician) | (of_case.b == politician))
            rest = against(of_case[~theirs], "comparison", band, percentile_method)
            tables.append(rest.assign(left_out=politician, verdict_changes=rest.direction != whole).reset_index())
    return pd.concat(tables, ignore_index=True)[LEFT_OUT] if tables else pd.DataFrame(columns=LEFT_OUT)


def against(changes: pd.DataFrame, kind: str, band: tuple[float, float], percentile_method: str) -> pd.DataFrame:
    """Each allied pair's change against the pairs of `kind` in its case. One row per case and level.

    low, high, width  The band and how wide it is. Missing where the case has no pair of that kind.
    pairs             The number of pairs the band rests on.
    place             "below", "inside" or "above" the band, or "no band" where the case has no pair of that kind.
    direction         "convergence" if the change lies below the band on both classifiers, "divergence" if above on both,
                      else "none". It belongs to the case and is repeated on each of its levels.
    """
    allied = changes[changes.kind == "allied"].set_index(["case", "level"]).change
    found = bands(changes[changes.kind == kind], band, percentile_method).reindex(allied.index)
    found.insert(2, "width", found.high - found.low)
    found["pairs"] = found.pairs.fillna(0).astype(int)
    found["place"] = place(allied, found.low, found.high)
    by_level = found.place.unstack("level").reindex(columns=CLASSIFIERS)
    of_case = pd.Series(direction(*(by_level[level] for level in CLASSIFIERS)), index=by_level.index)
    return found.assign(direction=of_case.reindex(found.index.get_level_values("case")).to_numpy())


def bands(changes: pd.DataFrame, band: tuple[float, float], percentile_method: str) -> pd.DataFrame:
    """The middle of the changes in each case and level, between the two shares in `band`: low, high, pairs.

    The study's band is the middle 80%, from the 10th to the 90th percentile.
    """
    groups = changes.groupby(["case", "level"], sort=False).change
    rows = {key: (*np.quantile(group, band, method=percentile_method), len(group)) for key, group in groups}
    index = pd.MultiIndex.from_tuples(rows, names=["case", "level"])
    return pd.DataFrame(list(rows.values()), index=index, columns=["low", "high", "pairs"])


def place(change, low, high) -> np.ndarray:
    """Where each change lies against its band. On the edge is inside."""
    return np.select([change < low, change > high, low <= high], ["below", "above", "inside"], default="no band")


def direction(baseline, proposed) -> np.ndarray:
    """The direction in which a change lies outside a band on both classifiers, from its place on each."""
    return np.select([(baseline == "below") & (proposed == "below"), (baseline == "above") & (proposed == "above")],
                     ["convergence", "divergence"], default="none")


def clear_direction(*directions) -> np.ndarray:
    """The direction of a clear change: the one in which it lies outside every band, else "none".

    `directions` holds one column per kind of reference pair, as `direction` gives it. A missing band has the direction
    "none", so without it no change is clear. To leave a kind out of the rule, leave out its column.
    """
    first, *others = map(np.asarray, directions)
    return np.where(np.logical_and.reduce([first == other for other in (first, *others)]), first, "none")


def share_below(change: float, shuffled: np.ndarray) -> float:
    """The share of the shuffled changes that lie below `change`. A tie counts half. Missing if there are none.

    Near 0, hardly any shuffle gave so low a change; near 1, hardly any gave so high a one; about 0.5, the change is
    like those that chance gives. It is a description and not a significance test. Changes that are equal can differ in
    their last digits, so differences are rounded first.
    """
    gaps = np.round(change - shuffled, 9)
    return float(np.mean((gaps > 0) + 0.5 * (gaps == 0))) if len(gaps) else np.nan
