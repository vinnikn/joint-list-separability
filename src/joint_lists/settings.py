"""The settings of the study, read from settings.toml, which says where each value comes from.

A few fixed values are constants in the code and not in that file: the length of the character n-grams by which
near-verbatim copies are found (GRAM in cross_posts.py), the number of tokens a language model reads of a text (MAX_TOKENS
in embedder.py), and how much the error analysis lists (FEATURES, EXAMPLES and TO_READ in error_analysis.py).

No field has a default and the loader refuses missing and unknown keys, so none is set without being seen. The one
exception is hashtag_marker, and the check in ADDED_LATER that changes it. Both were added after the main run and its checks
had been read, when the file was already fixed.
"""
import tomllib
from dataclasses import MISSING, dataclass, fields, is_dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any, get_args, get_origin, get_type_hints

from .paths import REPO

SETTINGS_FILE = REPO / "settings.toml"

# A check that was thought of after the results were known, in the form of a [one_change] table. Its result is reported beside
# the main run's and never in its place.
ADDED_LATER = {"hashtag markers removed": {"hashtag_marker": False}}


@dataclass(frozen=True)
class BaselineSettings:
    """TF-IDF over character n-grams with logistic regression, in scikit-learn's terms."""
    analyzer: str
    ngram_range: tuple[int, int]
    sublinear_tf: bool
    min_df: int
    C: float
    solver: str


@dataclass(frozen=True)
class LogisticSettings:
    """Logistic regression, in scikit-learn's terms."""
    C: float
    solver: str


@dataclass(frozen=True)
class LanguageModel:
    """A model on Hugging Face."""
    name: str
    revision: str  # the full commit hash


@dataclass(frozen=True)
class Settings:
    """What a run of the study needs: the table [study] of the file."""
    seed: int
    samples: int  # samples drawn per pair and window
    folds: int
    fold_blocks: str  # what is kept together in one fold: "post" or "week"
    window_days: int  # days on each side of a formation date
    days_left_out: int  # days next to the formation date, on each side, whose posts are not used
    min_posts: int  # posts an allied pair needs in each of its four cells to be testable
    cap: int  # the largest sample size, in posts per politician
    min_words: int  # a post with fewer words is dropped
    cross_post_threshold: float  # the overlap of five-gram sets from which two texts are nearly the same
    remove_cross_posts: bool
    mask_branding: bool
    band: tuple[float, float]  # the ends of a band, as shares of the reference pairs' changes that lie below them
    percentile_method: str  # how numpy.quantile interpolates the ends of a band, for example "linear"
    shuffles: int  # times each allied pair's before and after labels are shuffled
    shuffle_samples: int  # samples drawn per window in each shuffle; may be fewer than `samples`
    non_text: LogisticSettings
    baseline: BaselineSettings
    proposed: LogisticSettings
    language_model: LanguageModel  # whose vectors the proposed approach uses
    hashtag_marker: bool = True  # whether a masked hashtag leaves its placeholder in the text; not in the file, see above


@dataclass(frozen=True)
class FirstExperiment:
    """The detection limit and the false-alarm rate, measured around mock dates."""
    spans: tuple[tuple[date, date], ...]  # the development spans: first day, and the day after the last
    trials: int  # per case
    comparison_pairs: tuple[int, ...]  # the sizes of a trial's comparison set
    neighbour_pairs: tuple[int, ...]  # the sizes of a trial's neighbour set
    planted_direction: str  # "convergence" or "divergence"
    planted_step: float  # the planted changes are 0, one step, two steps and so on up to planted_largest
    planted_largest: float
    flagged_share: float  # the share of trials from which a planted change counts as detected


@dataclass(frozen=True)
class ShuffledLevel:
    """How far the shuffled-label level may lie from an accuracy of 0.5, on either side."""
    tolerance: float  # of the mean over all pairs, windows and samples of the first experiment, at each sample size
    pair_tolerance: float  # of one pair's mean over its samples in one window; beyond it the main run flags the pair


@dataclass(frozen=True)
class CommenterOverlap:
    hyperactive_share: float  # the share of accounts, by number of comments, that is removed


@dataclass(frozen=True)
class SettingsFile:
    study: Settings  # the main run's settings
    one_change: dict[str, Settings]  # name of a check after the main run -> its settings: the main run's but for one. With ADDED_LATER
    first_experiment: FirstExperiment
    shuffled_level: ShuffledLevel
    commenter_overlap: CommenterOverlap


def load_settings(file: Path = SETTINGS_FILE) -> SettingsFile:
    """The settings file. A missing, unknown or malformed key is an error that names it."""
    with file.open("rb") as content:
        tables = tomllib.load(content)
    _same_keys(SettingsFile, tables, file.name)
    checks = tables.pop("one_change") | ADDED_LATER
    study = _read(Settings, tables["study"], "[study]")
    return SettingsFile(
        study=study, one_change={name: _with_one_change(study, change, f"[one_change.{name}]") for name, change in checks.items()},
        **{name: _read(kind, tables[name], f"[{name}]") for name, kind in get_type_hints(SettingsFile).items()
           if name not in ("study", "one_change")})


def _with_one_change(study: Settings, change: dict, where: str) -> Settings:
    kinds = get_type_hints(Settings)
    if unknown := change.keys() - kinds.keys():
        raise ValueError(f"{where} has the unknown key {', '.join(sorted(unknown))}")
    changed = replace(study, **{key: _read(kinds[key], value, f"{where} {key}") for key, value in change.items()})
    if len(change) != 1 or changed == study:
        raise ValueError(f"{where} must change exactly one setting of [study]")
    return changed


def _read(kind: Any, value: Any, where: str) -> Any:
    """The value as the type a field declares."""
    if is_dataclass(kind) and isinstance(value, dict):
        _same_keys(kind, value, where)
        inside = where.removesuffix("]")
        return kind(**{key: _read(part, value[key], f"{inside}.{key}]" if is_dataclass(part) else f"{where} {key}")
                       for key, part in get_type_hints(kind).items() if key in value})
    if get_origin(kind) is tuple and isinstance(value, list):
        parts = get_args(kind)
        if parts[-1] is ...:
            parts = parts[:1] * len(value)
        if len(parts) == len(value):
            return tuple(_read(part, item, where) for part, item in zip(parts, value))
    if kind is float and type(value) is int:
        return float(value)
    if type(value) is not kind:
        raise ValueError(f"{where} must be {getattr(kind, '__name__', kind) if get_origin(kind) is None else kind}, not {value!r}")
    return value


def _same_keys(kind: type, table: dict, where: str) -> None:
    known = {field.name for field in fields(kind) if field.default is MISSING}
    if missing := known - table.keys():
        raise ValueError(f"{where} lacks {', '.join(sorted(missing))}")
    if unknown := table.keys() - known:
        raise ValueError(f"{where} has the unknown key {', '.join(sorted(unknown))}")
