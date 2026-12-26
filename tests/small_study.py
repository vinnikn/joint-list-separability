"""The smallest study the tests run: one pair, one window, and settings small enough for seconds."""
import pandas as pd

from joint_lists.settings import BaselineSettings, LanguageModel, LogisticSettings, Settings

START, END = "2019-01-01", "2019-02-15"

# The pilot's baseline (checks/noise_check.py).
PILOT = BaselineSettings(
    analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, C=10, solver="liblinear")
# scikit-learn's defaults, for the other two.
DEFAULT = LogisticSettings(C=1.0, solver="lbfgs")


def small_settings(**changes) -> Settings:
    return Settings(**{"seed": 1, "samples": 10, "folds": 5, "fold_blocks": "post", "window_days": 45,
                       "days_left_out": 0, "min_posts": 15, "cap": 20, "min_words": 5, "cross_post_threshold": 0.8,
                       "remove_cross_posts": True, "mask_branding": True, "band": (0.1, 0.9), "percentile_method": "linear",
                       "shuffles": 0, "shuffle_samples": 1,
                       "non_text": DEFAULT, "baseline": PILOT, "proposed": DEFAULT,
                       "language_model": LanguageModel("stand-in", "none")} | changes)


class OnePair:
    """A plan with one pair, Alon and Barak if not named, and only the before window filled in."""

    def __init__(self, size, a="Alon", b="Barak", start=START, end=END):
        self.size, self.a, self.b, self.start, self.end = size, a, b, start, end

    def pair_table(self, posts, settings):
        name = f"{self.a} | {self.b}"
        return pd.DataFrame([{
            "case": name, "joint_list": "", "re_alliance": False, "pair": name,
            "kind": "comparison", "testable": True, "same_side": False, "a": self.a, "b": self.b,
            "before_start": pd.Timestamp(self.start), "before_end": pd.Timestamp(self.end),
            "after_start": pd.NaT, "after_end": pd.NaT, "size": self.size}])
