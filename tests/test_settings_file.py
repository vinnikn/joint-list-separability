"""The settings file, checked on what the loader gives and on what it refuses."""
from dataclasses import fields

import pytest

from joint_lists.settings import SETTINGS_FILE, load_settings


@pytest.fixture
def edited(tmp_path):
    """Loads a copy of the study's file with one piece of text replaced."""
    def load(old, new):
        text = SETTINGS_FILE.read_text(encoding="utf-8")
        assert text.count(old) == 1, old
        copy = tmp_path / "settings.toml"
        copy.write_text(text.replace(old, new), encoding="utf-8")
        return load_settings(copy)
    return load


def test_the_file_holds_the_values_of_the_methodology_and_the_pilot():
    study = load_settings().study
    assert (study.window_days, study.min_posts, study.cap, study.samples, study.folds) == (45, 15, 25, 100, 5)
    assert (study.min_words, study.cross_post_threshold) == (5, 0.8)
    assert (study.band, study.percentile_method) == ((0.1, 0.9), "linear")
    assert (study.shuffles, study.shuffle_samples) == (1000, 10)
    pilot = study.baseline
    assert (pilot.analyzer, pilot.ngram_range, pilot.sublinear_tf, pilot.min_df, pilot.C, pilot.solver) == (
        "char_wb", (2, 5), True, 2, 10, "liblinear")
    assert (study.non_text.C, study.non_text.solver) == (study.proposed.C, study.proposed.solver) == (1, "lbfgs")
    assert study.language_model.name == "onlplab/alephbert-base"


def test_the_file_holds_the_cases_of_the_first_experiment():
    first = load_settings().first_experiment
    assert first.comparison_pairs == (7, 11, 35) and first.neighbour_pairs == (3, 6, 8, 16)
    assert first.flagged_share == 0.8


def test_each_check_after_the_main_run_changes_one_setting():
    """The five robustness checks, the other language model, and the check that was added after the results were known."""
    file = load_settings()
    changed = {name: {field.name: getattr(settings, field.name) for field in fields(settings)
                      if getattr(settings, field.name) != getattr(file.study, field.name)}
               for name, settings in file.one_change.items()}
    model = changed.pop("DictaBERT")
    assert list(model) == ["language_model"] and model["language_model"].name == "dicta-il/dictabert"
    assert changed == {"unmasked text": {"mask_branding": False}, "30-day windows": {"window_days": 30},
                       "week around the formation date left out": {"days_left_out": 7},
                       "folds blocked by week": {"fold_blocks": "week"}, "cross-posts kept": {"remove_cross_posts": False},
                       "hashtag markers removed": {"hashtag_marker": False}}
    assert file.study.hashtag_marker


@pytest.mark.parametrize("old, new, message", [
    ("folds = 5  ", "# ", r"\[study\] lacks folds"),
    ("folds = 5  ", "fold = 5\nfolds = 5  ", r"\[study\] has the unknown key fold"),
    ("min_df = 2  ", "# ", r"\[study.baseline\] lacks min_df"),
    ("trials = 10_000  ", "# ", r"\[first_experiment\] lacks trials"),
    ("[shuffled_level]", "[shuffled]", r"lacks shuffled_level"),
    ("folds = 5  ", "folds = 5.5  ", r"\[study\] folds must be int"),
    ("folds = 5  ", "folds = true  ", r"\[study\] folds must be int"),
    ("ngram_range = [2, 5]", "ngram_range = [2, 5, 6]", r"\[study.baseline\] ngram_range must be"),
    ("window_days = 30", "window_day = 30", r"30-day windows.*unknown key window_day"),
    ("window_days = 30", "window_days = 30\ncap = 20", r"30-day windows.*one setting"),
    ("window_days = 30", "window_days = 45", r"30-day windows.*one setting"),
])
def test_a_missing_unknown_or_malformed_key_is_refused_by_name(edited, old, new, message):
    with pytest.raises(ValueError, match=message):
        edited(old, new)
