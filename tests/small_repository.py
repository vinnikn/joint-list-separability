"""A temporary folder in which the commands run: the settings with fewer samples, the branding list, the side table and
the first experiment's tables."""
import shutil
from pathlib import Path

from joint_lists.paths import REPO

SMALL = {"samples = 100 ": "samples = 2 ", "shuffles = 1_000 ": "shuffles = 3 "}
INPUTS = ("settings.toml", "data/branding.csv", "data/sides.csv",
          *(f"results/first_experiment_{name}.csv" for name in ("limits", "planted", "scores", "shuffled")))


def make_repository(root: Path) -> None:
    for folder in ("data", "results"):
        (root / folder).mkdir()
    for name in INPUTS:
        shutil.copy(REPO / name, root / name)
    settings = (root / "settings.toml").read_text(encoding="utf-8")
    for old, new in SMALL.items():
        assert old in settings
        settings = settings.replace(old, new)
    (root / "settings.toml").write_text(settings, encoding="utf-8")
