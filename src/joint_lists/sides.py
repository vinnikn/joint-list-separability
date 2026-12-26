"""Each list's side in each election, read from data/sides.csv."""
import csv

from .paths import REPO

SIDES_FILE = REPO / "data" / "sides.csv"


def load_sides() -> dict[str, dict[str, str | None]]:
    """Election -> list -> the candidate it stood with, or None for a list with no side.

    The table follows checks/pm_recommendations.md, which has the sources. A list it does not record is absent.
    """
    sides: dict[str, dict[str, str | None]] = {}
    with SIDES_FILE.open(encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            sides.setdefault(row["election"], {})[row["list"]] = None if row["side"] == "none" else row["side"]
    return sides
