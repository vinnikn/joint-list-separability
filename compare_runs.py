"""Compare the result tables of another run with the ones here, table by table.

    uv run python compare_runs.py OTHER/results

OTHER is a second copy of the repository in which a stage was run again (README, "Running the study again"). Every
table that both folders hold is compared value by value. Exit code 1 if a table differs.
"""
import sys
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent / "results"
OTHER = Path(sys.argv[1]).resolve()

differ = 0
names = sorted(file.name for file in OTHER.iterdir() if file.name.endswith((".csv", ".csv.gz")) and (HERE / file.name).exists())
for name in names:
    ours, theirs = (pd.read_csv(folder / name) for folder in (HERE, OTHER))
    if ours.equals(theirs):
        print(f"identical  {name}: {len(ours):,} rows")
        continue
    differ += 1
    if ours.shape != theirs.shape or list(ours.columns) != list(theirs.columns):
        print(f"DIFFERS    {name}: {ours.shape} here, {theirs.shape} there")
        continue
    numbers = ours.select_dtypes("number").columns
    largest = (ours[numbers] - theirs[numbers]).abs().max().max() if len(numbers) else float("nan")
    other = [column for column in ours.columns if column not in numbers and not ours[column].equals(theirs[column])]
    print(f"DIFFERS    {name}: largest difference in a number {largest:.2g}; other columns that differ: {other or 'none'}")
print(f"\n{len(names) - differ} of {len(names)} tables are identical.")
sys.exit(1 if differ else 0)
