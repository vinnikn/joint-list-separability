"""Write result tables."""
from pathlib import Path

import pandas as pd

from .paths import REPO


def write_table(table: pd.DataFrame, name: str, *, gzip: bool = False, encoding: str = "utf-8") -> Path:
    """Write results/<name>.csv, or results/<name>.csv.gz, in which equal tables are equal files."""
    path = REPO / "results" / f"{name}.csv{'.gz' if gzip else ''}"
    path.parent.mkdir(exist_ok=True)
    table.to_csv(path, index=False, encoding=encoding,
                 compression={"method": "gzip", "mtime": 0, "compresslevel": 9} if gzip else None)
    return path
