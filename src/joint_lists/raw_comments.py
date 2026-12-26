"""Read the raw comments. The dataset is only ever read, never written to, and no account leaves here by its identifier.

Which files. Each month is a CSV, either the file itself or a folder of the same name that holds it, and larger months are
cut into parts. The zip beside each is a byte copy of it and is not read. April 2019 is there whole and in two parts, which
together are the whole, so a month that is there whole is read whole and its parts are left. A comment is known by its
Comment_ID and counts once.

Accounts. An account is a Publisher_ID. Here each becomes a running number, so that no identifier can reach a table or
an error message later on; names and texts are not read at all. A comment without a Publisher_ID gets the number NONE.
"""
import re
from pathlib import Path

import duckdb
import pandas as pd

from .paths import dataset_dir

NONE = -1
_NAME = re.compile(r"comments_(\d{4}_\d{2})(_part\d+)?\.csv")


def comment_files(dataset: Path | None = None) -> list[Path]:
    """The CSV files that hold every comment once."""
    months: dict[str, dict[str, Path]] = {}
    for path in sorted((Path(dataset or dataset_dir()) / "comments").iterdir()):
        if name := _NAME.fullmatch(path.name):
            months.setdefault(name[1], {})[name[2] or ""] = path / path.name if path.is_dir() else path
    return [path for parts in months.values() for path in ([parts[""]] if "" in parts else parts.values())]


def load_comments(dataset: Path | None = None) -> pd.DataFrame:
    """One row per comment: page, time and account, the running number of who wrote it or NONE."""
    files = [str(path) for path in comment_files(dataset)]
    try:
        with duckdb.connect(config={"threads": 1}) as connection:
            raw = connection.execute(
                """SELECT DISTINCT ON (Comment_ID) PageName AS page,
                          try_strptime(Date, '%b %d, %Y @ %H:%M:%S.%g') AS time, nullif(trim(Publisher_ID), '') AS account
                   FROM read_csv(?, header=true, all_varchar=true, union_by_name=true, delim=',', quote='"', escape='"')
                   ORDER BY Comment_ID, time""", [files]).df()
    except duckdb.Error as error:
        kind = type(error).__name__
    else:
        if unread := int(raw.time.isna().sum()):
            raise ValueError(f"{unread} comments have a date that cannot be read")
        return raw.assign(account=pd.factorize(raw.account)[0])  # a missing one becomes -1
    # Raised out here because DuckDB's own message quotes the line at fault, with the account and the text.
    raise ValueError(f"the comment files cannot be read ({kind})")
