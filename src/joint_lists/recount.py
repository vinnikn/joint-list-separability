"""What near-verbatim removal and masking change in the pair table."""
import pandas as pd

KEYS = ["case", "pair", "kind", "joint_list"]
COUNTED = ["a_before", "b_before", "a_after", "b_after", "size", "testable"]


def changes(earlier: pd.DataFrame, now: pd.DataFrame) -> pd.DataFrame:
    """The pairs whose cells, sample size or testability differ between two pair tables, with both values of each.

    A pair measured for an allied pair that is no longer testable is not in the table of now; its cells there are empty.
    """
    both = earlier[KEYS + COUNTED].merge(now[KEYS + COUNTED + ["reason"]].rename(columns={"reason": "reason_now"}),
                                         on=KEYS, how="outer", suffixes=("", "_now"), sort=False)
    gone = both.testable_now.isna()
    both = both.assign(testable_now=both.testable_now.eq(True),
                       reason_now=both.reason_now.mask(gone, "its allied pair is not testable"))
    same = pd.concat([both[column].eq(both[f"{column}_now"]) | both[column].isna() & both[f"{column}_now"].isna()
                      for column in COUNTED], axis=1).all(axis=1)
    columns = [name for column in COUNTED for name in (column, f"{column}_now")]
    return both.loc[~same, KEYS + columns + ["reason_now"]].astype(
        {f"{column}_now": "Int64" for column in COUNTED[:-1]}).reset_index(drop=True)
