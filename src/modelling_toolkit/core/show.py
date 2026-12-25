"""Print a table in full, in a form that is easy to read."""

from __future__ import annotations

import polars as pl


def show(table: pl.DataFrame, rows: int | None = None) -> None:
    """Print every column and row, where polars would leave some out to fit the screen.

    Args:
        table: any table, such as ``model.terms`` or ``results.ae_by("DrivAge")``.
        rows: print only this many, from the top.
    """
    with pl.Config(
        tbl_cols=-1, tbl_rows=-1, tbl_width_chars=-1, fmt_str_lengths=100,
        tbl_formatting="NOTHING", tbl_cell_numeric_alignment="RIGHT",
        tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True,
        float_precision=3, thousands_separator=",",
    ):  # fmt: skip
        print(table if rows is None else table.head(rows))
    if rows is not None and rows < table.height:
        print(f" and {table.height - rows:,} more rows")
