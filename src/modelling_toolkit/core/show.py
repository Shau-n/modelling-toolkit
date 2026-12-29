"""Print tables in full, in a form that is easy to read, and draw charts beside them."""

from __future__ import annotations

import sys
from typing import Any

import polars as pl


def show(*items: Any, rows: int | None = None) -> None:
    """Print every column and row of a table, or draw a chart. Pass several to see them in order.

    polars would leave some columns and rows out to fit the screen.

    Args:
        items: tables, such as ``model.terms`` or ``results.ae_by("DrivAge")``, and charts, such as
            ``results.plot_lift()``. A chart is drawn in a notebook or a VS Code cell. Elsewhere it
            can only be named, so save it.
        rows: print only this many of each table, from the top.
    """
    if any(isinstance(item, int) for item in items):
        raise TypeError("Name the number of rows, such as show(table, rows=5).")
    for item in items:
        if isinstance(item, pl.DataFrame):
            _print_table(item, rows)
        elif not _draw(item):
            print(item)


def _draw(item: Any) -> bool:
    """Draw the chart if this is a notebook. IPython is loaded there, and not needed elsewhere."""
    ipython = sys.modules.get("IPython")
    if ipython is None or ipython.get_ipython() is None:
        return False
    from IPython.display import display

    display(item)
    return True


def _print_table(table: pl.DataFrame, rows: int | None) -> None:
    with pl.Config(
        tbl_cols=-1, tbl_rows=-1, tbl_width_chars=-1, fmt_str_lengths=100,
        tbl_formatting="NOTHING", tbl_cell_numeric_alignment="RIGHT",
        tbl_hide_dataframe_shape=True, tbl_hide_column_data_types=True,
        float_precision=3, thousands_separator=",",
    ):  # fmt: skip
        print(table if rows is None else table.head(rows))
    if rows is not None and rows < table.height:
        print(f" and {table.height - rows:,} more rows")
