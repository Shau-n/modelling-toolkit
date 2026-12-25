"""Reserves in words, for someone who has to defend or challenge them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from modelling_toolkit.reserving.estimate import Reserves

_MEANING = {
    "chain_ladder": "Cost so far grows as it did in the past. It trusts what has happened to each "
    "period, however little that is.",
    "average_cost": "The final number of claims, times what a claim has cost on average at each "
    "age. It does not react if one period's claims are cheaper or dearer than usual.",
    "bornhuetter_ferguson": "Cost to come follows exposure and the expected cost. It does not "
    "react to how a period has gone so far.",
    "bayesian": "Cost grows as it did in the past, but it may be speeding up or slowing down, and "
    "neighbouring periods may be high or low together.",
}
_CLOSE = 0.02


def explain_reserves(reserves: Reserves) -> str:
    rows = reserves.summary.to_dicts()
    parts = [f"What each method did with {reserves.basis} cost for {reserves.triangles.name!r}:"]
    for row in rows:
        line = f"- {row['method']}, {row['reserve']:,.0f}. {_MEANING[row['method']]}"
        if row["ae"] is not None:
            line += f" {_judge(row['ae'])}"
        parts.append(line)
    if len(rows) > 1:
        parts += ["", _why_they_differ(reserves)]
    if reserves.simulated:
        parts += ["", _describe_range(reserves)]
    if reserves.notes:
        parts += ["", "Also:", *(f"- {note}" for note in reserves.notes)]
    return "\n".join(parts)


def _judge(ratio: float) -> str:
    recent = "In the latest periods, actual cost was"
    if abs(ratio - 1) < _CLOSE:
        return f"{recent} close to what it expected."
    way = "above" if ratio > 1 else "below"
    return f"{recent} {abs(ratio - 1):.0%} {way} what it expected."


def _why_they_differ(reserves: Reserves) -> str:
    totals = dict(reserves.summary.select("method", "reserve").iter_rows())
    low, high = min(totals, key=totals.get), max(totals, key=totals.get)
    gap = totals[high] - totals[low]
    if totals[low] <= 0 or gap / totals[low] < _CLOSE:
        return "Why they differ: they hardly do. That is reassuring, but they share the same data."
    table = reserves.by_origin
    each = (table[high] - table[low]).to_numpy()
    place = int(np.argmax(each))
    text = (
        f"Why they differ: {high} is {gap / totals[low]:.0%} above {low}. The largest part, "
        f"{each[place]:,.0f}, is from {table['origin'][place]}"
    )
    developed = table["developed"][place]
    if 0 < developed < 1:
        text += (
            f", where only {developed:.0%} of the cost is known. The chain ladder multiplies that "
            f"by {1 / developed:,.1f}, so a small change in it matters a lot"
        )
    return f"{text}."


def _describe_range(reserves: Reserves) -> str:
    average = reserves.summary.filter(reserves.summary["enough_75"].is_not_null())
    row = average.to_dicts()[-1]
    method, middle = row["method"], row["reserve"]
    text = (
        f"The range, from the {method.replace('_', ' ')} simulations: {row['enough_75']:,.0f} is "
        f"enough 75% of the time and {row['enough_95']:,.0f} is enough 95%"
    )
    if middle > 0:
        more = [f"{row[level] / middle - 1:.0%}" for level in ("enough_75", "enough_95")]
        text += f", which is {more[0]} and {more[1]} more than the average"
    text += "."
    if method == "chain_ladder":
        text += " Against real outcomes, this kind of range was too narrow for paid cost."
    return text + " No range allows for a change that the data has not seen, such as new laws."
