"""A Markov chain in words, for someone who has to rely on it or challenge it."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from modelling_toolkit.markov.matrices import average_stay
from modelling_toolkit.markov.transitions import lasting, plural

if TYPE_CHECKING:
    from modelling_toolkit.markov.fit import MarkovChain

_YEAR = {"day": 365, "week": 52, "month": 12, "quarter": 4, "half": 2}  # periods
_MOST = 3
_CLEAR = 0.01  # p-value


def explain_chain(chain: MarkovChain) -> str:
    parts = [
        f"What a Markov chain takes for granted: the {chain.measure} of each move depends on the "
        "present state, and not on how or when someone got there. "
        + ("It is a rate for each " if chain.steps.rates else "It is the chance in each ")
        + f"{chain.unit}.",
        "", _describe_states(chain),
    ]  # fmt: skip
    if chain.endings:
        parts += ["", _describe_endings(chain)]
    elif (settled := _describe_long_run(chain)) is not None:
        parts += ["", settled]
    if chain.fit is not None:
        parts += ["", *_describe_trust(chain)]
    others = [note for note in chain.notes if not note.startswith("Chances depend on")]
    if others:
        parts += ["", "Also:", *(f"- {note}" for note in others)]
    return "\n".join(parts)


def _describe_states(chain: MarkovChain) -> str:
    stay = average_stay(chain.steps)
    lines = ["Where each state leads:"]
    for i, name in enumerate(chain.states):
        if name in chain.endings:
            continue
        rest = np.where(np.arange(len(chain.states)) == i, 0, chain.steps.values[0, i])
        order = [j for j in np.argsort(-rest, kind="stable") if rest[j] > 0]
        into = [f"{chain.states[j]} {rest[j] / rest.sum():.0%}" for j in order[:_MOST]]
        if len(order) > _MOST:
            into.append(f"{len(order) - _MOST} others")
        cuts = chain.steps.cuts
        first = f" before {lasting(cuts[0], chain.unit)}" if cuts else ""
        text = f"- {name} lasts {lasting(stay[i], chain.unit)} on average"
        if np.isinf(stay[i]):
            text = f"- Some never leave {name}"
        lines.append(f"{text}. Moves from it{first}: {', '.join(into)}" if into else text)
    return "\n".join(lines)


def _describe_endings(chain: MarkovChain) -> str:
    table = chain.endings_from()
    lines = ["How it ends:"]
    for row in table.iter_rows(named=True):
        chances = [f"{name} {row[name]:.0%}" for name in chain.endings if row[name] > 0]
        if not chances:
            lines.append(f"- From {row['from']}, no ending is ever reached")
            continue
        after = lasting(row["average_time"], chain.unit)
        lines.append(f"- From {row['from']}: {', '.join(chances)}, after {after} on average")
    return "\n".join(lines)


def _describe_long_run(chain: MarkovChain) -> str | None:
    table = chain.summary
    if table["long_run"].null_count():
        return None
    top = table.sort("long_run", descending=True, maintain_order=True).head(_MOST)
    shares = [f"{a} {b:.0%}" for a, b in top.select("state", "long_run").iter_rows()]
    return f"In the long run, wherever someone starts, the time is spent in: {', '.join(shares)}."


def _describe_trust(chain: MarkovChain) -> list[str]:
    checks = chain.checks.filter(chain.checks["p_value"] < _CLEAR)
    lines = ["How far to trust it:"]
    if not chain.checks.height:
        lines.append("- The data could not show whether the chances depend on anything else.")
    elif not checks.height:
        tried = ", ".join(chain.checks["depends_on"])
        lines.append(f"- There is no clear sign that the {plural(chain.measure)} depend on the "
                     f"{tried}. With little data, this says little.")  # fmt: skip
    told = [note for note in chain.notes if note.startswith("Chances depend on")]
    lines += [f"- {note}" for note in told]
    for row in checks.iter_rows(named=True):
        if any(row["depends_on"] in note for note in told):
            continue
        text = f"- The {plural(chain.measure)} depend on the {row['depends_on']}."
        if row["overall"]:
            text += (f" The clearest case: {row['from']} to {row['to']} is {row['there']:.3g} "
                     f"{row['where']}, against {row['overall']:.3g} overall.")  # fmt: skip
        lines.append(text)
    lines += _describe_latest(chain)
    return lines


def _describe_latest(chain: MarkovChain) -> list[str]:
    """The move since about a year ago that is furthest from what earlier data expected."""
    span = _YEAR.get(chain.unit, 1)
    try:
        table = chain.look_back(span)
    except ValueError:  # visits, no dates, or too short a history
        return []
    recent = f"In the latest {lasting(span, chain.unit) if span > 1 else chain.unit}"
    off = table.filter((table["actual"] < table["low_95"]) | (table["actual"] > table["high_95"]))
    if off.is_empty():
        return [f"- {recent}, each move was about as common as the time before it would suggest."]
    gap = (off["actual"] - off["expected"]).abs() / (off["high_95"] - off["low_95"]).clip(1)
    row = off.row(int(gap.arg_max()), named=True)
    return [f"- {recent}, there were {row['actual']:,.0f} moves from {row['from']} to {row['to']}. "
            f"The time before it would suggest {row['expected']:,.0f}, so check what "
            "changed before you look ahead."]  # fmt: skip
