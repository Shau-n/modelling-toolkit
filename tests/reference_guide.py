"""Copies docstrings into ``docs/reference.md``, so that the guide says what the code says.

The guide is one file. People write its headings, introductions and examples. Between two comments
such as ``<!-- entry: FitModel -->`` and ``<!-- end -->``, this file writes what the code says:

* ``entry: FitModel``, or a list: how to call it, its docstring and, for a class, every member
* ``docstring: models/engines/glm.py``, with ``:name`` for something in the file: only the docstring
* ``contents`` and ``index``: links to everything

``test_docs.py`` fails if the guide is out of date. To bring it up to date, run this file with
``--update``. The words of a docstring are never changed. Only its layout is, and names get links.
"""

from __future__ import annotations

import argparse
import ast
import inspect
import re
import textwrap
from collections.abc import Callable, Iterator
from functools import cache, cached_property
from itertools import zip_longest
from pathlib import Path
from typing import Any

import modelling_toolkit
from modelling_toolkit.charts.chart import Chart
from modelling_toolkit.charts.html import write_page
from modelling_toolkit.charts.options import ChartOptions
from modelling_toolkit.core.dataset import Exclusion
from modelling_toolkit.core.settings import Settings
from modelling_toolkit.evaluation.coverage import QuantileEvaluation
from modelling_toolkit.evaluation.drift import Drift
from modelling_toolkit.models.boosting import Boosting
from modelling_toolkit.models.engines import Engine, Fitted, Task, engine

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "src" / "modelling_toolkit"
GUIDE = ROOT / "docs" / "reference.md"

# What people meet without importing it from ``modelling_toolkit``: results, options and engines
ALSO = (
    Boosting, Chart, ChartOptions, Drift, Engine, Exclusion, Fitted, QuantileEvaluation, Task,
    engine, write_page,
)  # fmt: skip
PUBLIC: dict[str, Any] = {
    **{name: getattr(modelling_toolkit, name) for name in modelling_toolkit.__all__},
    **{item.__name__: item for item in ALSO},
}
# Members with a public name that only the toolkit has a use for. They are listed last.
INTERNAL = {
    "Chart.after_layout", "Chart.before_layout", "Chart.colour", "Chart.is_lit", "Chart.name",
    "Chart.text_width", "Chart.tip", "Chart.wrap", "Dataset.from_artefact",
    "MarkovChain.refit", "Model.from_artefact", "Model.score", "Model.to_bytes",
    "PriceModel.score", "QuantileModel.score", "Roles.excluding", "Roles.from_dict",
    "Roles.limited_to", "SurvivalModel.baseline", "SurvivalModel.hazards", "SurvivalModel.of",
    "SurvivalModel.total_hazard", "Transitions.arrays", "Transitions.as_table",
    "Transitions.match",
}  # fmt: skip

_BLOCK = re.compile(r"<!-- (entry|docstring|contents|index)(?:: (.+?))? -->\n(.*?)<!-- end -->",
                    re.DOTALL)  # fmt: skip
_NAMES = r"\*{0,2}\w+(?:, \*{0,2}\w+)*"  # "test, holdout"
_WIDTH = 100


class Entry:
    """One thing with a docstring: a function, a class, or a member of a class."""

    def __init__(self, name: str, item: Any) -> None:
        self.name = name
        self.item = item
        self.is_property = isinstance(item, property | cached_property)
        self.is_class_method = isinstance(item, classmethod)
        if isinstance(item, property):
            item = item.fget
        elif isinstance(item, cached_property):
            item = item.func
        elif isinstance(item, classmethod):
            item = item.__func__
        elif isinstance(item, Settings):
            item = Settings
        self.code: Any = item
        self.is_class = inspect.isclass(item)

    @property
    def short(self) -> str:
        """The name of a member without its class."""
        return self.name.rpartition(".")[2]

    @property
    def docstring(self) -> str:
        """Its own, never one that it would inherit."""
        return inspect.cleandoc(self.code.__doc__ or "")

    @property
    def title(self) -> str:
        """Its heading. Links ignore capitals, so ``engine`` and ``Engine`` need different ones."""
        shared = any(name != self.name and name.lower() == self.name for name in PUBLIC)
        return f"`{self.name}` decorator" if shared else f"`{self.name}`"

    @property
    def anchor(self) -> str:
        return anchor(self.title)

    @property
    def refuses(self) -> bool:
        """Whether it only says what to use instead."""
        return self.returns == "NoReturn"

    @property
    def path(self) -> Path:
        return Path(inspect.getsourcefile(inspect.unwrap(self.code))).resolve()

    @property
    def returns(self) -> str:
        """The type that it gives, as written in the code."""
        if self.is_class or not callable(self.code):
            return ""
        return inspect.signature(self.code).return_annotation

    def members(self) -> list[Entry]:
        """Those that the class defines itself, in the order of the code.

        One with no docstring only replaces the code of a member that it would inherit.
        """
        if not self.is_class:
            return []
        shown = (property, cached_property, classmethod, staticmethod)
        found = [
            Entry(f"{self.name}.{name}", item)
            for name, item in vars(self.code).items()
            if (not name.startswith("_") or name == "__call__")
            and (inspect.isfunction(item) or isinstance(item, shown))
        ]
        parents = [vars(parent) for parent in self.code.__mro__[1:]]
        return [
            member for member in found
            if member.docstring or not any(member.short in parent for parent in parents)
        ]  # fmt: skip

    def inherited(self) -> list[str]:
        """Members that come from another class in this guide."""
        if not self.is_class:
            return []
        own = {member.short for member in self.members()}
        found: dict[str, str] = {}
        for parent in self.code.__mro__[1:]:
            if parent.__name__ in PUBLIC:
                for member in Entry(parent.__name__, parent).members():
                    if member.short not in own and member.name not in INTERNAL:
                        found.setdefault(member.short, member.name)
        return list(found.values())


def anchor(title: str) -> str:
    """What GitHub calls a heading in a link."""
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


@cache
def everything() -> dict[str, Entry]:
    """Every entry in the guide, by name."""
    top = [Entry(name, item) for name, item in PUBLIC.items()]
    return {entry.name: entry for each in top for entry in (each, *each.members())}


# --- How to call it ---


def written(value: Any) -> str:
    """A default as people write it, with double quotes."""
    if isinstance(value, str):
        return f'"{value}"'
    if isinstance(value, tuple):
        inside = ", ".join(map(written, value))
        return f"({inside},)" if len(value) == 1 else f"({inside})"
    return getattr(value, "__name__", None) or repr(value)


def signature(entry: Entry) -> str:
    """How to call it, as valid Python with no body."""
    name = entry.short
    if entry.is_property:
        return f"{name}: {entry.returns}"
    parts, star = [], False
    for i, option in enumerate(inspect.signature(entry.code).parameters.values()):
        if i == 0 and "." in entry.name and option.name in ("self", "cls"):
            continue
        prefix = {option.VAR_POSITIONAL: "*", option.VAR_KEYWORD: "**"}.get(option.kind, "")
        if option.kind == option.KEYWORD_ONLY and not star:
            parts.append("*")
        star = star or option.kind in (option.KEYWORD_ONLY, option.VAR_POSITIONAL)
        typed = option.annotation is not option.empty
        text = f"{prefix}{option.name}" + (f": {option.annotation}" if typed else "")
        if option.default is not option.empty:
            text += f"{' = ' if typed else '='}{written(option.default)}"
        parts.append(text)
    line = f"def {name}({', '.join(parts)}) -> {entry.returns}: ..."
    if len(line) > _WIDTH - 10:
        inside = "".join(f"    {part},\n" for part in parts)
        line = f"def {name}(\n{inside}) -> {entry.returns}: ..."
    return f"@classmethod\n{line}" if entry.is_class_method else line


def attributes(entry: Entry) -> str:
    """The values that a class holds, as its code gives them, with their comments."""
    source = textwrap.dedent(inspect.getsource(entry.code))
    lines, body = source.splitlines(), ast.parse(source).body[0].body
    fields = [
        node for node in body
        if isinstance(node, ast.Assign | ast.AnnAssign) and not _name_of(node).startswith("_")
    ]  # fmt: skip
    found = []
    for node in fields:
        first = node.lineno - 1
        while lines[first - 1].strip().startswith("#"):
            first -= 1
        if isinstance(node.value, ast.Name):  # another name for a member that is already listed
            continue
        found += [line[4:] for line in lines[first : node.end_lineno]]
    start = next((n for n in body if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    if start is not None:
        types = {a.arg: ast.unparse(a.annotation) for a in
                 [*start.args.args, *start.args.kwonlyargs] if a.annotation}  # fmt: skip
        found += _set_by(start, types)
    return "\n".join(found)


def _name_of(node: ast.Assign | ast.AnnAssign) -> str:
    target = node.targets[0] if isinstance(node, ast.Assign) else node.target
    return target.id if isinstance(target, ast.Name) else "_"


def _set_by(start: ast.FunctionDef, types: dict[str, str]) -> Iterator[str]:
    """Each public ``self.name = ...`` in ``__init__``, with its type if the code gives one."""
    done = set()
    for node in ast.walk(start):
        if not isinstance(node, ast.Assign | ast.AnnAssign):
            continue
        target = node.targets[0] if isinstance(node, ast.Assign) else node.target
        names = getattr(target, "elts", [target])  # self.low, self.high = low, high
        values = getattr(node.value, "elts", []) if len(names) > 1 else [node.value]
        for name, value in zip_longest(names, values[: len(names)]):
            is_own = isinstance(name, ast.Attribute) and ast.unparse(name.value) == "self"
            if not is_own or name.attr.startswith("_") or name.attr in done:
                continue
            done.add(name.attr)
            kind = types.get(value.id, "") if isinstance(value, ast.Name) else ""
            if isinstance(node, ast.AnnAssign):
                kind = ast.unparse(node.annotation)
            yield f"{name.attr}: {kind}" if kind else name.attr


# --- What its docstring says ---


def to_markdown(text: str, names: set[str] = frozenset(), inside: str = "") -> str:
    """A docstring as Markdown, with the same words.

    ``names`` are arguments or attributes, whose descriptions become a list. ``inside`` is the entry
    or class that the text belongs to, which needs no link to itself.
    """
    out: list[str] = []
    # Code that runs over the end of a line, on one line
    text = re.sub(r"``[^`]+``", lambda code: re.sub(r"\s*\n\s*", " ", code[0]), text)
    lines = text.splitlines()
    listing = False  # in a list of arguments
    i = 0
    while i < len(lines):
        line = lines[i]
        section = re.fullmatch(r"(Args|Attributes):", line)
        if section:
            listing = True
            out += [f"**{'Arguments' if section[1] == 'Args' else 'Attributes'}**", ""]
        elif item := _described(line, names, listing):
            if out and out[-1] and not out[-1].startswith(("- ", "  ")):
                out.append("")
            out.append(f"- **`{item[1]}`**: {_inline(item[2], inside)}")
            depth = len(line) - len(line.lstrip())
            more = []  # the rest of it, which may hold a list of its own
            while i + 1 < len(lines) and re.match(rf" {{{depth + 1}}}|$", lines[i + 1]):
                i += 1
                more.append(lines[i][depth + 4 :])
            while more and not more[-1]:  # the blank line after it
                more.pop()
                i -= 1
            out += [f"  {_inline(rest, inside)}" if rest else "" for rest in more]
        elif line.startswith("    ") and not (out and re.match(r"([*-]|\d+\.) |  ", out[-1])):
            block = []
            while i < len(lines) and re.match(r"    |$", lines[i]):
                block.append(lines[i][4:])
                i += 1
            while not block[-1]:  # the blank line after it
                block.pop()
                i -= 1
            is_code = _is_python("\n".join(block))
            out += [f"```{'python' if is_code else 'text'}", *block, "```"]
            continue
        else:
            listing = listing and not line
            out.append(_inline(re.sub(r"::$", ":", line), inside))
        i += 1
    return "\n".join(out).strip()


def _described(line: str, names: set[str], listing: bool) -> re.Match[str] | None:
    found = re.fullmatch(rf"(?:    )?({_NAMES}): (.+)", line)
    if not found or listing != line.startswith("    "):
        return None
    known = {name.lstrip("*") for name in found[1].split(", ")} <= names
    return found if known or listing else None


def _is_python(code: str) -> bool:
    try:
        return bool(ast.parse(code))
    except SyntaxError:
        return False


def _inline(line: str, inside: str) -> str:
    """Single backticks, and links to other entries and guides."""
    owner = inside.partition(".")[0]

    def link(found: re.Match[str]) -> str:
        text = found[1]
        name = re.sub(r"\(.*\)$", "", text)
        for full in (name, f"{owner}.{name}"):
            target = everything().get(full)
            if target and full != inside and not target.refuses:
                return f"[`{text}`](#{target.anchor})"
        return f"`{text}`"

    parts = re.split(r"(``.+?``)", line)
    for i, part in enumerate(parts):
        if part.startswith("``"):
            parts[i] = re.sub(r"``(.+?)``", link, part)
        else:
            parts[i] = re.sub(r"\bdocs/([\w/]+\.md)", r"[docs/\1](\1)", part)
    return "".join(parts)


# --- The blocks of the guide ---


def entry_block(names: str) -> str:
    return "\n\n".join(_entry(everything()[name]) for name in names.split(", "))


def _entry(entry: Entry) -> str:
    kind = "class" if entry.is_class else "function"
    if isinstance(entry.item, Settings):
        kind = "object"
    where = entry.path.relative_to(SOURCE).as_posix()
    facts = [kind.capitalize(), f"[`{where}`](../src/modelling_toolkit/{where})"]
    if makers := _makers(entry):
        facts.append(f"From {', '.join(makers)}")
    parts = [f"### {entry.title}", " · ".join(facts)]
    if entry.is_class:
        held = attributes(entry)
        parts.append(to_markdown(entry.docstring, described_names(entry), entry.name))
        if held:
            parts += ["**Values it holds**", f"```python\n{held}\n```"]
        parts += _members(entry)
    else:
        parts += _called(entry)
    return "\n\n".join(parts)


def described_names(entry: Entry) -> set[str]:
    """The arguments or attributes that its docstring may describe one by one."""
    if entry.is_class:
        found = (re.match(r"(\w+)\b", line) for line in attributes(entry).splitlines())
        return {name[1] for name in found if name}
    return set() if entry.is_property else {*inspect.signature(entry.code).parameters}


def _called(entry: Entry) -> list[str]:
    return [f"```python\n{signature(entry)}\n```",
            to_markdown(entry.docstring, described_names(entry), entry.name)]  # fmt: skip


def _makers(entry: Entry) -> list[str]:
    """What returns one of these."""
    if not entry.is_class or isinstance(entry.item, Settings):
        return []
    word = re.compile(rf"\b{entry.name}\b")
    makers = [
        other for other in everything().values()
        if isinstance(other.returns, str) and word.search(other.returns)
        and other.name not in INTERNAL and other.name.partition(".")[0] != entry.name
    ]  # fmt: skip
    if len(makers) > 8:  # every chart
        return []
    return [f"[`{other.name}`](#{other.anchor})" for other in makers]


def _members(entry: Entry) -> list[str]:
    members = entry.members()
    refusals = [member for member in members if member.refuses]
    members = [member for member in members if not member.refuses]
    ordinary = [member for member in members if member.name not in INTERNAL]
    internal = [member for member in members if member.name in INTERNAL]
    parts = []
    charts = [m.name for m in ordinary if m.returns == "Chart"]
    others = [m.name for m in ordinary if m.returns != "Chart"]
    for title, names in (("Members", others), ("Charts", charts), ("Inherited", entry.inherited())):
        if names:
            parts.append(f"**{title}:** {_links(names)}")
    for member in ordinary:
        parts += [f"#### `{member.name}`", *_called(member)]
    if refusals:
        parts.append("**Not available:**")
        reasons = dict.fromkeys(member.docstring for member in refusals)
        parts.append("\n".join(
            f"- {', '.join(f'`{m.short}`' for m in refusals if m.docstring == reason)}: "
            f"{to_markdown(reason, inside=entry.name)}" for reason in reasons
        ))  # fmt: skip
    if internal:
        parts.append(f"**Used inside the toolkit.** You should not need these members of "
                     f"`{entry.name}`.")  # fmt: skip
        for member in internal:
            parts += [f"#### `{member.name}`", *_called(member)]
    return parts


def _links(names: list[str]) -> str:
    found = [everything()[name] for name in names]
    return " · ".join(f"[`{member.short}`](#{member.anchor})" for member in found)


def docstring_block(place: str) -> str:
    """A module's docstring, or that of one function or class in it."""
    path, _, name = place.partition(":")
    tree: Any = ast.parse((SOURCE / path).read_text(encoding="utf-8"))
    if name:
        tree = next(node for node in tree.body if getattr(node, "name", None) == name)
    return to_markdown(ast.get_docstring(tree))


def _split(guide: str) -> list[str]:
    """Each chapter as people wrote it, without what is copied from the code."""
    written = _BLOCK.sub(lambda block: f"<!-- {block[1]}: {block[2]} -->", guide)
    return re.split(r"^## ", written, flags=re.MULTILINE)[1:]


def _chapters(guide: str) -> Iterator[tuple[str, list[str]]]:
    """Each chapter's title, and the entries in it."""
    for chapter in _split(guide):
        named = re.findall(r"<!-- entry: (.+?) -->", chapter)
        yield chapter.partition("\n")[0], [name for each in named for name in each.split(", ")]


def contents_block(guide: str) -> str:
    rows = ["| Chapter | What is in it |", "| --- | --- |"]
    for chapter, (title, names) in zip(_split(guide), _chapters(guide), strict=True):
        if title not in ("Contents", "Index"):
            headings = re.findall(r"^### (.+)$", chapter, re.MULTILINE)
            links = [f"[`{name}`](#{everything()[name].anchor})" for name in names]
            links += [f"[{heading}](#{anchor(heading)})" for heading in headings]
            inside = " · ".join(links)
            rows.append(f"| [{title}](#{anchor(title)}) | {inside} |")
    return "\n".join(rows)


def index_block(guide: str) -> str:
    chapters = {name: title for title, names in _chapters(guide) for name in names}
    rows = ["| Name | What it says first | Chapter |", "| --- | --- | --- |"]
    for name in sorted(chapters, key=str.lower):
        entry = everything()[name]
        first = " ".join(entry.docstring.split("\n\n")[0].split())
        first = re.split(r"(?<=\.) (?=[A-Z])", first)[0]
        first = _inline(first, name).replace("|", "\\|")
        title = chapters[name]
        rows.append(f"| [`{name}`](#{entry.anchor}) | {first} | [{title}](#{anchor(title)}) |")
    return "\n".join(rows)


BLOCKS: dict[str, Callable[[str], str]] = {"entry": entry_block, "docstring": docstring_block}


def refreshed(guide: str) -> str:
    """The guide with every block written again from the code."""

    def write(found: re.Match[str]) -> str:
        kind, what = found[1], found[2]
        if kind in BLOCKS:
            text = BLOCKS[kind](what)
        else:
            text = contents_block(guide) if kind == "contents" else index_block(guide)
        opening = f"<!-- {kind}: {what} -->" if what else f"<!-- {kind} -->"
        return f"{opening}\n\n{text}\n\n<!-- end -->"

    return _BLOCK.sub(write, guide)


def listed(guide: str) -> list[str]:
    """The name of every entry that the guide asks for."""
    return [name for _, names in _chapters(guide) for name in names]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--update", action="store_true", help="write the guide again")
    options = parser.parse_args()
    guide = GUIDE.read_text(encoding="utf-8")
    new = refreshed(guide)
    if new == guide:
        print("docs/reference.md is up to date.")
    elif options.update:
        GUIDE.write_text(new, encoding="utf-8", newline="\n")
        print("Updated docs/reference.md.")
    else:
        parser.error("docs/reference.md is out of date. Run this again with --update.")


if __name__ == "__main__":
    main()
