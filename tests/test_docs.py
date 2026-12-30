"""The guides link to places that exist, and use functions, options and methods that exist."""

import ast
import inspect
import re
from pathlib import Path

import pytest

import modelling_toolkit
import reference_guide as reference

ROOT = Path(__file__).parent.parent
GUIDES = [
    ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md")), ROOT / "examples" / "README.md",
    ROOT / "audit" / "README.md",
]  # fmt: skip
# What the guides call each result
RESULTS = {
    "build": "Build", "causes": "Causes", "chain": "MarkovChain", "combined": "Combined",
    "comparison": "Comparison", "copula": "Copula", "curve": "SurvivalCurve", "data": "Dataset",
    "effect": "ChangeEffect", "forecast": "Forecast", "lasting": "SurvivalModel",
    "links": "LinkComparison", "model": "Model", "price": "PriceModel",
    "reserves": "Reserves", "ruin": "Ruin",
    "severity": "Severity", "test": "Dataset", "tested": "SurvivalEvaluation",
    "train": "Dataset", "transform": "Transform", "transitions": "Transitions",
    "triangles": "Triangles",
}  # fmt: skip
CODE_BLOCK = re.compile(r"^( *)```(\w*)\n(.*?)^\1```", re.MULTILINE | re.DOTALL)


def anchors(guide: Path) -> set[str]:
    """What GitHub calls each heading in a link."""
    text = CODE_BLOCK.sub("", guide.read_text(encoding="utf-8"))
    titles = re.findall(r"^#+ (.+)$", text, re.MULTILINE)
    return {re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-") for title in titles}


def broken_links(guide: Path) -> list[str]:
    text = CODE_BLOCK.sub("", guide.read_text(encoding="utf-8"))
    broken = []
    for link in re.findall(r"\]\(([^)\s]+)\)", text) + re.findall(r'src="([^"]+)"', text):
        if link.startswith("http"):
            continue
        path, _, place = link.partition("#")
        target = (guide.parent / path).resolve() if path else guide
        if not target.exists() or (place and place not in anchors(target)):
            broken.append(link)
    return broken


def snippets(guide: Path) -> list[ast.AST]:
    """Python in the guide: each block, and each call or attribute in the text."""
    text = guide.read_text(encoding="utf-8")
    blocks = [inspect.cleandoc(code) for _, language, code in CODE_BLOCK.findall(text)
              if language == "python"]  # fmt: skip
    trees = [ast.parse(block) for block in blocks]
    for span in re.findall(r"`([^`\n]+)`", CODE_BLOCK.sub("", text)):
        try:
            trees.append(ast.parse(span))
        except SyntaxError:  # a command, a formula or part of a call
            continue
    return trees


def mistakes(tree: ast.AST) -> list[str]:
    found = []
    for node in ast.walk(tree):
        named = isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
        if named and node.attr not in ("py", "md"):  # not the name of a file
            owner = getattr(modelling_toolkit, RESULTS.get(node.value.id, ""), None)
            if owner and not has(owner, node.attr):
                found.append(f"{node.value.id}.{node.attr}")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            function = getattr(modelling_toolkit, node.func.id, None)
            if inspect.isfunction(function):
                known = inspect.signature(function).parameters.values()
                if all(option.kind != option.VAR_KEYWORD for option in known):
                    names = {option.name for option in known}
                    found += [f"{node.func.id}({option.arg}=)" for option in node.keywords
                              if option.arg and option.arg not in names]  # fmt: skip
    return found


def has(owner: type, name: str) -> bool:
    if hasattr(owner, name) or name in getattr(owner, "__annotations__", {}):
        return True
    return f"self.{name} = " in inspect.getsource(owner) or f"self.{name}: " in inspect.getsource(
        owner
    )


@pytest.mark.parametrize("guide", GUIDES, ids=lambda guide: str(guide.relative_to(ROOT)))
def test_links_lead_somewhere(guide):
    assert not broken_links(guide)


@pytest.mark.parametrize("guide", GUIDES, ids=lambda guide: str(guide.relative_to(ROOT)))
def test_code_uses_names_that_exist(guide):
    assert not [mistake for tree in snippets(guide) for mistake in mistakes(tree)]


def test_every_guide_is_in_the_readme():
    linked = (ROOT / "README.md").read_text(encoding="utf-8")
    assert not [g.name for g in (ROOT / "docs").glob("*.md") if f"docs/{g.name}" not in linked]


def test_every_file_is_in_the_developer_guide():
    """The table is kept by hand, on purpose. Add a row for a new file. Do not remove the table."""
    guide = (ROOT / "docs" / "developing.md").read_text(encoding="utf-8")
    listed = set()
    for row in re.findall(r"^\| (.+?) \|", guide, re.MULTILINE):
        folder = ""
        for name in re.findall(r"`([a-z][\w/]*\.py)`", row):
            folder = name.rpartition("/")[0] or folder  # `a/b.py`, `c.py` are in one folder
            listed.add(f"{folder}/{name.rpartition('/')[2]}".lstrip("/"))
    source = ROOT / "src" / "modelling_toolkit"
    files = {path.relative_to(source).as_posix() for path in source.rglob("*.py")}
    # These have one row for all of them
    together = {f for f in files if f.startswith("models/engines/") or
                re.fullmatch(r"evaluation/\w+_plots\.py|(\w+/)?__init__\.py", f)}  # fmt: skip
    assert files - together <= listed, "Add these files to the table in docs/developing.md"
    assert listed <= files, "Remove these files from the table in docs/developing.md"


def test_the_reference_guide_is_up_to_date():
    guide = reference.GUIDE.read_text(encoding="utf-8")
    current = reference.refreshed(guide) == guide  # apart, so that pytest does not compare them
    assert current, "Run: uv run python tests/reference_guide.py --update"


def test_everything_public_is_in_the_reference_guide_once():
    listed = reference.listed(reference.GUIDE.read_text(encoding="utf-8"))
    assert sorted(listed) == sorted(reference.PUBLIC)


def test_every_heading_in_the_reference_guide_has_its_own_link():
    text = CODE_BLOCK.sub("", reference.GUIDE.read_text(encoding="utf-8"))
    links = [reference.anchor(title) for title in re.findall(r"^#+ (.+)$", text, re.MULTILINE)]
    assert sorted(links) == sorted(set(links))


def test_internal_members_exist():
    assert set(reference.everything()) >= reference.INTERNAL


@pytest.mark.parametrize("name", sorted(reference.everything()))
def test_docstrings_are_copied_word_for_word(name):
    entry = reference.everything()[name]
    assert entry.docstring, f"{name} needs a docstring"
    copied = reference.to_markdown(entry.docstring, reference.described_names(entry), name)
    copied = re.sub(r"\]\([^)]+\)", "]", copied)  # where links lead
    copied = re.sub(r"^```\w*$", "", copied, flags=re.MULTILINE)
    assert "``" not in copied
    original = re.sub(r"^Args:$", "Arguments", entry.docstring, flags=re.MULTILINE)
    assert re.findall(r"\w+", copied) == re.findall(r"\w+", original)
    if "\nArgs:\n" in entry.docstring:  # each one is in the list, and not left as code
        described = re.findall(r"^    (\w[\w, *]*): ", entry.docstring, re.MULTILINE)
        assert all(f"- **`{option}`**: " in copied for option in described)


def test_mistakes_are_noticed():
    code = "LoadData('a.csv', tarhget='x')\nmodel.predcit(data)\nmodel.predict(data)"
    assert sorted(mistakes(ast.parse(code))) == ["LoadData(tarhget=)", "model.predcit"]
