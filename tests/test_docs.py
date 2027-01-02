"""The documentation's code blocks, checked the way the rest of the package
is. A snippet that no longer parses is a snippet somebody will paste."""

import ast
import pathlib
import re

import pytest

DOCS = sorted((pathlib.Path(__file__).parent.parent / "docs").glob("*.md"))
BLOCK = re.compile(r"```python\n(.*?)```", re.S)


def _blocks(path):
    return BLOCK.findall(path.read_text(encoding="utf-8"))


def test_the_docs_are_where_we_think():
    names = {p.name for p in DOCS}
    assert "README.md" in names, "the documentation index is missing"
    assert len(DOCS) >= 6, f"only found {len(DOCS)} documents: {sorted(names)}"


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_every_python_block_parses(path):
    for i, block in enumerate(_blocks(path)):
        try:
            ast.parse(block)
        except SyntaxError as e:
            raise AssertionError(
                f"{path.name} block {i + 1} does not parse: {e}\n{block}"
            ) from None


@pytest.mark.parametrize("path", DOCS, ids=lambda p: p.name)
def test_internal_links_resolve(path):
    """A split like this one is exactly where cross-links rot."""
    here = path.parent
    for target in re.findall(r"\]\((?!https?:)([^)#]+)", path.read_text()):
        assert (here / target).exists(), f"{path.name} links to missing {target}"


def test_the_index_links_to_every_document():
    index = (pathlib.Path(__file__).parent.parent / "docs" / "README.md").read_text()
    for path in DOCS:
        if path.name == "README.md":
            continue
        assert path.name in index, f"{path.name} is not linked from the index"


# end of file
