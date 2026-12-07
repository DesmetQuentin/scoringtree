"""Runs the Python examples of the documentation, so that they cannot go stale."""

import re
from pathlib import Path

import pytest

import scoringtree as st

DOCS = Path(__file__).parents[1] / "docs"
PYTHON_BLOCK = re.compile(r"^```python\n(.*?)^```$", re.MULTILINE | re.DOTALL)


def _blocks(page: Path) -> list[str]:
    return PYTHON_BLOCK.findall(page.read_text(encoding="utf-8"))


PAGES = [page for page in sorted(DOCS.glob("*.md")) if _blocks(page)]


def test_pages_with_examples_are_found():
    assert {page.name for page in PAGES} >= {"getting-started.md", "configuration.md"}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_examples_run(page, tmp_path, monkeypatch):
    """The blocks of a page share their names, as when pasted into one script."""
    monkeypatch.chdir(tmp_path)  # the examples write files
    namespace: dict = {}
    try:
        for number, block in enumerate(_blocks(page), start=1):
            exec(compile(block, f"{page.name}, block {number}", "exec"), namespace)
    finally:
        st.configure_scoring(reset=True)
