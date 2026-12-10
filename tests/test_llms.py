"""Tests for `tools/llms.py`.

The module has one job: turn the Markdown sources into an index that follows
llmstxt.org and a single-file corpus for ingestion. These tests pin the parts a
consumer relies on — the shape of the opening, absolute links, complete catalog
coverage, chapter order, and the bodies of the documents themselves.
"""

from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASE = "https://abhinav-prabhakar.github.io/MLAtoms/"
SITE = {
    "name": "MLAtoms",
    "url": BASE,
    "repo": "https://github.com/Abhinav-Prabhakar/MLAtoms",
    "tagline": "The periodic table of machine learning.",
    "description": (
        "One algorithm per file, every variant of it, and a derivation that fits "
        "on a page. A reference implementation library of machine learning atoms."
    ),
    "version": "0.1.0",
    "license": "MIT",
}

LINK = re.compile(r"\]\(([^)\s]+)\)")
HEADING = re.compile(r"(?m)^### (.+)$")


def load_llms() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mlatoms_llms", ROOT / "tools" / "llms.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


llms = load_llms()
CATALOG = json.loads((ROOT / "catalog.json").read_text())


def implemented() -> list[tuple[dict, dict]]:
    """Catalog atoms whose `.py` and companion `.md` both exist."""
    found = []
    for chapter in CATALOG["chapters"]:
        folder = ROOT / chapter["dir"]
        for entry in chapter["entries"]:
            stem = Path(entry["file"]).stem
            if (folder / entry["file"]).is_file() and (folder / f"{stem}.md").is_file():
                found.append((chapter, entry))
    return found


def atom_url(chapter: dict, entry: dict) -> str:
    return f"{BASE}{chapter['dir']}/{Path(entry['file']).stem}.html"


def document_url(path: Path) -> str:
    return f"{BASE}docs/{path.stem}.html"


def documents() -> list[Path]:
    return sorted(p for p in (ROOT / "docs").glob("*.md") if p.name != "README.md")


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, list[str]]:
    out = tmp_path_factory.mktemp("llms")
    return out, llms.write_llms(out, ROOT, SITE, CATALOG)


@pytest.fixture(scope="module")
def index(built: tuple[Path, list[str]]) -> str:
    return (built[0] / "llms.txt").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def full(built: tuple[Path, list[str]]) -> str:
    return (built[0] / "llms-full.txt").read_text(encoding="utf-8")


# --------------------------------------------------------------------------- #
# Files and opening
# --------------------------------------------------------------------------- #
def test_returns_and_writes_both_files(built: tuple[Path, list[str]]) -> None:
    out, names = built
    assert names == ["llms.txt", "llms-full.txt"]
    for name in names:
        assert (out / name).is_file()


def test_index_starts_with_title_and_blockquote(index: str) -> None:
    assert index.startswith(f"# MLAtoms\n\n> {SITE['description']}\n")
    for section in ("## Documents", "## Chapters", "## Source", "## Licence"):
        assert section in index


def test_full_starts_with_title_and_blockquote(full: str) -> None:
    assert full.startswith(f"# MLAtoms\n\n> {SITE['description']}\n")
    assert full.endswith("\n")
    assert "\r" not in full


# --------------------------------------------------------------------------- #
# llms.txt
# --------------------------------------------------------------------------- #
def test_index_has_no_relative_links(index: str) -> None:
    links = LINK.findall(index)
    assert links
    relative = [url for url in links if not url.startswith("http")]
    assert not relative


def test_document_links_are_absolute_and_described(index: str) -> None:
    docs = documents()
    assert docs
    for path in docs:
        url = document_url(path)
        assert url in index, path
        line = next(line for line in index.splitlines() if f"]({url})" in line)
        assert line.startswith("- [")
        assert " — " in line
        description = line.split(" — ", 1)[1]
        assert description
        assert len(description) <= 141


def test_every_implemented_atom_is_listed(index: str) -> None:
    atoms = implemented()
    assert atoms
    missing = [atom_url(chapter, entry) for chapter, entry in atoms if atom_url(chapter, entry) not in index]
    assert not missing
    assert f"{len(atoms)} atoms" in index


def test_chapter_headings_are_in_catalog_order(index: str) -> None:
    expected = [
        f"{chapter['id']} · {chapter['title']}"
        for chapter in CATALOG["chapters"]
        if (ROOT / chapter["dir"] / "README.md").is_file()
    ]
    assert HEADING.findall(index) == expected


def test_chapter_bullet_count_matches_implemented_atoms(index: str) -> None:
    chapters = index.split("## Chapters", 1)[1].split("## Source", 1)[0]
    bullets = re.findall(r"(?m)^- \[", chapters)
    assert len(bullets) == len(implemented())


def test_variant_counts_are_annotated(index: str) -> None:
    total = sum(len(entry["variants"]) for _, entry in implemented())
    assert f"{total:,} named variants" in index
    chapter = CATALOG["chapters"][0]
    entry = chapter["entries"][0]
    count = len(entry["variants"])
    line = next(line for line in index.splitlines() if f"]({atom_url(chapter, entry)})" in line)
    assert line.endswith(f"({count} variants)")


def test_source_and_licence_are_present(index: str) -> None:
    assert SITE["repo"] in index
    assert "MIT" in index


# --------------------------------------------------------------------------- #
# llms-full.txt
# --------------------------------------------------------------------------- #
def test_full_contains_readme_and_a_known_atom_body(full: str) -> None:
    assert f"## [README]({BASE}index.html)" in full
    assert "A reference implementation library, not a framework." in full

    companion = (ROOT / "00-primitives" / "activations.md").read_text(encoding="utf-8")
    body_line = "An activation is the only source of nonlinearity in a feed-forward network."
    assert body_line in companion
    assert body_line in full

    # The added heading replaces the document's own H1, so the body starts at
    # the subtitle rather than repeating the title.
    assert (
        f"## [Activations]({BASE}00-primitives/activations.html)"
        "\n\n`activations.py` · Primitives" in full
    )


def test_full_contains_every_document_and_chapter(full: str) -> None:
    for path in documents():
        title = re.search(r"(?m)^#\s+(.+)$", path.read_text(encoding="utf-8")).group(1)
        assert f"## [{title.strip()}]({document_url(path)})" in full
    for chapter in CATALOG["chapters"]:
        if (ROOT / chapter["dir"] / "README.md").is_file():
            url = f"{BASE}{chapter['dir']}/index.html"
            assert f"]({url})" in full


def test_full_contains_every_implemented_atom(full: str) -> None:
    missing = [atom_url(chapter, entry) for chapter, entry in implemented() if atom_url(chapter, entry) not in full]
    assert not missing


def test_full_section_headings_are_absolute(full: str) -> None:
    headings = [line for line in full.splitlines() if line.startswith("## [")]
    assert headings
    for line in headings:
        assert "](" + BASE in line, line
        assert LINK.search(line)


def test_full_keeps_catalog_order(full: str) -> None:
    ordered = [
        f"## [Activations]({BASE}00-primitives/activations.html)",
        f"## [Losses]({BASE}00-primitives/losses.html)",
        f"## [SGD]({BASE}01-optimization/sgd.html)",
    ]
    positions = [full.index(item) for item in ordered]
    assert positions == sorted(positions)

    headings = [f"## [{chapter['id']} · {chapter['title']}]" for chapter in CATALOG["chapters"]]
    chapter_positions = [full.index(item) for item in headings]
    assert chapter_positions == sorted(chapter_positions)


def test_full_is_within_the_size_budget(full: str, built: tuple[Path, list[str]]) -> None:
    assert len(full.encode("utf-8")) < 8_000_000
    assert (built[0] / "llms-full.txt").stat().st_size < 8_000_000
