"""Tests for the static site generator.

`tools/site.py check` already proves links and metadata on the real build; these
tests pin the contract a page has to satisfy, so a change in the generator fails
here before it reaches Pages.
"""

from __future__ import annotations

import html
import importlib.util
import json
import re
import sys
from pathlib import Path
from types import ModuleType

import pytest

ROOT = Path(__file__).resolve().parents[1]
EXTERNAL = re.compile(r"^(?:[a-z][a-z0-9+.-]*:|//)", re.I)


def load_site() -> ModuleType:
    """Load `tools/site.py` under a private name; `site` is a stdlib module."""
    spec = importlib.util.spec_from_file_location("mlatoms_site", ROOT / "tools" / "site.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses resolve their own module
    spec.loader.exec_module(module)
    return module


site = load_site()


@pytest.fixture(scope="module")
def built(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("site") / "_site"
    site.build(out)
    return out


def published(out: Path) -> set[str]:
    """Pages listed in the sitemap: everything except listings, 404 and the home."""
    return {
        p.relative_to(out).as_posix()
        for p in out.rglob("*.html")
        if not p.name.endswith(".py.html") and p.name != "404.html"
    }


def test_every_page_has_metadata(built: Path) -> None:
    for page in sorted(built.rglob("*.html")):
        text = page.read_text()
        assert "<title>" in text, page
        assert 'name="description" content="' in text, page
        assert 'rel="canonical"' in text, page
        assert 'property="og:image"' in text, page
        assert 'name="twitter:card"' in text, page
        assert 'property="og:title"' in text, page


def test_no_markdown_leaks_into_the_output(built: Path) -> None:
    cat = json.loads((ROOT / "catalog.json").read_text())
    expected = set()
    for chapter in cat["chapters"]:
        for entry in chapter["entries"]:
            if (ROOT / chapter["dir"] / entry["file"]).is_file():
                expected.add(f"{chapter['dir']}/{Path(entry['file']).stem}.md")
    found = {p.relative_to(built).as_posix() for p in built.rglob("*.md")}
    assert found == expected
    for page in built.rglob("*.html"):
        for url in re.findall(r'(?:href|src)="([^"]+)"', page.read_text()):
            if not EXTERNAL.match(url):
                assert not url.partition("#")[0].endswith(".md"), f"{page}: {url}"


def test_internal_links_resolve(built: Path) -> None:
    for page in built.rglob("*.html"):
        for url in re.findall(r'(?:href|src)="([^"]+)"', page.read_text()):
            if EXTERNAL.match(url):
                continue
            target = url.partition("#")[0].split("?")[0]
            if target:
                assert (page.parent / target).exists(), f"{page}: {url}"


def test_chapter_tables_fold_variants_and_link_atoms(built: Path) -> None:
    cat = json.loads((ROOT / "catalog.json").read_text())
    for chapter in cat["chapters"]:
        text = (built / chapter["dir"] / "index.html").read_text()
        assert '<div class="atom-table">' in text, chapter["dir"]
        assert "Variant map" not in text, chapter["dir"]
        for entry in chapter["entries"]:
            stem = Path(entry["file"]).stem
            if not (ROOT / chapter["dir"] / entry["file"]).is_file():
                continue
            name = html.escape(entry["name"], quote=False)
            assert f'<strong><a href="{stem}.html">{name}</a></strong>' in text
            for variant in entry["variants"]:
                assert f'href="{stem}.html#{variant}"' in text, (
                    chapter["dir"],
                    entry["name"],
                    variant,
                )


def test_search_index_covers_every_page(built: Path) -> None:
    index = json.loads((built / "search-index.json").read_text())
    urls = {entry["u"].partition("#")[0] for entry in index}
    pages = {
        p.relative_to(built).as_posix() for p in built.rglob("*.html") if p.name != "404.html"
    }
    assert pages <= urls
    assert {"atom", "variant", "chapter", "doc", "source"} <= {
        entry["c"] for entry in index
    }
    assert all(entry["t"] and entry["b"] for entry in index)
    cat = json.loads((ROOT / "catalog.json").read_text())
    expected = sum(
        len(entry["variants"])
        for chapter in cat["chapters"]
        for entry in chapter["entries"]
        if (ROOT / chapter["dir"] / entry["file"]).is_file()
    )
    assert len([entry for entry in index if entry["c"] == "variant"]) == expected
    for entry in index:
        if entry["c"] == "variant":
            path, _, anchor = entry["u"].partition("#")
            assert anchor
            assert f'id="{anchor}"' in (built / path).read_text()


def test_atom_pages_have_social_cards_and_markdown(built: Path) -> None:
    cat = json.loads((ROOT / "catalog.json").read_text())
    for chapter in cat["chapters"]:
        for entry in chapter["entries"]:
            if not (ROOT / chapter["dir"] / entry["file"]).is_file():
                continue
            stem = Path(entry["file"]).stem
            page = built / chapter["dir"] / f"{stem}.html"
            text = page.read_text()
            assert f"assets/og/{chapter['dir']}/{stem}.png" in text
            assert (built / "assets" / "og" / chapter["dir"] / f"{stem}.png").is_file()
            assert (built / chapter["dir"] / f"{stem}.md").is_file()
            assert f'data-copy-markdown="{stem}.md"' in text


def test_pager_links_are_rel_linked(built: Path) -> None:
    page = built / "00-primitives" / "activations.html"
    text = page.read_text()
    assert 'class="prev" rel="prev"' in text
    assert 'class="next" rel="next"' in text


def test_pages_expose_script_data(built: Path) -> None:
    for page in built.rglob("*.html"):
        text = page.read_text()
        assert "<body data-root=" in text, page
        assert ' data-kind="' in text, page
        assert ' data-page-title="' in text, page
        assert ' data-page-context="' in text, page
        if 'data-kind="atom"' in text:
            assert 'aria-label="Copy Markdown"' in text
            assert 'title="Copy this atom as Markdown"' in text


def test_math_wrappers_keep_the_tex_source() -> None:
    body, _ = site.render("Inline $a^2$ and a block:\n\n$$\nb = \\frac{1}{2}\n$$\n")
    assert '<span class="math inline" data-tex="a^2">\\(a^2\\)</span>' in body
    assert '<div class="math block" data-tex="b = \\frac{1}{2}">' in body
    assert "\\[b = \\frac{1}{2}\\]" in body


def test_math_copy_handler_ships(built: Path) -> None:
    script = (built / "assets" / "site.js").read_text()
    assert 'document.addEventListener("copy"' in script
    assert '".math[data-tex]"' in script
    page = (built / "00-primitives" / "linalg.html").read_text()
    assert 'class="math block" data-tex="X = QR' in page


def pretty(path: str) -> str:
    """A page's canonical URL path: directory indexes lose `index.html`."""
    return path[: -len("index.html")] if path.endswith("index.html") else path


def test_sitemap_lists_every_page(built: Path) -> None:
    sitemap = (built / "sitemap.xml").read_text()
    locs = {
        pretty(url.replace(site.SITE["url"], ""))
        for url in re.findall(r"<loc>([^<]+)</loc>", sitemap)
    }
    assert locs == {pretty(path) for path in published(built)}


def test_implemented_atoms_get_a_companion_and_a_listing(built: Path) -> None:
    cat = json.loads((ROOT / "catalog.json").read_text())
    for chapter in cat["chapters"]:
        for entry in chapter["entries"]:
            py = ROOT / chapter["dir"] / entry["file"]
            if not py.is_file():
                continue
            stem = Path(entry["file"]).stem
            companion = built / chapter["dir"] / f"{stem}.html"
            listing = built / chapter["dir"] / f"{entry['file']}.html"
            assert companion.is_file(), companion
            assert listing.is_file(), listing
            assert f"<h1>{entry['file']}</h1>" in listing.read_text()
            assert (built / chapter["dir"] / entry["file"]).is_file()


def test_server_assets_exist(built: Path) -> None:
    for name in (
        "assets/style.css",
        "assets/site.js",
        "assets/search.js",
        "assets/nav.js",
        "assets/reading.js",
        "sw.js",
        "assets/favicon.svg",
        "assets/favicon.ico",
        "assets/apple-touch-icon.png",
        "assets/og.png",
        "site.webmanifest",
        "sitemap.xml",
        "robots.txt",
        "llms.txt",
        "llms-full.txt",
        ".nojekyll",
    ):
        assert (built / name).is_file(), name


def test_check_passes_on_a_fresh_build(tmp_path: Path) -> None:
    assert site.check(tmp_path / "_site") == 0
