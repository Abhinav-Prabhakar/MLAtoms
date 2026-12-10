"""Tests for the Open Graph card renderer.

The cards are generated at build time, so these tests pin the parts a browser
and a social crawler actually see: the canvas size, one file per slug, paths
relative to the output directory, and titles that stay inside the margins.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType

import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]


def load_og() -> ModuleType:
    spec = importlib.util.spec_from_file_location("mlatoms_og", ROOT / "tools" / "og.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


og = load_og()


def catalog_atoms() -> list[dict]:
    cat = json.loads((ROOT / "catalog.json").read_text())
    return [
        {
            "slug": f"{chapter['dir']}/{Path(entry['file']).stem}",
            "title": entry["name"],
            "chapter_id": chapter["id"],
            "chapter_title": chapter["title"],
            "variants": len(entry["variants"]),
            "tier": entry["tier"],
        }
        for chapter in cat["chapters"]
        for entry in chapter["entries"]
    ]


ATOMS = catalog_atoms()
TOTALS = {
    "chapters": 23,
    "atoms": len(ATOMS),
    "variants": sum(atom["variants"] for atom in ATOMS),
}


def rendered_width(atom: dict) -> float:
    lines, size = og.fit_title(atom["title"])
    font = og._font(size, serif=True)
    return max(og.text_width(line, font) for line in lines)


LONGEST = sorted(ATOMS, key=lambda atom: len(atom["title"]), reverse=True)[:3]
WIDEST = max(ATOMS, key=rendered_width)


def test_write_cards_writes_every_card_at_the_right_size(tmp_path: Path) -> None:
    atoms = [ATOMS[0], *LONGEST]
    made = og.write_cards(tmp_path, atoms, TOTALS)

    assert made == ["assets/og.png", *(f"assets/og/{a['slug']}.png" for a in atoms)]
    for rel in made:
        path = tmp_path / rel
        assert path.is_file(), rel
        with Image.open(path) as card:
            assert card.format == "PNG"
            assert card.size == (1200, 630)
            assert card.mode == "P"


def test_returned_paths_stay_inside_the_output_directory(tmp_path: Path) -> None:
    atoms = [ATOMS[0], ATOMS[100], ATOMS[200]]
    for rel in og.write_cards(tmp_path, atoms, TOTALS):
        parts = Path(rel).parts
        assert not Path(rel).is_absolute()
        assert ".." not in parts
        assert (tmp_path / rel).is_file()


def test_long_titles_fit_the_column_and_the_title_zone() -> None:
    room = og.TITLE_BOTTOM - og.TITLE_TOP
    for atom in ATOMS:
        lines, size = og.fit_title(atom["title"])
        font = og._font(size, serif=True)
        assert 1 <= len(lines) <= 3, atom["title"]
        assert len(lines) * og.line_height(size) <= room, atom["title"]
        for line in lines:
            assert og.text_width(line, font) <= og.CONTENT_W, (atom["title"], line)


def test_widest_title_does_not_reach_into_the_right_margin(tmp_path: Path) -> None:
    og.write_cards(tmp_path, [WIDEST], TOTALS)
    path = tmp_path / "assets" / "og" / f"{WIDEST['slug']}.png"
    with Image.open(path) as card:
        title_band = card.convert("RGB").crop(
            (og.MARGIN + og.CONTENT_W, og.TITLE_TOP - 8, og.WIDTH, og.TITLE_BOTTOM + 10)
        )
    # The watermark is far too faint to clear this threshold; body text is not.
    histogram = title_band.histogram()
    for channel in range(3):
        assert sum(histogram[channel * 256 + 171 : (channel + 1) * 256]) == 0


def test_every_card_in_a_small_list_is_written(tmp_path: Path) -> None:
    atoms = [ATOMS[0], ATOMS[77], ATOMS[154], ATOMS[231], LONGEST[0], LONGEST[1]]
    out = tmp_path / "site"
    made = og.write_cards(out, atoms, TOTALS)

    assert len(made) == len(atoms) + 1
    for rel in made:
        assert (out / rel).is_file()
    assert (out / "assets" / "og.png").is_file()
    assert (out / f"assets/og/{LONGEST[0]['slug']}.png").is_file()
    assert len({Path(rel).parent for rel in made}) > 1


def test_cards_are_deterministic(tmp_path: Path) -> None:
    atoms = [WIDEST]
    og.write_cards(tmp_path / "a", atoms, TOTALS)
    og.write_cards(tmp_path / "b", atoms, TOTALS)
    for rel in ("assets/og.png", f"assets/og/{WIDEST['slug']}.png"):
        assert (tmp_path / "a" / rel).read_bytes() == (tmp_path / "b" / rel).read_bytes()


@pytest.mark.parametrize("slug", ["../escape", "/absolute/card", "a/../../b", "a\\b", ""])
def test_unsafe_slugs_are_refused_before_anything_is_written(
    tmp_path: Path, slug: str
) -> None:
    with pytest.raises(ValueError):
        og.write_cards(tmp_path, [dict(ATOMS[0], slug=slug)], TOTALS)
    assert not (tmp_path / "assets").exists()
