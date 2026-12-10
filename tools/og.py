#!/usr/bin/env python3
"""Open Graph cards for MLAtoms.

`write_cards` renders one 1200×630 PNG per atom plus the generic card used by
the home page and every page without its own image. Pillow is the only
dependency: the cards are built from the site palette, the site mark and two
typefaces that ship with macOS, Debian and the usual CI images.

The whole background — gradient and the faint atom watermark — is identical on
every card, so it is drawn once and copied. Text is measured before it is drawn,
which lets a long title shrink until it fits inside the 1056 px column instead of
running off the right edge. Cards are saved as 256-colour indexed PNGs: at this
size the quantisation is invisible and keeps each file around 20 KB.
"""

from __future__ import annotations

import functools
from pathlib import Path, PurePosixPath

from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 1200, 630
MARGIN = 72
CONTENT_W = WIDTH - 2 * MARGIN  # 1056 px between the margins

BG_TOP = (13, 14, 16)  # #0d0e10
BG_BOTTOM = (20, 22, 27)
COPPER = (255, 143, 99)  # #ff8f63
WARM = (246, 244, 239)  # #f6f4ef
MUTED = (154, 160, 169)  # #9aa0a9
HAIRLINE = (40, 44, 50)

SERIF_FONTS = (
    "/System/Library/Fonts/Supplemental/Georgia.ttf",
    "/System/Library/Fonts/Supplemental/Times New Roman.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSerif-Regular.ttf",
)
SANS_FONTS = (
    "/System/Library/Fonts/Supplemental/Arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
)
MONO_FONTS = (
    "/System/Library/Fonts/Menlo.ttc",
    "/System/Library/Fonts/Supplemental/Courier New.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)

TITLE_TOP, TITLE_BOTTOM = 188, 460
TITLE_MAX, TITLE_MIN = 96, 26
TITLE_LINES = 3

REPO = "github.com/Abhinav-Prabhakar/MLAtoms"


# --------------------------------------------------------------------------- #
# Type
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=256)
def _font(
    size: int, *, serif: bool = False, mono: bool = False
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """A real typeface when the machine has one; Pillow's default otherwise."""
    family = MONO_FONTS if mono else SERIF_FONTS if serif else SANS_FONTS
    for candidate in family:
        if not Path(candidate).is_file():
            continue
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)


_MEASURE = ImageDraw.Draw(Image.new("L", (1, 1)))


def text_width(text: str, font: ImageFont.ImageFont) -> float:
    return float(_MEASURE.textlength(text, font=font))


def line_height(size: int) -> int:
    return round(size * 1.14)


def _wrap(text: str, font: ImageFont.ImageFont, max_width: float) -> list[str]:
    lines: list[str] = []
    line = ""
    for word in text.split():
        candidate = f"{line} {word}".strip()
        if line and text_width(candidate, font) > max_width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines or [""]


def fit_title(
    text: str,
    *,
    max_width: int = CONTENT_W,
    max_lines: int = TITLE_LINES,
    max_size: int = TITLE_MAX,
    min_size: int = TITLE_MIN,
) -> tuple[list[str], int]:
    """Wrap a title into at most `max_lines`, shrinking it until every line fits.

    The returned size is the largest one that keeps the block inside both the
    1056 px column and the vertical title zone, so drawing it can never overlap
    the meta line below.
    """
    text = " ".join(text.split()) or "Untitled"
    room = TITLE_BOTTOM - TITLE_TOP
    for size in range(max_size, min_size - 1, -2):
        font = _font(size, serif=True)
        lines = _wrap(text, font, max_width)
        widest = max(text_width(line, font) for line in lines)
        if (
            len(lines) <= max_lines
            and widest <= max_width
            and len(lines) * line_height(size) <= room
        ):
            return lines, size

    # Pathological input: a single unbreakable word, or a title far longer than
    # anything in the catalog. Clip instead of letting it leave the card.
    font = _font(min_size, serif=True)
    lines = _wrap(text, font, max_width)[:max_lines]
    tail = lines[-1]
    while tail and text_width(tail + "…", font) > max_width:
        tail = tail[:-1].rstrip()
    lines[-1] = tail + "…"
    return lines, min_size


# --------------------------------------------------------------------------- #
# Marks and background
# --------------------------------------------------------------------------- #
@functools.lru_cache(maxsize=4)
def _mark(size: int = 64) -> Image.Image:
    """The site mark: a ring, a centre dot and one satellite, drawn at 4×."""
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    pad = s * 0.20
    d.ellipse([pad, pad, s - pad, s - pad], outline=COPPER, width=max(2, int(s * 0.069)))
    radius = s * 0.097
    c = s / 2
    d.ellipse([c - radius, c - radius, c + radius, c + radius], fill=COPPER)
    ring = c - pad
    ex, ey = c + ring * 0.7071, c - ring * 0.7071
    sr = s * 0.056
    d.ellipse([ex - sr, ey - sr, ex + sr, ey + sr], fill=WARM)
    return img.resize((size, size), Image.Resampling.LANCZOS)


@functools.lru_cache(maxsize=1)
def _background() -> Image.Image:
    """One card's background: a 1×630 gradient stretched, plus a ring watermark."""
    strip = Image.new("RGB", (1, HEIGHT))
    for y in range(HEIGHT):
        t = y / (HEIGHT - 1)
        t = t * t * (3 - 2 * t)  # smoothstep, so the ramp has no visible seam
        strip.putpixel(
            (0, y),
            tuple(round(top + (bottom - top) * t)
                  for top, bottom in zip(BG_TOP, BG_BOTTOM, strict=True)),
        )
    bg = strip.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)

    wash = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(wash)
    cx, cy = 1160, 310
    for i, radius in enumerate(range(74, 390, 44)):
        alpha = 13 if i % 2 == 0 else 8
        d.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            outline=(*WARM, alpha),
            width=1,
        )
    d.ellipse([cx - 4, cy - 4, cx + 4, cy + 4], fill=(*COPPER, 60))
    ex, ey = cx - 206 * 0.7071, cy - 206 * 0.7071
    d.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(*COPPER, 50))
    return Image.alpha_composite(bg.convert("RGBA"), wash).convert("RGB")


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
def _tracked_width(text: str, font: ImageFont.ImageFont, tracking: float) -> float:
    return sum(text_width(ch, font) for ch in text) + tracking * max(0, len(text) - 1)


def _draw_tracked(
    draw: ImageDraw.ImageDraw,
    x: float,
    baseline: float,
    text: str,
    font: ImageFont.ImageFont,
    fill: tuple[int, int, int],
    tracking: float,
) -> None:
    """Letter-spaced caps, the way small labels are set on the site."""
    for ch in text:
        draw.text((x, baseline), ch, font=font, fill=fill, anchor="ls")
        x += text_width(ch, font) + tracking


def _draw_segments(
    draw: ImageDraw.ImageDraw,
    x: float,
    baseline: float,
    segments: list[tuple[str, tuple[int, int, int]]],
    font: ImageFont.ImageFont,
    tracking: float,
) -> None:
    for text, fill in segments:
        for ch in text:
            draw.text((x, baseline), ch, font=font, fill=fill, anchor="ls")
            x += text_width(ch, font) + tracking


def _chrome(draw: ImageDraw.ImageDraw) -> None:
    """The footer shared by every card: `MLAtoms` left, repository right."""
    draw.line([(MARGIN, 534), (WIDTH - MARGIN, 534)], fill=HAIRLINE, width=1)
    draw.text((MARGIN, 566), "MLAtoms", font=_font(17), fill=WARM, anchor="ls")
    draw.text(
        (WIDTH - MARGIN, 566),
        REPO,
        font=_font(16),
        fill=MUTED,
        anchor="rs",
    )


def _atom_card(atom: dict, index: int, total: int) -> Image.Image:
    card = _background().copy()
    d = ImageDraw.Draw(card)
    mark = _mark(64)
    card.paste(mark, (MARGIN, 64), mark)
    mono = _font(17, mono=True)

    chapter_id = str(atom.get("chapter_id", "")).strip()
    chapter_title = str(atom.get("chapter_title", "")).strip()
    eyebrow: list[tuple[str, tuple[int, int, int]]] = []
    if chapter_id:
        eyebrow.append((chapter_id, COPPER))
        eyebrow.append(("  ·  ", MUTED))
    if chapter_title:
        eyebrow.append((chapter_title.upper(), MUTED))
    _draw_segments(d, MARGIN + 64 + 22, 102, eyebrow, mono, 1.6)

    label = f"ATOM {index:03d} / {total}"
    _draw_tracked(
        d,
        WIDTH - MARGIN - _tracked_width(label, mono, 1.6),
        102,
        label,
        mono,
        MUTED,
        1.6,
    )

    lines, size = fit_title(str(atom.get("title", "")).strip() or "Untitled")
    title_font = _font(size, serif=True)
    lh = line_height(size)
    block = lh * len(lines)
    top = TITLE_TOP + max(0, (TITLE_BOTTOM - TITLE_TOP - block) // 2)
    for i, line in enumerate(lines):
        d.text((MARGIN, top + i * lh), line, font=title_font, fill=WARM, anchor="lt")

    variants = int(atom.get("variants", 0) or 0)
    tier = atom.get("tier", "")
    meta = f"{variants} {'VARIANT' if variants == 1 else 'VARIANTS'}"
    _draw_segments(
        d,
        MARGIN,
        506,
        [(meta, WARM), ("  ·  ", MUTED), (f"TIER {tier}", COPPER)],
        _font(18, mono=True),
        1.4,
    )
    _chrome(d)
    return card


def _generic_card(totals: dict, atoms_count: int) -> Image.Image:
    card = _background().copy()
    d = ImageDraw.Draw(card)
    mark = _mark(64)
    card.paste(mark, (MARGIN, 64), mark)

    eyebrow = "NUMPY  ·  ONE FILE PER ALGORITHM"
    mono = _font(17, mono=True)
    _draw_tracked(d, MARGIN + 64 + 22, 102, eyebrow, mono, MUTED, 1.6)
    _draw_tracked(
        d,
        WIDTH - MARGIN - _tracked_width("MLATOMS", mono, 1.6),
        102,
        "MLATOMS",
        mono,
        COPPER,
        1.6,
    )

    d.text((MARGIN, 168), "MLAtoms", font=_font(110, serif=True), fill=WARM, anchor="lt")
    d.text(
        (MARGIN, 330),
        "The periodic table of machine learning.",
        font=_font(30),
        fill=WARM,
        anchor="lt",
    )
    d.text(
        (MARGIN, 376),
        "One algorithm per file. Every variant of it. A derivation that fits on a page.",
        font=_font(21),
        fill=MUTED,
        anchor="lt",
    )

    chapters = int(totals.get("chapters", 0) or 0)
    atoms = int(totals.get("atoms", atoms_count) or atoms_count)
    variants = int(totals.get("variants", 0) or 0)
    stats = (
        f"{chapters:,} CHAPTERS  ·  {atoms:,} ATOMS  ·  {variants:,} VARIANTS"
    )
    _draw_tracked(d, MARGIN, 506, stats, _font(18, mono=True), COPPER, 1.4)
    _chrome(d)
    return card


# --------------------------------------------------------------------------- #
# Output
# --------------------------------------------------------------------------- #
def _safe_slug(value: str) -> str:
    """An atom slug as a relative POSIX path; refuses anything that could escape."""
    raw = str(value).strip()
    if not raw or raw.startswith("/") or "\\" in raw:
        raise ValueError(f"unsafe atom slug: {value!r}")
    parts = PurePosixPath(raw).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError(f"unsafe atom slug: {value!r}")
    return "/".join(parts)


def _save(card: Image.Image, target: Path) -> None:
    """Save an indexed PNG; at this size it is visually lossless and ~20 KB."""
    indexed = card.quantize(
        colors=256, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE
    )
    indexed.save(target, format="PNG", optimize=True)


def write_cards(out: Path, atoms: list[dict], totals: dict) -> list[str]:
    """Write the generic card and one card per atom; return paths relative to `out`.

    `atoms` entries need `slug`, `title`, `chapter_id`, `chapter_title`,
    `variants` and `tier`; `totals` needs `chapters`, `atoms` and `variants`.
    """
    out = Path(out)
    cards = out / "assets" / "og"

    # Validate every slug before writing anything, so a bad atom cannot leave a
    # half-written card set behind.
    slugs = [_safe_slug(atom["slug"]) for atom in atoms]

    cards.mkdir(parents=True, exist_ok=True)
    made = ["assets/og.png"]
    _save(_generic_card(totals, len(atoms)), out / "assets" / "og.png")

    total = int(totals.get("atoms", 0) or len(atoms))
    for index, (atom, slug) in enumerate(zip(atoms, slugs, strict=True), start=1):
        target = cards / f"{slug}.png"
        target.parent.mkdir(parents=True, exist_ok=True)
        _save(_atom_card(atom, index, total), target)
        made.append(f"assets/og/{slug}.png")
    return made
