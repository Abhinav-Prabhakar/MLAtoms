#!/usr/bin/env python3
"""Search index helpers for MLAtoms.

The site generator writes one page entry per page. Atoms additionally get one
entry per variant, and every atom gets a source entry. This module builds those
extra entries and rewrites atom HTML so each variant has a stable deep-link
target.

The module is deliberately dependency-free: `site.py` imports it during a build,
and the tests exercise it with literal fragments rather than a full build.
"""

from __future__ import annotations

import re

VARIANT_WEIGHT = 0.94
SOURCE_WEIGHT = 0.55
SUMMARY_LIMIT = 280
SOURCE_LIMIT = 1200

_SLUG = re.compile(r"[a-z0-9_]+")
_PRE = re.compile(r"<pre\b[^>]*>.*?</pre\s*>", re.IGNORECASE | re.DOTALL)


def variant_slug(name: str) -> str:
    """Return the anchor id for a variant name.

    Every name in `catalog.json` is already a valid HTML id (`[a-z0-9_]+`).
    Anything else would produce a broken or ambiguous fragment link, so it
    fails the build instead of being silently rewritten.
    """
    if not isinstance(name, str) or _SLUG.fullmatch(name) is None:
        raise ValueError(f"invalid variant name: {name!r}")
    return name


def _has_id(body: str, name: str) -> bool:
    """True when the fragment already resolves, either to a heading or a span."""
    return re.search(rf'(?<![\w-])id="{re.escape(name)}"', body) is not None


def _pre_ranges(body: str) -> list[tuple[int, int]]:
    return [(match.start(), match.end()) for match in _PRE.finditer(body)]


def _last_outside_pre(
    body: str, needle: str, end: int, ranges: list[tuple[int, int]]
) -> int:
    """Last `needle` before `end` that is not inside a `<pre>` block."""
    pos = body.rfind(needle, 0, end)
    while pos != -1:
        if not any(start <= pos < stop for start, stop in ranges):
            return pos
        pos = body.rfind(needle, 0, pos)
    return -1


def _inside_row(body: str, pos: int, ranges: list[tuple[int, int]]) -> bool:
    """True when `pos` is after an open `<tr>` and before its nearest close."""
    opened = _last_outside_pre(body, "<tr", pos, ranges)
    closed = _last_outside_pre(body, "</tr>", pos, ranges)
    return opened != -1 and opened > closed


def _first_outside_pre(
    body: str,
    needle: str,
    ranges: list[tuple[int, int]],
    *,
    row_only: bool = False,
) -> int:
    """Index of the first `needle` outside every `<pre>` block.

    With `row_only`, a match only counts when it sits between `<tr>` and
    `</tr>`; a row that has already closed does not extend into later prose.
    """
    pos = body.find(needle)
    while pos != -1:
        outside = not any(start <= pos < end for start, end in ranges)
        if outside and (not row_only or _inside_row(body, pos, ranges)):
            return pos
        pos = body.find(needle, pos + 1)
    return -1


def anchor_variants(body: str, names: list[str]) -> tuple[str, list[str]]:
    """Give every variant a deep-link target in an atom's rendered HTML.

    A `<code>name</code>` inside a table row wins over an earlier prose mention,
    so the fragment lands on the variant's table entry. When no row contains the
    name (VAE- or naive-Bayes-style prose definitions), the first occurrence
    outside `<pre>` is used instead. Nothing is wrapped twice, nothing inside a
    code block is touched, and an id that already exists (a heading anchor or a
    previously wrapped span) is left exactly as it is. A name with no occurrence
    outside `<pre>` gets an empty span appended at the very end, so every name
    in the result is a working fragment.

    Returns the rewritten body and every name in input order.
    """
    out = body
    anchored: list[str] = []
    missing: list[str] = []

    for name in names:
        slug = variant_slug(name)
        if _has_id(out, slug):
            anchored.append(name)
            continue

        needle = f"<code>{slug}</code>"
        ranges = _pre_ranges(out)
        pos = _first_outside_pre(out, needle, ranges, row_only=True)
        if pos == -1:
            pos = _first_outside_pre(out, needle, ranges)
        if pos == -1:
            anchored.append(name)
            if slug not in missing:
                missing.append(slug)
            continue

        wrapped = f'<span class="variant-ref" id="{slug}">{needle}</span>'
        out = out[:pos] + wrapped + out[pos + len(needle) :]
        anchored.append(name)

    for slug in missing:
        out += f'<span class="variant-ref" id="{slug}"></span>'
    return out, anchored


def variant_entries(
    page_out: str,
    atom_title: str,
    context: str,
    summary: str,
    names: list[str],
) -> list[dict]:
    """One search entry per atom variant, pointing at its anchor on the page."""
    excerpt = summary[:SUMMARY_LIMIT]
    label = f"{atom_title} · {context}"
    description = f"{atom_title} — {context}"
    return [
        {
            "u": f"{page_out}#{variant_slug(name)}",
            "t": name,
            "k": label,
            "c": "variant",
            "d": description,
            "b": excerpt,
            "w": VARIANT_WEIGHT,
        }
        for name in names
    ]


def source_entry(
    page_out: str,
    title: str,
    context: str,
    description: str,
    source_text: str,
) -> dict:
    """A search entry for a highlighted source listing.

    The excerpt is raw source text, not Markdown-stripped text, so identifiers
    such as `_fit_counts` and `feature_log_prob_` keep their underscores.
    """
    return {
        "u": page_out,
        "t": title,
        "k": context,
        "c": "source",
        "d": description,
        "b": source_text[:SOURCE_LIMIT],
        "w": SOURCE_WEIGHT,
    }
