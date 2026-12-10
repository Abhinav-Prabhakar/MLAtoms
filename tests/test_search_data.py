"""Tests for `tools/search_data.py`, the variant and source index helpers.

The full build is covered by `test_site.py`; these tests keep the anchor and
entry contract local, so a broken fragment URL or an accidental wrap inside a
code block fails without a browser or a site build.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def load_search_data():
    """Load `tools/search_data.py` under a private name, like `test_site.py`."""
    spec = importlib.util.spec_from_file_location(
        "mlatoms_search_data", ROOT / "tools" / "search_data.py"
    )
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


search_data = load_search_data()


def wrap(name: str, code: str | None = None) -> str:
    """The exact wrapper the module should produce around a code element."""
    return (
        f'<span class="variant-ref" id="{name}">'
        f"{code if code is not None else f'<code>{name}</code>'}"
        "</span>"
    )


# --------------------------------------------------------------------------- #
# variant_slug
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("name", ["relu", "gelu_erf", "log_softmax", "2sls", "a_b_c9"])
def test_variant_slug_accepts_catalog_names(name: str) -> None:
    assert search_data.variant_slug(name) == name


@pytest.mark.parametrize(
    "name", ["", "ReLU", "gelu-erf", "gelu erf", "gelu.erf", "relu!", "<code>relu</code>"]
)
def test_variant_slug_rejects_names_that_are_not_html_ids(name: str) -> None:
    with pytest.raises(ValueError):
        search_data.variant_slug(name)


def test_variant_slug_rejects_non_strings() -> None:
    with pytest.raises(ValueError):
        search_data.variant_slug(None)


# --------------------------------------------------------------------------- #
# anchor_variants
# --------------------------------------------------------------------------- #
def test_wraps_the_first_variant_in_a_table_row() -> None:
    body = (
        "<table><tbody>"
        "<tr><td><code>relu</code></td><td>zero below zero</td></tr>"
        "<tr><td><code>gelu_erf</code></td><td>the exact erf form</td></tr>"
        "</tbody></table>"
    )

    new, anchored = search_data.anchor_variants(body, ["relu", "gelu_erf"])

    assert anchored == ["relu", "gelu_erf"]
    assert f"<tr><td>{wrap('relu')}</td><td>zero below zero</td></tr>" in new
    assert f"<tr><td>{wrap('gelu_erf')}</td><td>the exact erf form</td></tr>" in new
    assert new.count('class="variant-ref"') == 2


def test_a_table_row_is_preferred_over_an_earlier_prose_mention() -> None:
    body = (
        "<p>Most networks start with <code>relu</code> because it is cheap.</p>"
        "<table><tbody>"
        "<tr><td><code>relu</code></td><td>zero below zero</td></tr>"
        "<tr><td><code>gelu_erf</code></td><td>the exact erf form</td></tr>"
        "</tbody></table>"
    )

    new, anchored = search_data.anchor_variants(body, ["relu", "gelu_erf"])

    assert anchored == ["relu", "gelu_erf"]
    assert "<p>Most networks start with <code>relu</code> because it is cheap.</p>" in new
    assert f"<tr><td>{wrap('relu')}</td><td>zero below zero</td></tr>" in new
    assert f"<tr><td>{wrap('gelu_erf')}</td><td>the exact erf form</td></tr>" in new
    assert new.count('id="relu"') == 1


def test_a_prose_mention_is_used_when_no_table_row_exists() -> None:
    body = "<p>In the paper <code>standard</code> is the reference model.</p>"

    new, anchored = search_data.anchor_variants(body, ["standard"])

    assert anchored == ["standard"]
    assert new == f"<p>In the paper {wrap('standard')} is the reference model.</p>"


def test_a_closed_table_row_does_not_capture_a_later_prose_mention() -> None:
    table = (
        "<table><tbody><tr><td><code>other</code></td></tr></tbody></table>"
    )
    body = f"{table}<p><code>relu</code> appears after the table.</p>"

    new, anchored = search_data.anchor_variants(body, ["relu"])

    assert anchored == ["relu"]
    assert new == f"{table}<p>{wrap('relu')} appears after the table.</p>"


def test_only_the_first_occurrence_is_wrapped() -> None:
    body = "<p><code>elu</code> first</p><p><code>elu</code> second</p>"

    new, anchored = search_data.anchor_variants(body, ["elu"])

    assert anchored == ["elu"]
    assert new == f"<p>{wrap('elu')} first</p><p><code>elu</code> second</p>"
    assert new.count('id="elu"') == 1


def test_wraps_vae_style_bold_code() -> None:
    body = (
        "<p><strong><code>standard</code></strong> — the original.</p>"
        "<p><strong><code>conditional</code></strong> — the labelled model.</p>"
    )

    new, anchored = search_data.anchor_variants(body, ["standard", "conditional"])

    assert anchored == ["standard", "conditional"]
    assert new == (
        f"<p><strong>{wrap('standard')}</strong> — the original.</p>"
        f"<p><strong>{wrap('conditional')}</strong> — the labelled model.</p>"
    )


def test_code_inside_pre_is_never_wrapped() -> None:
    body = (
        '<pre class="highlight"><code><span class="k">def</span> '
        '<span class="nf">relu</span>(x):\n    return x</code></pre>'
        "<pre><code>gelu_erf</code></pre>"
        "<p><code>relu</code> and <code>gelu_erf</code> outside.</p>"
    )

    new, anchored = search_data.anchor_variants(body, ["relu", "gelu_erf"])

    assert anchored == ["relu", "gelu_erf"]
    assert '<span class="nf">relu</span>(x)' in new
    assert "<pre><code>gelu_erf</code></pre>" in new
    assert new.count('class="variant-ref"') == 2
    assert f"<p>{wrap('relu')} and {wrap('gelu_erf')} outside.</p>" in new


def test_a_name_only_inside_pre_gets_an_end_anchor() -> None:
    body = "<pre><code>crf</code></pre>"

    new, anchored = search_data.anchor_variants(body, ["crf"])

    assert anchored == ["crf"]
    assert new == body + wrap("crf", "")


@pytest.mark.parametrize(
    ("long_name", "short_name"),
    [("leaky_relu", "relu"), ("log_softmax", "softmax"), ("gelu_erf", "gelu")],
)
def test_a_name_does_not_match_inside_a_longer_code_name(
    long_name: str, short_name: str
) -> None:
    body = f"<p><code>{long_name}</code></p><p><code>{short_name}</code></p>"

    new, anchored = search_data.anchor_variants(body, [short_name])

    assert anchored == [short_name]
    assert f"<p><code>{long_name}</code></p>" in new
    assert f"<p>{wrap(short_name)}</p>" in new
    assert new.count('class="variant-ref"') == 1


def test_missing_names_get_empty_end_anchors_in_input_order() -> None:
    body = "<p>No variants here.</p>"

    new, anchored = search_data.anchor_variants(body, ["crf", "kelly"])

    assert anchored == ["crf", "kelly"]
    assert new == body + wrap("crf", "") + wrap("kelly", "")


def test_present_and_missing_names_both_get_anchors_in_input_order() -> None:
    body = "<p><code>relu</code></p>"

    new, anchored = search_data.anchor_variants(body, ["crf", "relu", "kelly"])

    assert anchored == ["crf", "relu", "kelly"]
    assert wrap("relu") in new
    assert new.endswith(wrap("crf", "") + wrap("kelly", ""))


def test_anchored_names_follow_input_order_not_document_order() -> None:
    body = "<p><code>relu</code></p><p><code>gelu_erf</code></p>"

    _, anchored = search_data.anchor_variants(body, ["gelu_erf", "relu"])

    assert anchored == ["gelu_erf", "relu"]


def test_an_existing_id_counts_as_an_anchor_and_is_left_alone() -> None:
    body = '<h2 id="relu">ReLU</h2><p><code>relu</code> appears later.</p>'

    new, anchored = search_data.anchor_variants(body, ["relu"])

    assert anchored == ["relu"]
    assert new == body


def test_an_existing_variant_span_is_not_wrapped_again() -> None:
    body = f"<p>{wrap('gelu_erf')}</p>"

    new, anchored = search_data.anchor_variants(body, ["gelu_erf"])

    assert anchored == ["gelu_erf"]
    assert new == body


def test_an_id_that_merely_ends_with_the_name_does_not_count() -> None:
    body = '<h2 id="leaky_relu">Leaky ReLU</h2><p><code>relu</code></p>'

    new, anchored = search_data.anchor_variants(body, ["relu"])

    assert anchored == ["relu"]
    assert '<h2 id="leaky_relu">Leaky ReLU</h2>' in new
    assert wrap("relu") in new


def test_html_entities_and_unrelated_bytes_are_preserved() -> None:
    body = '<p>café &amp; crème &lt;tag&gt;</p><p><code>relu</code></p>'

    new, _ = search_data.anchor_variants(body, ["relu"])

    assert new == body.replace("<code>relu</code>", wrap("relu"))


def test_anchoring_is_idempotent() -> None:
    body = "<p><code>relu</code></p>"

    once, _ = search_data.anchor_variants(body, ["relu"])
    twice, anchored = search_data.anchor_variants(once, ["relu"])

    assert twice == once
    assert anchored == ["relu"]


def test_no_names_leaves_the_body_unchanged() -> None:
    body = "<p><code>relu</code></p>"

    assert search_data.anchor_variants(body, []) == (body, [])


def test_anchor_variants_rejects_invalid_names() -> None:
    with pytest.raises(ValueError):
        search_data.anchor_variants("<p><code>relu</code></p>", ["Not An Id"])


# --------------------------------------------------------------------------- #
# variant_entries
# --------------------------------------------------------------------------- #
def test_variant_entries_have_the_contract_schema_and_fragment_urls() -> None:
    summary = "Activations are the nonlinearity that makes depth useful."

    entries = search_data.variant_entries(
        "00-primitives/activations.html",
        "Activations",
        "00 · Primitives",
        summary,
        ["relu", "gelu_erf"],
    )

    assert len(entries) == 2
    assert set(entries[0]) == {"u", "t", "k", "c", "d", "b", "w"}
    assert entries[0] == {
        "u": "00-primitives/activations.html#relu",
        "t": "relu",
        "k": "Activations · 00 · Primitives",
        "c": "variant",
        "d": "Activations — 00 · Primitives",
        "b": summary,
        "w": 0.94,
    }
    assert entries[1]["u"] == "00-primitives/activations.html#gelu_erf"
    assert entries[1]["t"] == "gelu_erf"
    assert entries[1]["b"] == summary


def test_variant_entries_clip_long_summaries_to_280_chars() -> None:
    summary = "x" * 500

    entry = search_data.variant_entries("x.html", "X", "00 · Y", summary, ["relu"])[0]

    assert entry["b"] == summary[:280]
    assert len(entry["b"]) == 280


def test_variant_entries_leave_a_short_summary_untouched() -> None:
    summary = "Activations are the nonlinearity that makes depth useful."

    entry = search_data.variant_entries("x.html", "X", "00 · Y", summary, ["relu"])[0]

    assert entry["b"] == summary


def test_variant_entries_reject_invalid_names() -> None:
    with pytest.raises(ValueError):
        search_data.variant_entries("x.html", "X", "00 · Y", "summary", ["Not An Id"])


# --------------------------------------------------------------------------- #
# source_entry
# --------------------------------------------------------------------------- #
def test_source_entry_has_the_contract_schema() -> None:
    source = (
        '"""Activations."""\n'
        "import numpy as np\n"
        "\n"
        "\n"
        "def _sigmoid(x: np.ndarray) -> np.ndarray:\n"
        "    return 0.5 * (1.0 + np.tanh(0.5 * x))\n"
    )

    entry = search_data.source_entry(
        "00-primitives/activations.py.html",
        "activations.py",
        "Activations · 00 · Primitives",
        "Source of activations.py: 17 variants.",
        source,
    )

    assert set(entry) == {"u", "t", "k", "c", "d", "b", "w"}
    assert entry == {
        "u": "00-primitives/activations.py.html",
        "t": "activations.py",
        "k": "Activations · 00 · Primitives",
        "c": "source",
        "d": "Source of activations.py: 17 variants.",
        "b": source,
        "w": 0.55,
    }


def test_source_entry_keeps_identifiers_and_caps_at_1200_chars() -> None:
    source = "def _fit_counts(self, X, y):\n    return X\n" * 100

    entry = search_data.source_entry("x.py.html", "x.py", "X · 00 · Y", "d", source)

    assert len(entry["b"]) <= 1200
    assert entry["b"] == source[:1200]
    assert "def _fit_counts(self, X, y):" in entry["b"]
