# The website

The repository is the source of truth; the site is a projection of it.

`tools/site.py` reads every `README.md`, every atom companion, every file under
`docs/` and every implemented `.py`, and writes a static site into `docs/` with
no framework, no client-side routing and no database. The Markdown sources stay
where they are, so the site and the repository share one tree. One Markdown file
in, one HTML file out, at the same path relative to the site root:

```
05-probabilistic/mcmc.md       →  05-probabilistic/mcmc.html
05-probabilistic/mcmc.py       →  05-probabilistic/mcmc.py.html   (highlighted listing)
05-probabilistic/README.md     →  05-probabilistic/index.html
README.md                      →  index.html
```

The atom's own `.py` is also copied beside its listing, so the "Raw file" link
serves the exact thing that is in the repository; its `.md` companion is copied
too, so "Copy Markdown" can fetch the source without a separate API.

## Why not a docs framework

MkDocs, Docusaurus and VitePress all solve a different problem: a hand-written
site with a navigation tree. Here the navigation *is* `catalog.json`, the pages
*are* the Markdown, and the only templating needed is a page shell. A generator
with no plugin churn, no Node toolchain, and one `check` pass for the whole site
stays maintainable.

## Commands

```bash
uv run python tools/site.py build    # write docs/
uv run python tools/site.py check    # build, then fail on any broken link
uv run python tools/site.py assets   # re-render only the icons and social cards
python3 -m http.server 8765 -d docs  # preview at localhost:8765
```

`build` empties the output tree first, keeping the top-level `docs/*.md`
sources, which are the input as well as part of the published tree.

`check` is the contract, and it is run before every commit:

- every page has a title, description, canonical URL, Open Graph and Twitter
  card, structured data and the stylesheet;
- no link points at a `.md` file, and no Markdown leaks into rendered HTML; the
  only Markdown files in the output are the documentation sources and the atom
  companions copied beside their pages for “Copy as Markdown”;
- every local `href` and `src` resolves on disk;
- every page and source listing is in the search index, and every indexed
  variant fragment has a matching anchor on its atom page;
- every atom has a generated 1200×630 social card and a Markdown download;
- the sitemap lists exactly the pages that exist, and `llms.txt` /
  `llms-full.txt` are present;
- every implemented atom has both a companion page and a source listing.

An atom that is in the catalog but not yet implemented is *not* a broken link:
its row is written as a muted `<span>` labelled "not implemented yet". That is
why the chapter indexes can list the whole plan while the site stays green.

## What the pages carry

| Piece | Source | Notes |
|:--|:--|:--|
| Home | `README.md` | the centred title block is replaced by the hero |
| Chapter | `<chapter>/README.md` | the generated atom table links every title to its atom page and every variant to its row |
| Atom | `<stem>.md` | its own subtitle line is folded into the page meta bar |
| Source | `<stem>.py` | Pygments listing, line count, raw copy button |
| Documents | `docs/*.md` | index generated from the files |
| Search | all of the above | `search-index.json`: pages, 1,700+ variants and source listings; a variant result deep-links to its table row. Scopes filter All / Atoms / Docs, and `c:` `v:` `a:` `d:` `s:` prefix a query; the empty dialog remembers five atoms and five searches |
| Markdown | atom companions | the original `.md` is served beside the page, and `Copy Markdown` fetches it |

Math is rendered by MathJax from the same `$…$` and `$$…$$` the repository uses,
so a formula that renders on GitHub renders here. Every equation keeps its TeX
source on the wrapper, so selecting one and copying puts `$…$` or `$$…$$` on the
clipboard instead of SVG glyphs, even when the selection mixes prose and math.
The `mdmath` check in `tools/catalog.py` runs first and refuses
`\operatorname`, which GitHub's sanitizer will not render.

## Assets

Everything in `docs/assets/` comes from `tools/site_assets/` (stylesheet,
scripts, favicon) or is drawn at build time by Pillow: the ICO, the Apple touch
icon, a 1200×630 card for every atom, and the generic social card, whose figures
are read from the catalog so it can never disagree with the site.

`llms.txt` is a compact index for language models; `llms-full.txt` carries the
whole Markdown corpus. Both are generated from the same catalog and sources.

A small service worker caches visited pages and the search index, so previously
read atoms survive a lost connection. It is copied to the site root (`docs/sw.js`)
rather than `docs/assets/`, because a worker's scope is limited to its directory
and it has to see page navigations. It is registered from `site.js`, and its
cache names are tied to the asset hash, so a deploy never serves yesterday's
stylesheet.

## Design

Warm paper in light mode, near-black in dark, one copper accent
(`#a8481f` / `#ff8f63`), serif headings against a system sans body, and no
gradients. The appearance menu offers System, Light and Dark; System follows the
device, an explicit choice writes `localStorage`, and a tiny inline script
applies it before first paint so the page never flashes. `/` or `⌘K` opens
search, `[` and `]` walk the pager, `t` opens the theme menu, and `?` shows the
shortcut sheet. Every control is reachable with the keyboard and visible on
focus.

## Deployment

GitHub Pages serves `main` / `docs` directly: no workflow, no deploy branch and
no build step outside this repository. `uv run python tools/site.py check` must
pass before the `docs/` tree is committed; `.nojekyll` keeps Pages from running
the output through Jekyll. The site is served from
<https://abhinav-prabhakar.github.io/MLAtoms/>.
