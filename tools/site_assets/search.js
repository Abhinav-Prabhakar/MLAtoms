/* MLAtoms — search: weighted index search, scopes, recent atoms and history. */
(() => {
  "use strict";

  const dialog = document.querySelector("dialog.search");
  if (!dialog) return;

  // A second copy of this script must not double-bind or rebuild the dialog.
  if (dialog.__mlatomsSearch) return;
  dialog.__mlatomsSearch = true;

  const form = dialog.querySelector(".search__form");
  const input =
    dialog.querySelector("input[type=search]") || dialog.querySelector("input[name=q]");
  const list = dialog.querySelector(".search__results");
  let status = dialog.querySelector(".search__status");

  if (!input || !list) return;

  if (!status) {
    status = document.createElement("p");
    status.className = "search__status search__hint";
    status.setAttribute("role", "status");
    status.setAttribute("aria-live", "polite");
    status.setAttribute("aria-atomic", "true");
    status.textContent = "Type to search atoms, variants, chapters and docs.";
    dialog.appendChild(status);
  }

  const body = document.body;
  let root = body && body.dataset.root ? body.dataset.root : "./";
  if (!root.endsWith("/")) root += "/";

  const HINT =
    (status.textContent || "").trim() ||
    "Type to search atoms, variants, chapters and docs.";

  const DEBOUNCE = 90;
  const RESULT_LIMIT = 9;
  const RECENT_LIMIT = 5;
  const HISTORY_LIMIT = 5;
  const RECENT_KEY = "mlatoms-recent";
  const HISTORY_KEY = "mlatoms-search-history";
  const EXAMPLES = ["kmeans", "gelu", "crf", "attention", "kelly"];

  const TYPE_META = {
    atom: { kind: "atom", label: "atom" },
    variant: { kind: "variant", label: "variant" },
    chapter: { kind: "chapter", label: "chapter" },
    doc: { kind: "doc", label: "doc" },
    "docs-index": { kind: "doc", label: "doc" },
    source: { kind: "source", label: "source" },
    home: { kind: "home", label: "page" },
  };

  const PREFIX_KINDS = {
    a: ["atom"],
    c: ["chapter"],
    d: ["doc", "docs-index"],
    s: ["source"],
    v: ["variant"],
  };

  const PREFIX_LABELS = {
    a: "atoms",
    c: "chapters",
    d: "docs",
    s: "sources",
    v: "variants",
  };

  const SCOPE_KINDS = {
    all: null,
    atoms: ["atom", "variant"],
    docs: ["doc", "docs-index"],
  };

  let index = null;
  let indexRequest = null;
  let indexFailed = false;
  let active = -1;
  let scope = "all";
  let timer = 0;
  let renderToken = 0;
  let lastQuery = "";
  let lastOpener = null;

  /* ------------------------------------------------------------ helpers -- */

  function textValue(value) {
    if (Array.isArray(value)) return value.join(" ");
    return typeof value === "string" ? value : "";
  }

  function normalize(value) {
    return textValue(value).toLowerCase();
  }

  function countOccurrences(haystack, needle) {
    if (!needle) return 0;
    let count = 0;
    let at = haystack.indexOf(needle);
    while (at !== -1) {
      count += 1;
      at = haystack.indexOf(needle, at + needle.length);
    }
    return count;
  }

  function readJSON(key) {
    try {
      const raw = localStorage.getItem(key);
      return raw ? JSON.parse(raw) : null;
    } catch (err) {
      return null;
    }
  }

  function writeJSON(key, value) {
    try {
      localStorage.setItem(key, JSON.stringify(value));
    } catch (err) {
      /* private mode or full storage: recents are optional */
    }
  }

  function readRecentAtoms() {
    const data = readJSON(RECENT_KEY);
    if (!Array.isArray(data)) return [];
    const seen = new Set();
    const items = [];
    for (const item of data) {
      if (!item || typeof item !== "object") continue;
      const u = typeof item.u === "string" ? item.u : "";
      const t = typeof item.t === "string" ? item.t : "";
      if (!u || !t || !/^\/(?!\/)/.test(u) || u.includes("\\") || seen.has(u)) {
        continue;
      }
      seen.add(u);
      items.push({
        u,
        t,
        c: typeof item.c === "string" ? item.c : "",
      });
      if (items.length >= RECENT_LIMIT) break;
    }
    return items;
  }

  function recordRecentAtom() {
    if (!body || body.dataset.kind !== "atom") return;
    const title = (body.dataset.pageTitle || "").trim();
    if (!title) return;
    const url = location.pathname;
    if (!url) return;
    const item = {
      u: url,
      t: title,
      c: (body.dataset.pageContext || "").trim(),
    };
    const next = [item, ...readRecentAtoms().filter((entry) => entry.u !== url)].slice(
      0,
      RECENT_LIMIT
    );
    writeJSON(RECENT_KEY, next);
  }

  function readHistory() {
    const data = readJSON(HISTORY_KEY);
    if (!Array.isArray(data)) return [];
    const seen = new Set();
    const items = [];
    for (const value of data) {
      if (typeof value !== "string") continue;
      const query = value.trim();
      const key = query.toLowerCase();
      if (!query || seen.has(key)) continue;
      seen.add(key);
      items.push(query);
      if (items.length >= HISTORY_LIMIT) break;
    }
    return items;
  }

  function recordSearch(value) {
    const query = String(value == null ? "" : value).trim();
    if (!query) return;
    if (!parseQuery(query).terms.length) return;
    const key = query.toLowerCase();
    const next = [
      query,
      ...readHistory().filter((item) => item.toLowerCase() !== key),
    ].slice(0, HISTORY_LIMIT);
    writeJSON(HISTORY_KEY, next);
  }

  function entryKind(entry) {
    if (typeof entry.c === "string" && entry.c) return entry.c;
    // Compatibility with indexes built before `c` was added.
    const url = textValue(entry.u);
    if (url.includes("#")) return "variant";
    if (/\.py\.html$/.test(url)) return "source";
    if (/(^|\/)index\.html$/.test(url)) {
      if (url === "index.html" || url === "./index.html") return "home";
      if (url.startsWith("docs/")) return "docs-index";
      return "chapter";
    }
    return "atom";
  }

  function typeMeta(kind) {
    return TYPE_META[kind] || { kind: "home", label: "page" };
  }

  function parseQuery(raw) {
    const trimmed = String(raw == null ? "" : raw).trim();
    const match = /^([acdvs]):\s*(.*)$/i.exec(trimmed);
    const prefix = match ? match[1].toLowerCase() : "";
    const rest = match ? match[2] : trimmed;
    return {
      prefix,
      terms: rest.toLowerCase().split(/\s+/).filter(Boolean),
    };
  }

  function kindAllowed(kind, prefix) {
    const allowedByPrefix = PREFIX_KINDS[prefix];
    if (allowedByPrefix && !allowedByPrefix.includes(kind)) return false;
    const allowedByScope = SCOPE_KINDS[scope];
    if (allowedByScope && !allowedByScope.includes(kind)) return false;
    return true;
  }

  function scoreEntry(entry, terms) {
    const title = normalize(entry.t);
    const kind = entryKind(entry);
    const context = normalize(entry.k);
    const variants = normalize(entry.v);
    const description = normalize(entry.d);
    const bodyText = normalize(entry.b);
    let total = 0;
    for (const term of terms) {
      let score = 0;
      if (kind === "variant") {
        // A variant is its identifier: the atom's prose is already reachable
        // through the atom entry, so it must not put `grn` in a `gelu` search.
        if (title.includes(term)) score += title.startsWith(term) ? 20 : 14;
        if (context.includes(term)) score += 4;
      } else {
        // title > variant > description > body, so a body match alone can
        // never outweigh a description match.
        if (title.includes(term)) score += title.startsWith(term) ? 20 : 14;
        if (variants.includes(term)) score += 8;
        if (description.includes(term)) score += 5;
        const hits = countOccurrences(bodyText, term);
        if (hits) score += Math.min(hits, 3);
      }
      if (!score) return 0;
      total += score;
    }
    const weight = entry.w == null ? 0.7 : Number(entry.w);
    return total * (Number.isFinite(weight) ? weight : 0.7);
  }

  function snippet(entry, terms) {
    const bodyText = textValue(entry.b);
    const description = textValue(entry.d);
    const title = textValue(entry.t);
    const hasTerm = (value) => {
      const lower = value.toLowerCase();
      return terms.some((term) => lower.includes(term));
    };

    let text = bodyText;
    if (!hasTerm(bodyText)) {
      if (hasTerm(description)) text = description;
      else if (!bodyText) text = description || title;
    }
    if (!text) text = description || title;

    const lower = text.toLowerCase();
    let at = -1;
    for (const term of terms) {
      const found = lower.indexOf(term);
      if (found !== -1 && (at === -1 || found < at)) at = found;
    }
    if (at === -1) {
      const clipped = text.slice(0, 132).trim();
      return clipped + (text.length > 132 ? "…" : "");
    }
    const start = Math.max(0, at - 48);
    const end = Math.min(text.length, at + 104);
    return (
      (start > 0 ? "…" : "") +
      text.slice(start, end).trim() +
      (end < text.length ? "…" : "")
    );
  }

  function markTerms(container, text, terms) {
    const lower = text.toLowerCase();
    const hits = [];
    for (const term of terms) {
      if (!term) continue;
      let at = lower.indexOf(term);
      while (at !== -1) {
        hits.push([at, at + term.length]);
        at = lower.indexOf(term, at + term.length);
      }
    }
    hits.sort((a, b) => a[0] - b[0]);
    const merged = [];
    for (const hit of hits) {
      const last = merged[merged.length - 1];
      if (last && hit[0] <= last[1]) last[1] = Math.max(last[1], hit[1]);
      else merged.push([hit[0], hit[1]]);
    }
    let cursor = 0;
    for (const [from, to] of merged) {
      if (from > cursor) {
        container.appendChild(document.createTextNode(text.slice(cursor, from)));
      }
      const mark = document.createElement("mark");
      mark.textContent = text.slice(from, to);
      container.appendChild(mark);
      cursor = to;
    }
    if (cursor < text.length) {
      container.appendChild(document.createTextNode(text.slice(cursor)));
    }
  }

  function totalsTitle() {
    const totals = (dialog.dataset.totals || "").trim();
    if (!totals) return "Search atoms, variants, chapters and docs.";
    if (/^search\b/i.test(totals)) {
      return /[.!?]$/.test(totals) ? totals : totals + ".";
    }
    const parts = totals.split(/\s*[·•|]\s*/).filter(Boolean);
    let joined = parts[0] || "";
    if (parts.length === 2) joined = parts[0] + " and " + parts[1];
    else if (parts.length > 2) {
      joined = parts.slice(0, -1).join(", ") + " and " + parts[parts.length - 1];
    }
    joined = joined.replace(/[.!?]+$/, "");
    if (!joined) return "Search atoms, variants, chapters and docs.";
    return "Search " + joined + ".";
  }

  function setStatus(text) {
    if (status) status.textContent = text;
  }

  function hrefFor(entry) {
    return root + textValue(entry.u).replace(/^\/+/, "");
  }

  // A result can point at a fragment of the page it was launched from — the
  // common case for a variant. Closing the modal first would otherwise reset
  // the scroll the browser just performed.
  function samePageHash(href) {
    try {
      const url = new URL(href, window.location.href);
      if (url.origin !== window.location.origin) return "";
      if (url.pathname !== window.location.pathname) return "";
      if (url.search !== window.location.search) return "";
      return url.hash;
    } catch (err) {
      return "";
    }
  }

  function goToResult(href) {
    const hash = samePageHash(href);
    if (!hash) {
      closeDialog();
      window.location.href = href;
      return;
    }
    const finish = () => {
      window.location.hash = hash;
      let target = null;
      try {
        target = document.getElementById(decodeURIComponent(hash.slice(1)));
      } catch (err) {
        target = null;
      }
      if (target) target.scrollIntoView({ behavior: "instant", block: "start" });
    };
    if (!dialog.open) {
      finish();
      return;
    }
    // A modal dialog ignores scrolling until its `close` event has run; wait
    // for that event so the deep link lands on the variant row.
    dialog.addEventListener("close", finish, { once: true });
    closeDialog();
  }

  function resultLinks() {
    return Array.from(list.querySelectorAll("a"));
  }

  function setActive(next) {
    const links = resultLinks();
    if (!links.length) return;
    const count = links.length;
    active = next < 0 ? count - 1 : next >= count ? 0 : next;
    links.forEach((link, position) => {
      link.classList.toggle("is-active", position === active);
    });
    const current = links[active];
    if (current && typeof current.scrollIntoView === "function") {
      current.scrollIntoView({ block: "nearest" });
    }
  }

  function currentLink() {
    const links = resultLinks();
    if (!links.length) return null;
    return links[active >= 0 && active < links.length ? active : 0];
  }

  /* --------------------------------------------------------------- index -- */

  function loadIndex() {
    if (index !== null) return Promise.resolve(index);
    if (indexRequest) return indexRequest;
    if (typeof fetch !== "function") {
      index = [];
      indexFailed = true;
      return Promise.resolve(index);
    }
    indexRequest = fetch(root + "search-index.json")
      .then((response) => {
        if (response && response.ok === false) {
          indexFailed = true;
          return [];
        }
        return response ? response.json() : [];
      })
      .then((data) => {
        const rows = Array.isArray(data)
          ? data
          : data && Array.isArray(data.entries)
            ? data.entries
            : null;
        if (!rows) {
          indexFailed = true;
          index = [];
          return index;
        }
        index = rows.filter(
          (entry) =>
            entry &&
            typeof entry === "object" &&
            typeof entry.u === "string" &&
            entry.u.length > 0 &&
            typeof entry.t === "string"
        );
        return index;
      })
      .catch(() => {
        indexFailed = true;
        index = [];
        return index;
      });
    return indexRequest;
  }

  /* ------------------------------------------------------------- results -- */

  function resetResults() {
    active = -1;
    list.textContent = "";
    list.hidden = true;
  }

  function renderResults(results, terms) {
    active = -1;
    list.textContent = "";
    if (!results.length) {
      list.hidden = true;
      empty.hidden = true;
      setStatus(
        indexFailed
          ? "Search is unavailable right now."
          : "No matches. Try an algorithm name, a variant, or a chapter."
      );
      return;
    }

    empty.hidden = true;
    list.hidden = false;
    const fragment = document.createDocumentFragment();
    for (const entry of results) {
      const meta = typeMeta(entryKind(entry));
      const item = document.createElement("li");
      const link = document.createElement("a");
      link.href = hrefFor(entry);

      const head = document.createElement("span");
      head.className = "search__head";

      const type = document.createElement("span");
      type.className = "search__type";
      type.dataset.kind = meta.kind;
      type.textContent = meta.label;

      const title = document.createElement("b");
      markTerms(title, textValue(entry.t), terms);

      const context = document.createElement("small");
      context.textContent = textValue(entry.k);

      head.append(type, title, context);

      const snippetEl = document.createElement("span");
      snippetEl.className = "search__snippet";
      markTerms(snippetEl, snippet(entry, terms), terms);

      link.append(head, snippetEl);
      item.appendChild(link);
      fragment.appendChild(item);
    }
    list.appendChild(fragment);
    setStatus(
      results.length +
        " result" +
        (results.length === 1 ? "" : "s") +
        " — ↑ ↓ to move, ↵ to open."
    );
  }

  function renderEmpty() {
    empty.textContent = "";

    const title = document.createElement("p");
    title.className = "search__empty-title";
    title.textContent = totalsTitle();
    empty.appendChild(title);

    if (EXAMPLES.length) {
      empty.appendChild(emptyLabel("Try"));
      empty.appendChild(chipGroup(EXAMPLES, "example"));
    }

    const recents = readRecentAtoms();
    if (recents.length) {
      empty.appendChild(emptyLabel("Recent atoms"));
      const recent = document.createElement("ul");
      recent.className = "search__recent";
      for (const item of recents) {
        const row = document.createElement("li");
        const link = document.createElement("a");
        link.href = item.u;
        const recentTitle = document.createElement("b");
        recentTitle.textContent = item.t;
        const context = document.createElement("small");
        context.textContent = item.c;
        link.append(recentTitle, context);
        row.appendChild(link);
        recent.appendChild(row);
      }
      empty.appendChild(recent);
    }

    const history = readHistory();
    if (history.length) {
      empty.appendChild(emptyLabel("Recent searches"));
      empty.appendChild(chipGroup(history, "query"));
    }
  }

  function emptyLabel(text) {
    const label = document.createElement("p");
    label.className = "search__empty-label";
    label.textContent = text;
    return label;
  }

  function chipGroup(values, type) {
    const group = document.createElement("div");
    group.className = "search__chips";
    for (const value of values) {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "search__chip";
      button.textContent = value;
      if (type === "example") button.dataset.searchExample = value;
      else button.dataset.searchQuery = value;
      group.appendChild(button);
    }
    return group;
  }

  function showEmptyState() {
    renderEmpty();
    resetResults();
    empty.hidden = false;
    lastQuery = "";
    setStatus(HINT);
  }

  async function runSearch(raw, options) {
    if (!options || options.immediate) {
      window.clearTimeout(timer);
      timer = 0;
    }
    const parsed = parseQuery(raw);
    const token = ++renderToken;

    if (!parsed.terms.length) {
      if (parsed.prefix) {
        resetResults();
        empty.hidden = true;
        lastQuery = "";
        setStatus(
          "Type a term after " +
            parsed.prefix +
            ": to search " +
            PREFIX_LABELS[parsed.prefix] +
            "."
        );
      } else {
        showEmptyState();
      }
      return [];
    }

    resetResults();
    empty.hidden = true;
    setStatus("Searching…");

    const data = await loadIndex();
    if (token !== renderToken) return [];

    const matches = [];
    for (const entry of data) {
      const kind = entryKind(entry);
      if (!kindAllowed(kind, parsed.prefix)) continue;
      const score = scoreEntry(entry, parsed.terms);
      if (score > 0) matches.push({ entry, score });
    }
    if (token !== renderToken) return [];

    matches.sort(
      (a, b) =>
        b.score - a.score ||
        normalize(a.entry.t).localeCompare(normalize(b.entry.t))
    );
    const results = matches.slice(0, RESULT_LIMIT).map((match) => match.entry);
    lastQuery = String(raw == null ? "" : raw).trim();
    renderResults(results, parsed.terms);
    return results;
  }

  /* ----------------------------------------------------------- behaviour -- */

  function applyQuery(value, remember) {
    input.value = value;
    if (remember) recordSearch(value);
    input.focus();
    input.select();
    runSearch(value, { immediate: true });
  }

  async function submitQuery() {
    const raw = input.value;
    const parsed = parseQuery(raw);
    if (!parsed.terms.length) {
      runSearch(raw, { immediate: true });
      return;
    }
    recordSearch(raw);

    const query = raw.trim();
    if (lastQuery === query) {
      const current = currentLink();
      if (current) {
        goToResult(current.href);
        return;
      }
    }

    const results = await runSearch(raw, { immediate: true });
    if (!dialog.open || input.value.trim() !== query) return;
    if (!results.length) return;
    const first = currentLink();
    if (first) goToResult(first.href);
  }

  function defaultOpener() {
    return document.querySelector("[data-search-open]");
  }

  function openSearch(opener) {
    const wasOpen = dialog.open;
    if (opener && typeof opener.focus === "function" && document.contains(opener)) {
      lastOpener = opener;
    } else if (!lastOpener) {
      lastOpener = defaultOpener();
    }

    if (!wasOpen) {
      try {
        if (typeof dialog.showModal === "function") dialog.showModal();
        else dialog.setAttribute("open", "");
      } catch (err) {
        dialog.setAttribute("open", "");
      }
    }

    if (!input.value.trim()) showEmptyState();
    else if (!wasOpen) runSearch(input.value, { immediate: true });

    input.focus();
    input.select();
  }

  function closeDialog() {
    if (!dialog.open) return;
    if (typeof dialog.close === "function") {
      dialog.close();
    } else {
      dialog.removeAttribute("open");
      resetAfterClose();
    }
  }

  function focusOpener(target) {
    if (!target || !document.contains(target)) return;
    const focus = () => {
      if (dialog.open || hasOtherOpenDialog()) return;
      if (!document.contains(target)) return;
      try {
        target.focus({ preventScroll: true });
      } catch (err) {
        target.focus();
      }
    };
    focus();
    // Some browsers restore the dialog's previous focus after the close
    // event; run once more at the end of the task so the search button wins.
    window.setTimeout(focus, 0);
  }

  function resetAfterClose() {
    window.clearTimeout(timer);
    timer = 0;
    renderToken += 1;
    active = -1;
    lastQuery = "";
    input.value = "";
    list.textContent = "";
    list.hidden = true;
    empty.hidden = true;
    setStatus(HINT);

    let target = lastOpener;
    lastOpener = null;
    if (!target || !document.contains(target)) target = defaultOpener();
    focusOpener(target);
  }

  function isTyping(target) {
    if (!target || target.nodeType !== 1) return false;
    if (target.isContentEditable) return true;
    const tag = target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  }

  function hasOtherOpenDialog() {
    for (const open of document.querySelectorAll("dialog[open]")) {
      if (open !== dialog) return true;
    }
    return false;
  }

  /* ---------------------------------------------------------------- UI -- */

  const scopes = document.createElement("div");
  scopes.className = "search__scopes";
  scopes.setAttribute("role", "group");
  scopes.setAttribute("aria-label", "Search scope");

  const scopeButtons = [];
  for (const [value, label] of [
    ["all", "All"],
    ["atoms", "Atoms"],
    ["docs", "Docs"],
  ]) {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "search__scope";
    button.dataset.scope = value;
    button.textContent = label;
    button.setAttribute("aria-pressed", value === "all" ? "true" : "false");
    scopes.appendChild(button);
    scopeButtons.push(button);
  }

  if (form && form.parentNode) form.parentNode.insertBefore(scopes, form.nextSibling);
  else dialog.insertBefore(scopes, dialog.firstChild);

  const empty = document.createElement("div");
  empty.className = "search__empty";
  empty.hidden = true;
  scopes.parentNode.insertBefore(empty, scopes.nextSibling);

  recordRecentAtom();
  renderEmpty();

  function setScope(next) {
    if (!Object.prototype.hasOwnProperty.call(SCOPE_KINDS, next)) return;
    scope = next;
    for (const button of scopeButtons) {
      button.setAttribute(
        "aria-pressed",
        button.dataset.scope === scope ? "true" : "false"
      );
    }
    runSearch(input.value, { immediate: true });
  }

  /* ----------------------------------------------------------- listeners -- */

  document.querySelectorAll("[data-search-open]").forEach((button) => {
    button.addEventListener("click", (event) => {
      event.preventDefault();
      openSearch(button);
    });
  });

  input.addEventListener("input", () => {
    window.clearTimeout(timer);
    // Invalidate a request that is already in flight for the previous text.
    renderToken += 1;
    const value = input.value;
    if (!parseQuery(value).terms.length) {
      timer = 0;
      runSearch(value, { immediate: true });
      return;
    }
    timer = window.setTimeout(() => {
      timer = 0;
      runSearch(value);
    }, DEBOUNCE);
  });

  input.addEventListener("keydown", (event) => {
    if (event.isComposing) return;
    if (event.key === "Enter") {
      event.preventDefault();
      submitQuery();
      return;
    }
    if (!resultLinks().length) return;
    if (event.key === "ArrowDown") {
      event.preventDefault();
      setActive(active + 1);
    } else if (event.key === "ArrowUp") {
      event.preventDefault();
      setActive(active - 1);
    } else if (event.key === "Home") {
      event.preventDefault();
      setActive(0);
    } else if (event.key === "End") {
      event.preventDefault();
      setActive(resultLinks().length - 1);
    }
  });

  if (form) {
    form.addEventListener("submit", (event) => {
      event.preventDefault();
      submitQuery();
    });
  }

  scopes.addEventListener("click", (event) => {
    const button =
      event.target && event.target.closest
        ? event.target.closest("button[data-scope]")
        : null;
    if (button && scopes.contains(button)) setScope(button.dataset.scope);
  });

  empty.addEventListener("click", (event) => {
    const button =
      event.target && event.target.closest
        ? event.target.closest("button")
        : null;
    if (!button || !empty.contains(button)) return;
    if (button.hasAttribute("data-search-example")) {
      applyQuery(button.getAttribute("data-search-example"), true);
    } else if (button.hasAttribute("data-search-query")) {
      applyQuery(button.getAttribute("data-search-query"), false);
    }
  });

  list.addEventListener("click", (event) => {
    const link =
      event.target && event.target.closest ? event.target.closest("a") : null;
    if (!link || !list.contains(link)) return;
    if (event.button !== undefined && event.button !== 0) return;
    recordSearch(lastQuery || input.value);
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    if (samePageHash(link.href)) {
      event.preventDefault();
      goToResult(link.href);
      return;
    }
    closeDialog();
  });

  dialog.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !event.isComposing) {
      event.preventDefault();
      closeDialog();
    }
  });

  dialog.addEventListener("click", (event) => {
    if (event.target === dialog) closeDialog();
  });

  dialog.addEventListener("close", resetAfterClose);

  dialog.addEventListener("toggle", () => {
    if (dialog.open && !input.value.trim() && empty.hidden) showEmptyState();
  });

  document.addEventListener("keydown", (event) => {
    if (event.isComposing) return;
    const key = event.key;
    const modifier = event.metaKey || event.ctrlKey;

    if (
      modifier &&
      !event.altKey &&
      typeof key === "string" &&
      key.toLowerCase() === "k"
    ) {
      if (hasOtherOpenDialog()) return;
      event.preventDefault();
      openSearch(defaultOpener());
      return;
    }

    if (key === "/" && !modifier && !event.altKey) {
      if (isTyping(event.target)) return;
      if (hasOtherOpenDialog()) return;
      if (dialog.open) return;
      event.preventDefault();
      openSearch(defaultOpener());
    }
  });

  if (dialog.open && !input.value.trim()) showEmptyState();
})();
