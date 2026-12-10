/* MLAtoms — keyboard shortcuts, shortcuts dialog, prefetch, scroll chrome. */
(() => {
  "use strict";

  // A second copy of this script (or a bfcache re-run) must not double-bind.
  if (window.__mlatomsNav) return;
  window.__mlatomsNav = true;

  const G_WINDOW = 900;
  const RAIL_KEY = "mlatoms-rail";
  const RAIL_MAX = 50;
  const SCROLLED_AT = 8;
  const TO_TOP_AT = 600;

  const G_DESTINATIONS = {
    h: "index.html",
    c: "index.html#contents",
    d: "docs/index.html",
  };

  const HELP_ROWS = [
    [["/", "⌘K"], "Search"],
    [["↑", "↓"], "Move through search results"],
    [["↵"], "Open the selected result"],
    [["[", "]"], "Previous / next atom"],
    [["?"], "Keyboard shortcuts"],
    [["t"], "Theme menu"],
    [["g", "h"], "Home"],
    [["g", "c"], "Chapters"],
    [["g", "d"], "Docs"],
    [["Esc"], "Close"],
  ];

  let gAt = 0;
  let helpDialog = null;
  let helpReturn = null;

  const siteRoot = () => document.body.dataset.root || "./";

  function isTyping(target) {
    if (!(target instanceof Element)) return false;
    if (target.isContentEditable) return true;
    const tag = target.tagName;
    return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT";
  }

  const hasOpenDialog = () => !!document.querySelector("dialog[open]");

  function isHelpOpen() {
    return !!helpDialog && helpDialog.hasAttribute("open");
  }

  function restoreHelpFocus() {
    const target = helpReturn;
    helpReturn = null;
    if (!target || !document.contains(target)) return;
    try {
      target.focus({ preventScroll: true });
    } catch (err) {
      target.focus();
    }
  }

  function openHelp() {
    if (!helpDialog || isHelpOpen()) return;
    const active = document.activeElement;
    helpReturn = active instanceof HTMLElement && active !== document.body ? active : null;
    if (typeof helpDialog.showModal === "function") {
      try {
        helpDialog.showModal();
      } catch (err) {
        helpDialog.setAttribute("open", "");
      }
    } else {
      helpDialog.setAttribute("open", "");
    }
    const close = helpDialog.querySelector(".help__close");
    if (close) close.focus();
  }

  function closeHelp() {
    if (!helpDialog || !isHelpOpen()) return;
    if (typeof helpDialog.close === "function") {
      // The close event returns focus, once, for both buttons and Escape.
      helpDialog.close();
      return;
    }
    helpDialog.removeAttribute("open");
    restoreHelpFocus();
  }

  function buildHelp() {
    const existing = document.querySelector("dialog.help");
    if (existing) return existing;
    if (!document.body) return null;

    const dialog = document.createElement("dialog");
    dialog.className = "help";
    dialog.setAttribute("aria-labelledby", "help-title");

    const head = document.createElement("div");
    head.className = "help__head";

    const title = document.createElement("h2");
    title.id = "help-title";
    title.textContent = "Keyboard shortcuts";

    const close = document.createElement("button");
    close.className = "help__close";
    close.type = "button";
    close.setAttribute("aria-label", "Close");
    close.textContent = "×";

    head.append(title, close);

    const grid = document.createElement("dl");
    grid.className = "help__grid";
    HELP_ROWS.forEach(([keys, label]) => {
      const row = document.createElement("div");
      row.className = "help__row";
      const dt = document.createElement("dt");
      keys.forEach((key, index) => {
        if (index) dt.appendChild(document.createTextNode(" "));
        const kbd = document.createElement("kbd");
        kbd.textContent = key;
        dt.appendChild(kbd);
      });
      const dd = document.createElement("dd");
      dd.textContent = label;
      row.append(dt, dd);
      grid.appendChild(row);
    });

    const foot = document.createElement("p");
    foot.className = "help__foot";
    foot.appendChild(document.createTextNode("Press "));
    const footKbd = document.createElement("kbd");
    footKbd.textContent = "?";
    foot.append(footKbd, document.createTextNode(" again to close."));

    dialog.append(head, grid, foot);
    document.body.appendChild(dialog);
    return dialog;
  }

  function wireHelp(dialog) {
    const closeButton = dialog.querySelector(".help__close");
    if (closeButton && closeButton.dataset.navWired !== "true") {
      closeButton.dataset.navWired = "true";
      closeButton.addEventListener("click", closeHelp);
    }
    if (dialog.dataset.navWired === "true") return;
    dialog.dataset.navWired = "true";

    dialog.addEventListener("keydown", (event) => {
      if (event.key === "Escape") {
        event.preventDefault();
        closeHelp();
      }
    });

    // A click that lands outside the dialog's box is a backdrop click.
    dialog.addEventListener("click", (event) => {
      if (event.target !== dialog) return;
      const rect = dialog.getBoundingClientRect();
      const inside =
        event.clientX >= rect.left &&
        event.clientX <= rect.right &&
        event.clientY >= rect.top &&
        event.clientY <= rect.bottom;
      if (!inside) closeHelp();
    });

    dialog.addEventListener("close", restoreHelpFocus);
  }

  function go(path) {
    const url = siteRoot() + path;
    try {
      window.location.assign(url);
    } catch (err) {
      window.location.href = url;
    }
  }

  function followPager(selector, event) {
    const link = document.querySelector(selector);
    if (!link || !link.href) return;
    event.preventDefault();
    window.location.assign(link.href);
  }

  function onKeydown(event) {
    if (event.defaultPrevented) return;
    if (event.isComposing || event.keyCode === 229) return;
    if (event.metaKey || event.ctrlKey || event.altKey) return;
    if (event.repeat) return;
    if (isTyping(event.target)) return;

    // `?` is the one key that still acts on the help dialog itself.
    if (event.key === "?") {
      event.preventDefault();
      if (isHelpOpen()) closeHelp();
      else if (!hasOpenDialog()) openHelp();
      return;
    }

    if (hasOpenDialog()) return;

    if (event.key === "[") {
      followPager(".pager a.prev", event);
      return;
    }
    if (event.key === "]") {
      followPager(".pager a.next", event);
      return;
    }

    if (event.key === "t" || event.key === "T") {
      const toggle = document.querySelector("[data-theme-toggle]");
      if (!toggle) return;
      event.preventDefault();
      toggle.click();
      return;
    }

    // Start a `g` sequence without swallowing the lone key.
    if (event.key === "g" || event.key === "G") {
      gAt = Date.now();
      return;
    }

    if (gAt) {
      const gap = Date.now() - gAt;
      gAt = 0;
      if (gap <= G_WINDOW) {
        const destination = G_DESTINATIONS[event.key.toLowerCase()];
        if (destination) {
          event.preventDefault();
          go(destination);
          return;
        }
      }
    }
  }

  function initHelp() {
    helpDialog = buildHelp();
    if (!helpDialog) return;
    wireHelp(helpDialog);

    const footerNav = document.querySelector(".site-footer nav");
    if (footerNav && !footerNav.querySelector("[data-help-open]")) {
      const trigger = document.createElement("button");
      trigger.className = "linkish";
      trigger.type = "button";
      trigger.setAttribute("data-help-open", "");
      trigger.textContent = "Shortcuts";
      footerNav.appendChild(trigger);
    }

    document.querySelectorAll("[data-help-open]").forEach((button) => {
      if (button.dataset.navWired === "true") return;
      button.dataset.navWired = "true";
      button.addEventListener("click", openHelp);
    });
  }

  function initPrefetch() {
    if (navigator.connection && navigator.connection.saveData) return;

    const links = Array.from(document.querySelectorAll(".pager a[href]"));
    if (!links.length) return;

    const seen = new Set();
    document.querySelectorAll('link[rel="prefetch"]').forEach((hint) => {
      if (hint.href) seen.add(hint.href);
    });

    const warm = (link) => {
      const href = link.getAttribute("href");
      if (!href) return;
      let url;
      try {
        url = new URL(href, window.location.href).href;
      } catch (err) {
        return;
      }
      if (seen.has(url)) return;
      seen.add(url);
      const hint = document.createElement("link");
      hint.rel = "prefetch";
      hint.href = url;
      document.head.appendChild(hint);
    };

    links.forEach((link) => {
      link.addEventListener("pointerenter", () => warm(link), { once: true, passive: true });
      link.addEventListener("focusin", () => warm(link), { once: true });
    });
  }

  function readRailStore() {
    try {
      const raw = window.localStorage.getItem(RAIL_KEY);
      if (!raw) return {};
      const data = JSON.parse(raw);
      return data && typeof data === "object" && !Array.isArray(data) ? data : {};
    } catch (err) {
      return {};
    }
  }

  function initRail() {
    const rail = document.querySelector(".layout__rail");
    if (!rail) return;

    const saved = readRailStore()[window.location.pathname];
    if (typeof saved === "number" && isFinite(saved) && saved > 0) {
      rail.scrollTop = saved;
      // Fonts and images can change the rail's height after first layout.
      const retry = () => {
        if (rail.scrollTop === 0) rail.scrollTop = saved;
      };
      if (document.readyState === "complete") retry();
      else window.addEventListener("load", retry, { once: true });
    }

    let frame = 0;
    rail.addEventListener(
      "scroll",
      () => {
        if (frame) return;
        frame = window.requestAnimationFrame(() => {
          frame = 0;
          const data = readRailStore();
          // Re-insert last so the page just scrolled is the last key pruned.
          delete data[window.location.pathname];
          data[window.location.pathname] = rail.scrollTop;
          const keys = Object.keys(data);
          for (let i = 0; i < keys.length - RAIL_MAX; i += 1) delete data[keys[i]];
          try {
            window.localStorage.setItem(RAIL_KEY, JSON.stringify(data));
          } catch (err) {
            /* private mode: scroll memory is optional */
          }
        });
      },
      { passive: true }
    );
  }

  function scrollToTop() {
    const media = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)");
    const behavior = media && media.matches ? "auto" : "smooth";
    try {
      window.scrollTo({ top: 0, behavior });
    } catch (err) {
      window.scrollTo(0, 0);
    }
  }

  function toTopButton() {
    let button = document.getElementById("to-top");
    if (!button) {
      if (!document.body) return null;
      button = document.createElement("button");
      button.className = "to-top";
      button.id = "to-top";
      button.type = "button";
      button.hidden = true;
      button.setAttribute("aria-label", "Back to top");
      const glyph = document.createElement("span");
      glyph.setAttribute("aria-hidden", "true");
      glyph.textContent = "↑";
      button.appendChild(glyph);
      document.body.appendChild(button);
    }
    if (button.dataset.navWired !== "true") {
      button.dataset.navWired = "true";
      button.addEventListener("click", scrollToTop);
    }
    return button;
  }

  function initScrollChrome() {
    const header = document.querySelector(".site-header");
    const toTop = toTopButton();
    if (!header && !toTop) return;

    let frame = 0;
    const update = () => {
      frame = 0;
      const y = window.scrollY || window.pageYOffset || 0;
      if (header) header.classList.toggle("is-scrolled", y > SCROLLED_AT);
      if (toTop) toTop.hidden = y <= TO_TOP_AT;
    };
    const onScroll = () => {
      if (!frame) frame = window.requestAnimationFrame(update);
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    update();
  }

  function init() {
    initHelp();
    initPrefetch();
    initRail();
    initScrollChrome();
    document.addEventListener("keydown", onKeydown);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
