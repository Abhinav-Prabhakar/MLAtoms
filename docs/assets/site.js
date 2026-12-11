/* MLAtoms — theme, mermaid, copy buttons, table of contents, offline shell. */
(() => {
  "use strict";

  const root = document.body.dataset.root || "./";
  const docEl = document.documentElement;
  const THEME_KEY = "mlatoms-theme";
  const THEME_CHOICES = ["system", "light", "dark"];

  const ICON_SUN =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" aria-hidden="true"><circle cx="12" cy="12" r="4.2"/><path d="M12 2.5v2.2M12 19.3v2.2M2.5 12h2.2M19.3 12h2.2M5.2 5.2l1.6 1.6M17.2 17.2l1.6 1.6M18.8 5.2l-1.6 1.6M6.8 17.2l-1.6 1.6"/></svg>';
  const ICON_MOON =
    '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20.5 14.2A8.6 8.6 0 0 1 9.8 3.5a8.6 8.6 0 1 0 10.7 10.7Z"/></svg>';

  const systemDark = () =>
    !!(window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches);

  function readThemeChoice() {
    try {
      const stored = localStorage.getItem(THEME_KEY);
      if (stored === "light" || stored === "dark") return stored;
    } catch (err) {
      /* private mode: fall back to the device setting */
    }
    return "system";
  }

  let themeChoice = readThemeChoice();

  const effectiveTheme = (choice = themeChoice) =>
    choice === "light" || choice === "dark" ? choice : systemDark() ? "dark" : "light";

  /* -------------------------------------------------------------- theme -- */

  const themeBtn = document.querySelector("[data-theme-toggle]");
  const themeMenu = document.querySelector("[data-theme-menu]");
  const themeItems = themeMenu
    ? Array.from(themeMenu.querySelectorAll("[data-theme-choice]"))
    : [];
  let themeAnimTimer = 0;

  function startThemeAnim() {
    docEl.classList.add("theme-anim");
    // Flush the class before the colours change, so the transition catches them.
    void docEl.offsetWidth;
    window.clearTimeout(themeAnimTimer);
    themeAnimTimer = window.setTimeout(() => docEl.classList.remove("theme-anim"), 300);
  }

  function updateThemeColor() {
    const meta = document.querySelector("meta[data-theme-color]");
    if (meta) meta.setAttribute("content", effectiveTheme() === "dark" ? "#0d0e10" : "#fbfaf7");
  }

  function paintTheme() {
    const dark = effectiveTheme() === "dark";
    if (themeBtn) {
      const icon = themeBtn.querySelector("[data-theme-icon]");
      if (icon) icon.innerHTML = dark ? ICON_MOON : ICON_SUN;
      const state =
        themeChoice === "system"
          ? `Theme: system (${dark ? "dark" : "light"}).`
          : `Theme: ${themeChoice}.`;
      themeBtn.setAttribute("aria-label", `${state} Change appearance.`);
      themeBtn.setAttribute("title", state);
    }
    themeItems.forEach((item) => {
      item.setAttribute("aria-checked", String(item.dataset.themeChoice === themeChoice));
    });
  }

  function setTheme(choice, options = {}) {
    if (!THEME_CHOICES.includes(choice)) return;
    const before = effectiveTheme();
    const after = effectiveTheme(choice);
    if (before !== after) startThemeAnim();
    if (choice === "system") delete docEl.dataset.theme;
    else docEl.dataset.theme = choice;
    docEl.dataset.themeChoice = choice;
    themeChoice = choice;
    if (options.persist !== false) {
      try {
        if (choice === "system") localStorage.removeItem(THEME_KEY);
        else localStorage.setItem(THEME_KEY, choice);
      } catch (err) {
        /* private mode: the choice lasts for this page only */
      }
    }
    paintTheme();
    updateThemeColor();
    if (before !== after) paintMermaid();
  }

  function openThemeMenu(focusIt) {
    if (!themeMenu || !themeBtn || !themeItems.length) return;
    themeMenu.hidden = false;
    themeBtn.setAttribute("aria-expanded", "true");
    if (focusIt) {
      const checked = themeItems.find((item) => item.getAttribute("aria-checked") === "true");
      (checked || themeItems[0]).focus();
    }
  }

  function closeThemeMenu(refocus) {
    if (!themeMenu || !themeBtn) return;
    themeMenu.hidden = true;
    themeBtn.setAttribute("aria-expanded", "false");
    if (refocus) themeBtn.focus();
  }

  function initTheme() {
    paintTheme();
    updateThemeColor();
    if (!themeBtn) return;

    themeBtn.addEventListener("click", (event) => {
      event.stopPropagation();
      if (themeMenu && themeMenu.hidden) openThemeMenu(false);
      else closeThemeMenu(false);
    });

    themeBtn.addEventListener("keydown", (event) => {
      if (event.key === "ArrowDown" || event.key === "ArrowUp") {
        event.preventDefault();
        openThemeMenu(true);
      }
    });

    themeItems.forEach((item) => {
      item.addEventListener("click", () => {
        setTheme(item.dataset.themeChoice);
        closeThemeMenu(true);
      });
    });

    if (themeMenu) {
      themeMenu.addEventListener("keydown", (event) => {
        const found = themeItems.indexOf(document.activeElement);
        const at = found === -1 ? 0 : found;
        if (event.key === "Escape") {
          event.preventDefault();
          closeThemeMenu(true);
        } else if (event.key === "ArrowDown" || event.key === "ArrowUp") {
          event.preventDefault();
          const step = event.key === "ArrowDown" ? 1 : -1;
          const next = (at + step + themeItems.length) % themeItems.length;
          themeItems[next].focus();
        } else if (event.key === "Home" || event.key === "End") {
          event.preventDefault();
          themeItems[event.key === "Home" ? 0 : themeItems.length - 1].focus();
        }
      });
    }

    document.addEventListener("click", (event) => {
      const inside = event.target instanceof Element && event.target.closest(".theme-control");
      if (themeMenu && !themeMenu.hidden && !inside) closeThemeMenu(false);
    });

    document.addEventListener("keydown", (event) => {
      if (event.key === "Escape" && themeMenu && !themeMenu.hidden) closeThemeMenu(true);
    });

    const media = window.matchMedia ? window.matchMedia("(prefers-color-scheme: dark)") : null;
    if (media) {
      const onSystemChange = () => {
        if (themeChoice !== "system") return;
        startThemeAnim();
        paintTheme();
        updateThemeColor();
        paintMermaid();
      };
      if (media.addEventListener) media.addEventListener("change", onSystemChange);
      else if (media.addListener) media.addListener(onSystemChange);
    }

    window.addEventListener("storage", (event) => {
      if (event.key !== null && event.key !== THEME_KEY) return;
      const next = readThemeChoice();
      if (next !== themeChoice) setTheme(next, { persist: false });
    });
  }

  /* -------------------------------------------------------------- copy -- */

  const copyLabel = { idle: "Copy", done: "Copied" };

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text);
    }
    return new Promise((resolve, reject) => {
      const area = document.createElement("textarea");
      area.value = text;
      area.setAttribute("readonly", "");
      area.style.position = "fixed";
      area.style.opacity = "0";
      document.body.appendChild(area);
      area.select();
      try {
        document.execCommand("copy") ? resolve() : reject(new Error("copy failed"));
      } catch (err) {
        reject(err);
      } finally {
        document.body.removeChild(area);
      }
    });
  }

  function addCopyButtons() {
    document.querySelectorAll("pre.highlight").forEach((pre) => {
      if (pre.classList.contains("mermaid-source") || pre.dataset.copy === "off") return;
      const code = pre.querySelector("code");
      if (!code) return;
      const button = document.createElement("button");
      button.type = "button";
      button.className = "copy-btn";
      button.textContent = copyLabel.idle;
      button.setAttribute("aria-label", "Copy this code block");
      button.addEventListener("click", () => {
        copyText(code.innerText).then(
          () => {
            button.textContent = copyLabel.done;
            button.classList.add("is-done");
            window.setTimeout(() => {
              button.textContent = copyLabel.idle;
              button.classList.remove("is-done");
            }, 1400);
          },
          () => {
            button.textContent = "Failed";
            window.setTimeout(() => {
              button.textContent = copyLabel.idle;
            }, 1400);
          }
        );
      });
      pre.appendChild(button);
    });
  }

  /* ---------------------------------------------------------- math tex -- */

  // MathJax paints equations as SVG, so a plain selection would copy glyphs
  // or hidden MathML. Every wrapper carries its source in `data-tex`; when a
  // copy touches one, rebuild the selection with `$…$` / `$$…$$` in its place.

  const mathBlocks =
    /^(ADDRESS|ARTICLE|ASIDE|BLOCKQUOTE|DD|DIV|DL|DT|FIGCAPTION|FIGURE|FOOTER|H[1-6]|HEADER|HR|LI|MAIN|NAV|OL|P|PRE|SECTION|TABLE|TBODY|TD|TFOOT|TH|THEAD|TR|UL)$/;

  function mathAround(node) {
    const el = node && (node.nodeType === 1 ? node : node.parentElement);
    return el && el.closest ? el.closest(".math[data-tex]") : null;
  }

  function texFor(node) {
    const tex = node.getAttribute("data-tex") || "";
    return node.tagName === "DIV" ? `\n\n$$\n${tex}\n$$\n\n` : `$${tex}$`;
  }

  function textOfFragment(fragment) {
    const parts = [];
    const walk = (node) => {
      if (node.nodeType === Node.TEXT_NODE) {
        parts.push(node.nodeValue);
        return;
      }
      if (node.nodeType !== Node.ELEMENT_NODE) return;
      if (node.matches(".math[data-tex]")) {
        parts.push(texFor(node));
        return;
      }
      if (node.matches("a.header-anchor, .mathlabel, .copy-btn")) return;
      if (node.tagName === "BR") {
        parts.push("\n");
        return;
      }
      const block = mathBlocks.test(node.tagName);
      if (block) parts.push("\n");
      node.childNodes.forEach(walk);
      if (block) parts.push("\n");
    };
    fragment.childNodes.forEach(walk);
    return parts
      .join("")
      .replace(/[ \t]+\n/g, "\n")
      .replace(/\n{3,}/g, "\n\n")
      .trim();
  }

  function initMathCopy() {
    if (!document.querySelector(".math[data-tex]")) return;

    document.addEventListener("copy", (event) => {
      const selection = document.getSelection();
      if (!selection || !selection.rangeCount || selection.isCollapsed) return;
      const data = event.clipboardData;
      if (!data) return;

      const range = selection.getRangeAt(0);
      const startMath = mathAround(range.startContainer);
      const endMath = mathAround(range.endContainer);
      if (!startMath && !endMath) {
        let touches = false;
        document.querySelectorAll(".math[data-tex]").forEach((node) => {
          if (!touches && range.intersectsNode(node)) touches = true;
        });
        if (!touches) return;
      }

      // A selection that starts or ends inside an equation still copies the
      // whole equation: half a set of SVG paths has no useful TeX.
      const whole = range.cloneRange();
      if (startMath) whole.setStartBefore(startMath);
      if (endMath) whole.setEndAfter(endMath);

      const text = textOfFragment(whole.cloneContents());
      if (!text) return;
      data.setData("text/plain", text);
      event.preventDefault();
    });
  }

  /* ----------------------------------------------------------- mermaid -- */

  const diagrams = [];
  let mermaidApi = null;
  let mermaidFailed = false;

  async function paintMermaid() {
    const dark = effectiveTheme() === "dark";
    if (mermaidApi) {
      mermaidApi.initialize(mermaidConfig(mermaidApi, dark));
    }
    diagrams.forEach((diagram) => {
      if (diagram.rendered) diagram.host.remove();
      const host = document.createElement("div");
      host.className = "mermaid";
      host.textContent = diagram.code;
      diagram.host = host;
      diagram.rendered = false;
      diagram.source.after(host);
    });
    if (!mermaidApi) return;
    for (const diagram of diagrams) {
      try {
        await mermaidApi.run({ nodes: [diagram.host] });
        diagram.rendered = true;
        diagram.source.hidden = true;
      } catch (err) {
        diagram.source.hidden = false;
        diagram.host.remove();
        diagram.rendered = false;
      }
    }
  }

  function mermaidConfig(api, dark) {
    const palette = dark
      ? {
          background: "#14161a",
          primaryColor: "#1b1e23",
          primaryTextColor: "#ecebe6",
          primaryBorderColor: "#34383f",
          lineColor: "#83868e",
          secondaryColor: "#1b1e23",
          tertiaryColor: "#14161a",
          noteBkgColor: "#1b1e23",
          noteTextColor: "#ecebe6",
          noteBorderColor: "#34383f",
          textColor: "#ecebe6",
        }
      : {
          background: "#f4f2ec",
          primaryColor: "#f4f2ec",
          primaryTextColor: "#161614",
          primaryBorderColor: "#d2cec1",
          lineColor: "#7c7a72",
          secondaryColor: "#f4f2ec",
          tertiaryColor: "#fbfaf7",
          noteBkgColor: "#ece9e0",
          noteTextColor: "#161614",
          noteBorderColor: "#d2cec1",
          textColor: "#161614",
        };
    return {
      startOnLoad: false,
      securityLevel: "strict",
      theme: "base",
      darkMode: dark,
      fontFamily:
        '-apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, "Helvetica Neue", Arial, sans-serif',
      themeVariables: Object.assign(palette, { fontSize: "15px" }),
    };
  }

  async function initMermaid() {
    const sources = Array.from(document.querySelectorAll("pre.mermaid-source"));
    if (!sources.length) return;
    sources.forEach((source) => {
      diagrams.push({ source, code: (source.textContent || "").trim(), host: null, rendered: false });
    });
    try {
      const module = await import("https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs");
      mermaidApi = module.default || module;
      mermaidApi.initialize(mermaidConfig(mermaidApi, effectiveTheme() === "dark"));
      await paintMermaid();
    } catch (err) {
      mermaidFailed = true;
      diagrams.forEach((diagram) => {
        diagram.source.hidden = false;
        if (diagram.host) diagram.host.remove();
        diagram.host = null;
        diagram.rendered = false;
      });
    }
  }

  /* ----------------------------------------------------------------- toc -- */

  function initToc() {
    const links = Array.from(document.querySelectorAll(".rail-toc a[href^='#']"));
    if (!links.length) return;
    const targets = links
      .map((link) => {
        const id = decodeURIComponent(link.getAttribute("href").slice(1));
        const heading = document.getElementById(id);
        return heading ? { link, heading } : null;
      })
      .filter(Boolean);
    if (!targets.length) return;

    let frame = 0;
    const update = () => {
      frame = 0;
      const line = 110;
      let current = targets[0];
      for (const target of targets) {
        if (target.heading.getBoundingClientRect().top <= line) current = target;
      }
      links.forEach((link) => link.classList.toggle("is-active", link === current.link));
    };

    const onScroll = () => {
      if (!frame) frame = window.requestAnimationFrame(update);
    };

    window.addEventListener("scroll", onScroll, { passive: true });
    window.addEventListener("resize", onScroll);
    update();
  }

  /* ---------------------------------------------------------------- init -- */

  addCopyButtons();
  initMathCopy();
  initToc();
  initTheme();
  initMermaid();

  if ("serviceWorker" in navigator && location.protocol.startsWith("http")) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register(root + "sw.js").catch(() => {
        /* offline reading is an enhancement, not a requirement */
      });
    });
  }
})();
