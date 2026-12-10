/* MLAtoms — copy an atom's Markdown source. */
(() => {
  "use strict";

  const IDLE = "Copy Markdown";
  const DONE = "Copied";
  const FAIL = "Copy failed";
  const RESTORE_MS = 1600;

  function fallbackCopy(text) {
    const area = document.createElement("textarea");
    area.value = text;
    area.setAttribute("readonly", "");
    area.setAttribute("aria-hidden", "true");
    area.style.position = "fixed";
    area.style.top = "-1000px";
    area.style.opacity = "0";
    document.body.appendChild(area);
    area.select();
    try {
      return document.execCommand("copy");
    } catch (err) {
      return false;
    } finally {
      document.body.removeChild(area);
    }
  }

  function copyText(text) {
    if (navigator.clipboard && window.isSecureContext) {
      return navigator.clipboard.writeText(text).then(
        () => true,
        () => fallbackCopy(text)
      );
    }
    return Promise.resolve(fallbackCopy(text));
  }

  function bind(button) {
    const idleText = (button.textContent || "").trim() || IDLE;
    const idleLabel = button.getAttribute("aria-label") || idleText;
    const idleTitle = button.getAttribute("title");
    const isLink = button.tagName === "A";
    const state = { busy: false, token: 0, timer: 0 };

    function paint(text, ok) {
      button.textContent = text;
      button.classList.toggle("is-done", ok);
      const message = ok
        ? "Copied — Markdown source on the clipboard."
        : "Copy failed — could not copy the Markdown source.";
      button.setAttribute("aria-label", message);
      button.setAttribute("title", message);
    }

    function settle(token, ok) {
      if (token !== state.token) return;
      state.busy = false;
      button.disabled = false;
      button.removeAttribute("aria-busy");
      button.removeAttribute("aria-disabled");
      paint(ok ? DONE : FAIL, ok);
      window.clearTimeout(state.timer);
      state.timer = window.setTimeout(() => {
        if (token !== state.token) return;
        button.textContent = idleText;
        button.classList.remove("is-done");
        button.setAttribute("aria-label", idleLabel);
        if (idleTitle === null) button.removeAttribute("title");
        else button.setAttribute("title", idleTitle);
      }, RESTORE_MS);
    }

    button.addEventListener("click", (event) => {
      const source = button.getAttribute("data-copy-markdown");
      if (!source) return; // let a link navigate normally
      if (isLink) event.preventDefault();
      if (state.busy) return;

      state.busy = true;
      button.disabled = true;
      button.setAttribute("aria-busy", "true");
      button.setAttribute("aria-disabled", "true");
      button.classList.remove("is-done");
      window.clearTimeout(state.timer);
      const token = ++state.token;

      let url;
      try {
        url = new URL(source, window.location.href).href;
      } catch (err) {
        settle(token, false);
        return;
      }

      fetch(url, { cache: "no-store" })
        .then((response) => (response.ok ? response.text() : Promise.reject(new Error("fetch failed"))))
        .then(copyText)
        .then((ok) => settle(token, ok === true))
        .catch(() => settle(token, false));
    });
  }

  function init() {
    document.querySelectorAll("[data-copy-markdown]").forEach(bind);
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
})();
