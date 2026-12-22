// Colours follow the theme of the project page the demo belongs to.
// In a project page (its live demo button): that page's theme, and at once every change of its theme button.
// On its own (the page's "Live demo" link, or the address from elsewhere): the theme the site's pages show, that is
// the one they saved, else ?theme=light|dark (the link adds the page's theme, for a browser that saves nothing), else
// light, the site's own default; a change made in a project page in another tab recolours it at once.
(function () {
  var root = document.documentElement, current = null;
  function valid(t) { return t === "light" || t === "dark" ? t : null; }
  function apply(t) {
    if (!t || t === current) return;
    current = t;
    root.dataset.theme = t;
    window.dispatchEvent(new Event("themechange"));
  }
  // the theme of the project page showing the demo, or null
  function page() {
    try {
      var c = window.parent !== window && window.parent.document.documentElement.classList;
      return c ? (c.contains("dark-theme") ? "dark" : c.contains("light-theme") ? "light" : null) : null;
    } catch (e) { return null; }
  }
  function saved() {
    try { return valid(localStorage.getItem("theme")); } catch (e) { return null; }
  }
  var told = valid(new URLSearchParams(location.search).get("theme"));
  function wanted() { return page() || saved() || told; }
  apply(wanted() || "light");
  if (page()) {
    try {
      new MutationObserver(function () { apply(page()); })
        .observe(window.parent.document.documentElement, { attributes: true, attributeFilter: ["class"] });
    } catch (e) {}
  }
  window.addEventListener("storage", function (e) {
    if (e.key === "theme") apply(page() || valid(e.newValue));
  });
  // a project page in a browser that saves nothing tells its new theme here (script.js)
  var channel = null;
  try {
    channel = new BroadcastChannel("theme");
    channel.onmessage = function (e) {
      if (valid(e.data)) told = e.data;
      apply(wanted());
    };
  } catch (e) {}
  // The theme button of the demo's own bar (navbar.js, the demo on its own page): the other theme, saved for the
  // site's pages as their button saves it; a browser that saves nothing tells them through the channel instead.
  window.demoTheme = {
    toggle: function () {
      var next = current === "dark" ? "light" : "dark", stored = false;
      try { localStorage.setItem("theme", next); stored = true; } catch (e) {}
      told = next;
      apply(next);
      if (!stored) try { channel && channel.postMessage(next); } catch (e) {}
      return next;
    }
  };
  // a tab shown again (Back and Forward, or after a while in the background) looks again
  window.addEventListener("pageshow", function (e) { if (e.persisted) apply(wanted()); });
  document.addEventListener("visibilitychange", function () { if (!document.hidden) apply(wanted()); });
  // Read a colour token of the current theme, e.g. css("--text")
  window.css = function (name) {
    return getComputedStyle(root).getPropertyValue(name).trim();
  };

  // Layout (demo.css): one column ("stack") on screens up to 760 px wide or 520 px high (a phone held sideways), or when
  // a project page shows the demo at its full height on a phone, else the panels side by side ("split"). Set here,
  // before the page is drawn.
  var narrow = window.matchMedia("(max-width: 760px), (max-height: 520px)");
  function layout() {
    var next = root.dataset.embed === "flow" || narrow.matches ? "stack" : "split";
    if (root.dataset.layout === next) return;
    root.dataset.layout = next;
    // charts and canvases that follow the window size measure again
    if (document.readyState !== "loading") window.dispatchEvent(new Event("resize"));
  }
  layout();
  if (narrow.addEventListener) narrow.addEventListener("change", layout);
  else narrow.addListener(layout);
  // Called by the site's script.js: flow, the demo shown at its full height in the page; vh, the page's 1vh in px
  window.demoEmbed = function (flow, vh) {
    if (flow) root.dataset.embed = "flow";
    else delete root.dataset.embed;
    if (flow && vh) root.style.setProperty("--vh", vh + "px");
    else root.style.removeProperty("--vh");
    layout();
  };
})();
