// The site's navigation bar on a live demo page (navbar.css): it works as on the project pages, where Bootstrap
// opens the language list and the site's script.js sets the language and the theme.
// Loaded in <head>: the buttons work as soon as the bar is on screen, before the demo has loaded.
(function () {
  var root = document.documentElement;

  // Inside a project page the demo is in a frame under that page's own bar: no second bar there.
  var framed;
  try { framed = window.self !== window.top; } catch (e) { framed = true; }
  if (framed) {
    root.setAttribute("data-framed", "");
    return;
  }

  function closest(target, selector) {
    return target && target.closest ? target.closest(selector) : null;
  }

  // Theme button: the other theme, saved and told to the site's pages as their own button does (theme.js)
  document.addEventListener("click", function (event) {
    if (closest(event.target, ".site-nav #theme-toggle") && window.demoTheme) window.demoTheme.toggle();
  });

  // ---- Language list: opens and closes as Bootstrap's dropdown does in a navbar ----
  var TOGGLE = '.site-nav [data-bs-toggle="dropdown"]';
  var shown = null; // the button whose list is open
  function menuOf(toggle) { return toggle.parentNode.querySelector(".dropdown-menu"); }
  function noop() {}
  // Safari on iPhone sends a tap on a plain part of the page to the document only when something there listens
  // for the mouse; without this a tap beside the open list would not close it.
  function listenOnBody(on) {
    if (!("ontouchstart" in root)) return;
    Array.prototype.forEach.call(document.body.children, function (element) {
      if (on) element.addEventListener("mouseover", noop);
      else element.removeEventListener("mouseover", noop);
    });
  }
  function show(toggle) {
    if (shown === toggle) return;
    if (shown) hide();
    var menu = menuOf(toggle);
    listenOnBody(true);
    toggle.focus();
    toggle.setAttribute("aria-expanded", "true");
    menu.setAttribute("data-bs-popper", "static");
    toggle.classList.add("show");
    menu.classList.add("show");
    shown = toggle;
  }
  function hide() {
    if (!shown) return;
    var toggle = shown, menu = menuOf(toggle);
    shown = null;
    listenOnBody(false);
    toggle.classList.remove("show");
    menu.classList.remove("show");
    toggle.setAttribute("aria-expanded", "false");
    menu.removeAttribute("data-bs-popper");
  }
  // Up and Down move through the languages (from the button: the first or the last), without going round.
  function step(toggle, target, down) {
    var items = Array.prototype.filter.call(menuOf(toggle).querySelectorAll(".dropdown-item:not(.disabled):not(:disabled)"),
      function (item) { return item.getClientRects().length > 0; });
    if (!items.length) return;
    var i = items.indexOf(target);
    var next = i === -1 ? items[down ? 0 : items.length - 1] : items[Math.max(0, Math.min(i + (down ? 1 : -1), items.length - 1))];
    next.focus();
  }

  document.addEventListener("click", function (event) {
    var toggle = closest(event.target, TOGGLE);
    if (toggle) {
      event.preventDefault();
      if (shown === toggle) hide(); else show(toggle);
      return;
    }
    var link = closest(event.target, ".site-nav [data-lang]");
    if (link) {
      event.preventDefault();
      chooseLanguage(link);
    }
    // any other click closes the list, a language included
    if (shown) hide();
  });
  document.addEventListener("keydown", function (event) {
    var up = event.key === "ArrowUp", down = event.key === "ArrowDown", escape = event.key === "Escape";
    if (!up && !down && !escape) return;
    var toggle = closest(event.target, TOGGLE);
    var menu = toggle ? null : closest(event.target, ".site-nav .dropdown-menu");
    if (!toggle && !menu) return;
    event.preventDefault();
    if (!toggle) toggle = menu.parentNode.querySelector('[data-bs-toggle="dropdown"]');
    if (up || down) {
      event.stopPropagation();
      show(toggle);
      step(toggle, event.target, down);
    } else if (shown === toggle) {
      event.stopPropagation();
      hide();
      toggle.focus();
    }
  });
  // Tab out of the list closes it
  document.addEventListener("keyup", function (event) {
    if (event.key !== "Tab" || !shown) return;
    if (shown.contains(event.target) || menuOf(shown).contains(event.target)) return;
    hide();
  });

  // ---- Language: saved and shown as on the site's pages (script.js), here for the words of the bar and the footer ----
  var store = {
    get: function (key) { try { return localStorage.getItem(key); } catch (e) { return null; } },
    set: function (key, value) { try { localStorage.setItem(key, value); } catch (e) {} }
  };
  var site = "../../";
  function browserLanguage(code) {
    switch (code) {
      case "ar": case "ar-SA": return "العربية";
      case "de": case "de-DE": return "Deutsch";
      case "nl": case "nl-NL": return "Dutch";
      case "en": case "en-US": case "en-GB": return "English";
      case "es": case "es-ES": return "Español";
      case "it": case "it-IT": return "Italiano";
      case "fr": case "fr-FR": return "Français";
      case "pt-BR": case "pt": case "pt-PT": return "Português";
      case "ru": case "ru-RU": return "Русский";
      case "tr": case "tr-TR": return "Türkçe";
      case "ja": case "ja-JP": return "日本語";
      default: return "English";
    }
  }
  function linkFor(lang) {
    var links = document.querySelectorAll(".site-nav [data-lang]");
    for (var i = 0; i < links.length; i++) if (links[i].getAttribute("data-lang") === lang) return links[i];
    return null;
  }
  function setLanguage(lang) {
    fetch(site + "assets/lang/" + lang + ".json")
      .then(function (response) { return response.json(); })
      .then(function (words) {
        // the bar's words and the site footer's Contact (page.css), as script.js translates them on the site's pages
        document.querySelectorAll(".site-nav [data-key], .site-footer [data-key]").forEach(function (element) {
          var text = words[element.getAttribute("data-key")];
          if (text && element.textContent !== text) element.textContent = text;
        });
      })
      .catch(function () {});
  }
  // Flags are SVG pictures: flag emoji show as two letters ("GB") on Windows
  function setFlag(link) {
    var code = link && link.getAttribute("data-flag");
    var img = document.querySelector(".site-nav #selectedLang img");
    if (!code || !img) return;
    img.src = site + "assets/icons/flags/" + code + ".svg";
    img.alt = link.textContent.trim();
  }
  function showLanguage(lang) {
    var link = linkFor(lang);
    if (!link) return;
    setLanguage(lang);
    setFlag(link);
  }
  function chooseLanguage(link) {
    var lang = link.getAttribute("data-lang");
    store.set("language", lang);
    showLanguage(lang);
  }
  function start() {
    showLanguage(store.get("language") || browserLanguage(navigator.language || navigator.userLanguage));
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start);
  else start();
  // a language chosen in another tab of the site
  window.addEventListener("storage", function (event) {
    if (event.key === "language" && event.newValue) showLanguage(event.newValue);
  });
})();
