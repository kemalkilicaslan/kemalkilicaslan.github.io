document.addEventListener('DOMContentLoaded', () => {
    const themeToggleButton = document.getElementById('theme-toggle');
    const languageLinks = document.querySelectorAll('[data-lang]');
    const root = document.documentElement;
    const body = document.body;
    const languageDropdown = document.getElementById("languageDropdown");
    const selectedLang = document.getElementById("selectedLang");

    const browserLang = navigator.language || navigator.userLanguage;

    // localStorage throws when the browser blocks storage (Safari's "Block All Cookies", some in-app
    // browsers); the theme and language then still work, they are only not remembered.
    const store = {
        get(key) { try { return localStorage.getItem(key); } catch (e) { return null; } },
        set(key, value) { try { localStorage.setItem(key, value); return true; } catch (e) { return false; } }
    };

    let initialLang = store.get('language') || mapBrowserLangToJSONLang(browserLang);

    setLanguage(initialLang);

    const currentTheme = () => body.classList.contains('dark-theme') ? 'dark' : 'light';

    function applyTheme(theme) {
        const on = theme === 'dark' ? 'dark-theme' : 'light-theme';
        const off = theme === 'dark' ? 'light-theme' : 'dark-theme';
        [root, body].forEach(element => {
            element.classList.remove(off);
            element.classList.add(on);
        });
    }

    // An open live demo follows the saved theme through the storage event; this tells it directly
    // when it cannot get one (storage blocked, or a page shown again from the back/forward cache).
    function tellDemos(theme) {
        document.querySelectorAll('.demo-container iframe').forEach(frame => {
            try {
                frame.contentWindow.dispatchEvent(new StorageEvent('storage', { key: 'theme', newValue: theme }));
            } catch (e) {}
        });
    }

    // Other tabs of the site learn a new theme from the storage event; in a browser that saves nothing,
    // from this channel instead (a live demo opened in its own tab listens to it too, demo/_shared/theme.js).
    let themeChannel = null;
    try {
        themeChannel = new BroadcastChannel('theme');
        themeChannel.onmessage = (event) => {
            if (event.data === 'dark' || event.data === 'light') applyTheme(event.data);
        };
    } catch (e) {}

    function announceTheme(theme, saved) {
        if (saved) return;
        tellDemos(theme);
        try { themeChannel && themeChannel.postMessage(theme); } catch (e) {}
    }

    // The small script at the top of each page has already chosen the theme (and a tap may have changed it
    // while the rest of the page was loading): carry it over to <body>.
    applyTheme(root.classList.contains('dark-theme') ? 'dark' : 'light');

    // That script also handles taps on the theme button, so the button works as soon as it is on screen,
    // before this file has loaded; here only for a page without it (an older copy still in the browser's cache).
    if (!window.siteThemeToggle) {
        themeToggleButton.addEventListener('click', () => {
            const next = currentTheme() === 'dark' ? 'light' : 'dark';
            applyTheme(next);
            announceTheme(next, store.set('theme', next));
        });
    }
    window.addEventListener('sitethemechange', (event) => {
        announceTheme(event.detail.theme, event.detail.saved);
    });

    // The "Live demo" link opens the demo in a new tab: when it is pressed it carries the page's theme, which the
    // demo uses if the browser saves nothing (else the demo reads the saved theme, the one this page shows).
    const themeDemoLink = (event) => {
        const link = event.target.closest && event.target.closest('a[href*="/demo/"]');
        if (!link) return;
        try {
            const url = new URL(link.href);
            url.searchParams.set('theme', currentTheme());
            link.href = url.href;
        } catch (e) {}
    };
    ['pointerdown', 'focusin', 'click', 'contextmenu'].forEach(type => document.addEventListener(type, themeDemoLink, true));

    // Back and forward show a page from memory without running this script again, and another tab
    // may have changed the theme meanwhile: show the saved theme.
    window.addEventListener('pageshow', (event) => {
        const saved = store.get('theme');
        if (event.persisted && saved && saved !== currentTheme()) {
            applyTheme(saved);
            tellDemos(saved);
        }
    });

    window.addEventListener('storage', (event) => {
        if (event.key === 'theme' && (event.newValue === 'dark' || event.newValue === 'light')) applyTheme(event.newValue);
    });

    languageLinks.forEach(link => {
        link.addEventListener('click', (event) => {
            event.preventDefault();
            const lang = link.getAttribute('data-lang');
            store.set('language', lang);
            setLanguage(lang);
            setSelectedFlag(link);
        });
    });

    function setLanguage(lang) {
        fetch(`assets/lang/${lang}.json`)
            .then(response => response.json())
            .then(translations => {
                document.querySelectorAll('[data-key]').forEach(element => {
                    const key = element.getAttribute('data-key');
                    // Rewriting identical text repaints it and pushes back the page's
                    // Largest Contentful Paint, so only touch text that changes.
                    if (translations[key] && element.textContent !== translations[key]) {
                        element.textContent = translations[key];
                    }
                });
            });
        localizeDates(lang);
    }

    // Formats the visible <time> dates on project pages in the selected language.
    // The day is read from the first 10 characters (YYYY-MM-DD) and formatted in UTC,
    // so it never shifts by a day in the visitor's time zone.
    function localizeDates(lang) {
        const locales = {
            'English': 'en-GB', 'Türkçe': 'tr-TR', 'Deutsch': 'de-DE', 'Español': 'es-ES',
            'Dutch': 'nl-NL', 'Italiano': 'it-IT', 'Français': 'fr-FR', 'Português': 'pt-BR',
            'Русский': 'ru-RU', '日本語': 'ja-JP', 'العربية': 'ar-u-ca-gregory'
        };
        const formatter = new Intl.DateTimeFormat(locales[lang] || 'en-GB', {
            day: 'numeric', month: 'long', year: 'numeric', timeZone: 'UTC'
        });
        document.querySelectorAll('.article-dates time[datetime], .project-date time[datetime]').forEach(el => {
            const [y, m, d] = el.getAttribute('datetime').slice(0, 10).split('-').map(Number);
            if (y && m && d) el.textContent = formatter.format(new Date(Date.UTC(y, m - 1, d)));
        });
    }

    // Flags are SVG images: emoji flags render as letters ("GB") on Windows.
    function setSelectedFlag(link) {
        const code = link?.getAttribute('data-flag');
        const img = selectedLang?.querySelector('img');
        if (!code || !img) return;
        img.src = `assets/icons/flags/${code}.svg`;
        img.alt = link.textContent.trim();
    }

    const initialLink = Array.from(languageLinks).find(link => link.getAttribute('data-lang') === initialLang);
    setSelectedFlag(initialLink);

    function mapBrowserLangToJSONLang(browserLang) {
        switch (browserLang) {
            case 'ar':
            case 'ar-SA':
                return 'العربية';
            case 'de':
            case 'de-DE':
                return 'Deutsch';
            case 'nl':
            case 'nl-NL':
                return 'Dutch';
            case 'en':
            case 'en-US':
            case 'en-GB':
                return 'English';
            case 'es':
            case 'es-ES':
                return 'Español';
            case 'it':
            case 'it-IT':
                return 'Italiano';
            case 'fr':
            case 'fr-FR':
                return 'Français';
            case 'pt-BR':
            case 'pt':
            case 'pt-PT':
                return 'Português';
            case 'ru':
            case 'ru-RU':
                return 'Русский';
            case 'tr':
            case 'tr-TR':
                return 'Türkçe';
            case 'ja':
            case 'ja-JP':
                return '日本語';
            default:
                return 'English';
        }
    }

    // Copy to clipboard functionality for code blocks
    addCopyButtonsToCodeBlocks();

    // Live demos load only when their button is clicked
    addLiveDemoLaunchers();
});

// Live demo: replace the placeholder with the demo iframe on click
function addLiveDemoLaunchers() {
    document.querySelectorAll('.demo-launch').forEach(button => {
        button.addEventListener('click', () => {
            const frame = document.createElement('iframe');
            // The demo opens in the page's theme; later toggles reach it through localStorage
            const theme = document.body.classList.contains('dark-theme') ? 'dark' : 'light';
            frame.src = button.dataset.src + '?theme=' + theme;
            frame.title = button.dataset.title;
            const container = button.closest('.demo-container');
            container.style.backgroundImage = 'none';
            container.replaceChildren(frame);
            frame.addEventListener('load', () => fitLiveDemo(container, frame));
        });
    });
}

// On phones (a frame up to 760 px wide, or a screen up to 520 px high) the demo is shown in one column at its full
// height, so the page scrolls instead of the frame; elsewhere the frame keeps its height from style.css.
// The page's 1vh is passed to the demo (its own vh is then its full height) and is measured again only when the width
// changes, so the address bar showing or hiding while scrolling does not resize the demo.
function fitLiveDemo(container, frame) {
    const doc = frame.contentDocument;
    if (!doc || !doc.body) return;
    let vh = 0, width = -1;
    const fit = () => {
        if (window.innerWidth !== width) {
            width = window.innerWidth;
            vh = window.innerHeight / 100;
        }
        const flow = container.clientWidth <= 760 || vh * 100 <= 520;
        const root = doc.documentElement;
        if (typeof frame.contentWindow.demoEmbed === 'function') {
            frame.contentWindow.demoEmbed(flow, vh);
        } else if (flow) { // the Fundus viewer, which has its own theme script
            root.dataset.embed = 'flow';
            root.style.setProperty('--vh', vh + 'px');
        } else {
            delete root.dataset.embed;
            root.style.removeProperty('--vh');
        }
        // + the frame's 1 px borders
        container.style.height = flow ? Math.ceil(doc.body.getBoundingClientRect().height) + 2 + 'px' : '';
    };
    fit();
    new ResizeObserver(fit).observe(doc.body);
    window.addEventListener('resize', fit);
}

// Copy to clipboard functionality for code blocks
function addCopyButtonsToCodeBlocks() {
    const codeBlocks = document.querySelectorAll('.readme-content pre');
    
    codeBlocks.forEach((pre) => {
        // Eğer zaten buton eklenmişse, tekrar ekleme
        if (pre.querySelector('.copy-button')) return;
        
        const copyButton = document.createElement('button');
        copyButton.className = 'copy-button';
        copyButton.setAttribute('aria-label', 'Copy to clipboard');
        
        // Copy icon SVG
        const copyIconSVG = `
            <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M0 6.75C0 5.784.784 5 1.75 5h1.5a.75.75 0 0 1 0 1.5h-1.5a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-1.5a.75.75 0 0 1 1.5 0v1.5A1.75 1.75 0 0 1 9.25 16h-7.5A1.75 1.75 0 0 1 0 14.25Z"></path>
                <path d="M5 1.75C5 .784 5.784 0 6.75 0h7.5C15.216 0 16 .784 16 1.75v7.5A1.75 1.75 0 0 1 14.25 11h-7.5A1.75 1.75 0 0 1 5 9.25Zm1.75-.25a.25.25 0 0 0-.25.25v7.5c0 .138.112.25.25.25h7.5a.25.25 0 0 0 .25-.25v-7.5a.25.25 0 0 0-.25-.25Z"></path>
            </svg>
        `;
        
        // Check icon SVG (for copied state)
        const checkIconSVG = `
            <svg viewBox="0 0 16 16" aria-hidden="true">
                <path d="M13.78 4.22a.75.75 0 0 1 0 1.06l-7.25 7.25a.75.75 0 0 1-1.06 0L2.22 9.28a.751.751 0 0 1 .018-1.042.751.751 0 0 1 1.042-.018L6 10.94l6.72-6.72a.75.75 0 0 1 1.06 0Z"></path>
            </svg>
            <span>Copied</span>
        `;
        
        copyButton.innerHTML = copyIconSVG;
        
        copyButton.addEventListener('click', async () => {
            const code = pre.querySelector('code');
            const text = code ? code.textContent : pre.textContent;
            
            try {
                await navigator.clipboard.writeText(text);
                
                // Show success state
                copyButton.innerHTML = checkIconSVG;
                copyButton.classList.add('copied');
                
                // Reset button after 2 seconds
                setTimeout(() => {
                    copyButton.innerHTML = copyIconSVG;
                    copyButton.classList.remove('copied');
                }, 2000);
            } catch (err) {
                console.error('Failed to copy text: ', err);
                // Fallback method for older browsers
                fallbackCopyTextToClipboard(text, copyButton, copyIconSVG, checkIconSVG);
            }
        });
        
        pre.appendChild(copyButton);
    });
}

// Fallback copy method for older browsers
function fallbackCopyTextToClipboard(text, button, copyIcon, checkIcon) {
    const textArea = document.createElement('textarea');
    textArea.value = text;
    textArea.style.position = 'fixed';
    textArea.style.left = '-999999px';
    textArea.style.top = '-999999px';
    document.body.appendChild(textArea);
    textArea.focus();
    textArea.select();
    
    try {
        document.execCommand('copy');
        button.innerHTML = checkIcon;
        button.classList.add('copied');
        
        setTimeout(() => {
            button.innerHTML = copyIcon;
            button.classList.remove('copied');
        }, 2000);
    } catch (err) {
        console.error('Fallback: Could not copy text: ', err);
    }
    
    document.body.removeChild(textArea);
}
