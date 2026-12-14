"""
Visual identity for the dashboard: colours, fonts, CSS and the logo mark.

Extracted from the 560-line ``dashboard.py`` so that layout/wiring can be read
without scrolling past 200 lines of CSS. The design itself is unchanged — it was
the strongest part of the project.
"""

from __future__ import annotations

from typing import Dict

# --------------------------------------------------------------------- colours
SENTIMENT_COLORS: Dict[str, str] = {
    "happy": "#16A34A",
    "sad": "#2563EB",
    "angry": "#DC2626",
    "anger": "#DC2626",
    "fear": "#EA580C",
    "disgust": "#7C3AED",
    "neutral": "#6B7280",
}

KANNADA_NAMES: Dict[str, str] = {
    "happy": "ಸಂತೋಷ",
    "sad": "ದುಃಖ",
    "anger": "ಕೋಪ",
    "angry": "ಕೋಪ",
    "fear": "ಭಯ",
    "disgust": "ಅಸಹ್ಯ",
    "neutral": "ತಟಸ್ಥ",
}

FEELINGS = ["happy", "sad", "anger", "fear", "disgust", "neutral"]


def get_sentiment_color(sentiment: str) -> str:
    return SENTIMENT_COLORS.get(str(sentiment).lower(), "#4B5563")


def feeling_class(label: str) -> str:
    """CSS class that sets ``--c`` for a feeling.

    Streamlit strips custom properties from inline ``style`` attributes, so
    colours travel through these classes instead.
    """
    key = str(label).lower()
    return f"f-{key}" if key in KANNADA_NAMES else "f-other"


FEELING_CSS = "<style>" + "".join(
    f".f-{key} {{ --c: {get_sentiment_color(key)}; }}" for key in KANNADA_NAMES
) + f".f-other {{ --c: {get_sentiment_color('')}; }}</style>"


# ------------------------------------------------------------------------ logo
LOGO_SVG = (
    '<svg width="32" height="32" viewBox="0 0 32 32" aria-hidden="true">'
    '<rect x="2" y="3" width="28" height="22" rx="7" fill="#1C1917"/>'
    '<path d="M7 23v7l7-6z" fill="#1C1917"/>'
    '<path d="M7 14h4l2-5 3 10 2.5-7 1.5 2h5" fill="none" stroke="#F5B700" stroke-width="2.4" '
    'stroke-linecap="round" stroke-linejoin="round"/></svg>'
)

HERO_LETTERS = [
    ("ಅ", 90, 300, 200),
    ("ಭಾ", 1180, 260, 170),
    ("ಸ್ಪಂ", 110, 760, 150),
    ("ದ", 1200, 720, 210),
    ("ಕ", 20, 540, 130),
]

HERO_LETTERS_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 1440 900'>"
    "<g fill='%231C1917' fill-opacity='0.05' font-family='Noto Sans Kannada, Nirmala UI, Tunga, sans-serif' font-weight='600'>"
    + "".join(f"<text x='{x}' y='{y}' font-size='{size}'>{ch}</text>" for ch, x, y, size in HERO_LETTERS)
    + "</g></svg>"
)


# ------------------------------------------------------------------------- css
CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Anek+Kannada:wght@400;500;600;700&family=DM+Sans:opsz,wght@9..40,400;9..40,500;9..40,600&display=swap');

:root {
    --ink: #1C1917;
    --muted: #5F5B57;
    --line: rgba(0, 0, 0, 0.08);
    --gold: #F5B700;   /* Karnataka flag yellow, used sparingly as the brand accent */
    --ease: cubic-bezier(0.16, 1, 0.3, 1);
    /* Anek Kannada carries matching Kannada + Latin letterforms; DM Sans for reading text */
    --font: "DM Sans", "Anek Kannada", "Noto Sans Kannada", "Nirmala UI", sans-serif;
    --font-display: "Anek Kannada", "DM Sans", "Nirmala UI", sans-serif;
}

/* body font everywhere except Streamlit's icon font */
.stApp, .stApp p, .stApp li, .stApp label, .stApp textarea, .stApp input,
.stApp button, .stApp h1, .stApp h2, .stApp h3,
.stApp span:not([data-testid="stIconMaterial"]) { font-family: var(--font); }
.stApp .brand, .stApp .headline, .stApp .section h2, .stApp .kn,
.stApp .result-title, .stApp textarea { font-family: var(--font-display); }
::selection { background: rgba(245, 183, 0, 0.35); }

[data-testid="stHeader"] { background: transparent; }
/* hero background: soft tint + faint Kannada letters (HERO_LETTERS_SVG), painted on the page
   container so it sits behind everything and scrolls with the content */
[data-testid="stMain"] {
    background:
        url("data:image/svg+xml;utf8,__LETTERS__") top center / 100% auto no-repeat local,
        linear-gradient(180deg, #E9EFE6 0px, #F3F1E9 520px, #FAFAF7 900px) top / 100% 900px no-repeat local,
        #FAFAF7;
}
.block-container { max-width: 1120px; padding-top: 1.5rem; padding-bottom: 2rem; }

/* ---------- top bar ---------- */
.brand {
    display: inline-flex; align-items: center; gap: 10px;
    font-size: 25px; font-weight: 600; color: var(--ink); line-height: 1;
}
.brand svg { flex: none; }
.brand small { font-family: var(--font); font-size: 13px; font-weight: 400; color: var(--muted); padding-top: 4px; }
.nav-links { display: flex; justify-content: center; gap: 36px; margin: 0; }
.nav-links a { font-size: 15px; color: #1A1A1A; text-decoration: none; opacity: 0.9; transition: opacity 0.18s ease; }
.nav-links a:hover { opacity: 0.55; }
.status { display: inline-flex; align-items: center; gap: 8px; font-size: 14px; color: var(--ink);
          background: #fff; border: 1px solid var(--line); border-radius: 10px; padding: 9px 16px; }
.dot { width: 8px; height: 8px; border-radius: 50%; background: #22C55E; box-shadow: 0 0 0 3px rgba(34, 197, 94, 0.18); }
.st-key-load_model, .st-key-check { width: 100% !important; }
.st-key-load_model .stButton, .st-key-check .stButton { display: flex; justify-content: flex-end; }
.st-key-load_model button { border-radius: 10px; padding: 0.55rem 1.3rem; }

/* ---------- hero ---------- */
.hero { text-align: center; padding: clamp(44px, 8vh, 88px) 0 36px; }
.badge {
    display: inline-flex; align-items: center; gap: 12px;
    background: #fff; border: 1px solid var(--line); border-radius: 999px;
    padding: 6px 16px 6px 6px; font-size: 13.5px; color: #4A4A4A;
}
.badge b { background: var(--ink); color: #fff; border-radius: 999px; padding: 3px 12px; font-weight: 500; }
.headline {
    margin: 22px auto 0; font-size: clamp(36px, 5.6vw, 70px); line-height: 1.02;
    font-weight: 600; letter-spacing: -0.02em; color: var(--ink);
}
/* marker-pen highlight on the key word */
.headline em { font-style: normal; text-decoration: underline; text-decoration-color: rgba(245, 183, 0, 0.6);
    text-decoration-thickness: 0.14em; text-underline-offset: 0.1em; text-decoration-skip-ink: none; }
.sub { margin: 18px auto 0; font-size: clamp(15px, 1.3vw, 17px); line-height: 1.65; color: var(--muted); max-width: 60ch; text-wrap: balance; }

/* ---------- prompt card (st.container key="prompt") ---------- */
.st-key-prompt {
    background: #fff;
    border: 1px solid var(--line); border-radius: 20px; padding: 18px 18px 14px;
    box-shadow: 0 18px 44px -26px rgba(0, 0, 0, 0.28);
    transition: border-color 0.18s ease, box-shadow 0.18s ease;
}
.st-key-prompt:focus-within { border-color: rgba(0, 0, 0, 0.3); box-shadow: 0 0 0 4px rgba(245, 183, 0, 0.18), 0 18px 44px -26px rgba(0, 0, 0, 0.28); }
.st-key-prompt [data-baseweb="textarea"],
.st-key-prompt [data-baseweb="base-input"] { background: transparent; border: 0; }
/* Streamlit gives children a fixed pixel width that ignores the card padding */
.st-key-prompt [data-testid="stElementContainer"] { width: 100% !important; }
.st-key-prompt textarea { resize: none; background: transparent; font-size: 19px; line-height: 1.55; padding: 2px 4px; }
.st-key-check button { border-radius: 12px; padding: 0.6rem 1.2rem; white-space: nowrap; }

/* ---------- result panel (right of the input) ---------- */
.panel {
    border-radius: 20px; padding: 20px 22px; min-height: 100%;
    border: 1px solid var(--line); background: rgba(255, 255, 255, 0.75);
    box-sizing: border-box; max-width: 100%;
}
.panel-title { font-size: 0.85rem; color: var(--muted); margin: 0 0 12px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; }
.chip {
    display: inline-flex; align-items: baseline; gap: 6px; padding: 6px 12px; border-radius: 999px;
    font-size: 14px; font-weight: 500; color: var(--c);
    background: color-mix(in srgb, var(--c) 10%, white); border: 1px solid color-mix(in srgb, var(--c) 22%, white);
}
.chip .kn { font-size: 13px; opacity: 0.8; font-weight: 500; }
.chip b { color: var(--ink); font-weight: 600; }

.result-card {
    border-radius: 20px; padding: 20px 22px;
    background: color-mix(in srgb, var(--c) 9%, white);
    border: 1px solid color-mix(in srgb, var(--c) 28%, white);
    box-shadow: 0 18px 44px -28px color-mix(in srgb, var(--c) 70%, black);
    box-sizing: border-box; max-width: 100%; overflow: hidden;
}
.result-top { display: flex; justify-content: space-between; align-items: baseline; font-size: 0.85rem; color: var(--muted); }
.result-top b { color: var(--c); font-size: 0.95rem; }
.result-title { display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; margin: 2px 0 10px; }
.result-title .en { font-size: 2.6rem; font-weight: 700; color: var(--c); letter-spacing: -0.02em; line-height: 1.1; }
.result-title .kn { font-size: 1.5rem; font-weight: 500; color: color-mix(in srgb, var(--c) 75%, black); }
.meter { height: 8px; border-radius: 99px; background: color-mix(in srgb, var(--c) 15%, white); overflow: hidden; }
.meter span { display: block; height: 100%; border-radius: 99px; background: var(--c); }
.breakdown { margin: 16px 0 12px; display: grid; gap: 7px; }
.row { display: grid; grid-template-columns: 70px minmax(0, 1fr) 42px; align-items: center; gap: 10px; font-size: 13px; color: var(--muted); }
.row .bar { height: 6px; border-radius: 99px; background: rgba(0, 0, 0, 0.06); overflow: hidden; }
.row .bar span { display: block; height: 100%; border-radius: 99px; background: var(--c); }
.row .pct { text-align: right; font-variant-numeric: tabular-nums; }
.result-read { font-size: 0.82rem; color: var(--muted); overflow-wrap: anywhere; word-break: break-word; border-top: 1px solid color-mix(in srgb, var(--c) 20%, white); padding-top: 10px; }
.result-read .kn { color: var(--ink); }
.uncertain-note { font-size: 0.82rem; color: #92400E; background: #FFFBEB; border: 1px solid #FDE68A;
                  border-radius: 10px; padding: 8px 10px; margin-top: 10px; overflow-wrap: anywhere; }

/* ---------- explanations + sentence arc ---------- */
.detail-card {
    margin-top: 16px;
    background: #fff;
    border: 1px solid var(--line);
    border-radius: 20px;
    padding: 20px 22px;
    box-shadow: 0 18px 44px -26px rgba(0, 0, 0, 0.16);
    box-sizing: border-box;
    width: 100%;
    max-width: 100%;
    min-width: 0;
    overflow: hidden;
}
.detail-card .why { margin-top: 0; min-width: 0; }
.detail-title { font-size: 1.05rem; font-weight: 600; color: var(--ink); margin: 0 0 4px; }
.detail-sub { font-size: 0.84rem; color: var(--muted); line-height: 1.45; margin: 0 0 12px; }
.why { margin-top: 12px; font-size: 0.85rem; color: var(--muted); min-width: 0; }
.why mark { background: color-mix(in srgb, var(--c) 18%, white); color: var(--ink); border-radius: 4px; padding: 1px 4px; max-width: 100%; overflow-wrap: anywhere; }
.why-tokens { display: flex; flex-wrap: wrap; gap: 5px 6px; line-height: 1.85; color: var(--ink); max-width: 100%; }
.why-tok { display: inline-block; padding: 1px 5px; border-radius: 5px; background: rgba(0, 0, 0, 0.03); max-width: 100%; overflow-wrap: anywhere; }
.arc { margin-top: 4px; display: grid; gap: 10px; min-width: 0; width: 100%; }
.arc-row { display: grid; grid-template-columns: minmax(0, 1fr) auto; gap: 12px; align-items: center; font-size: 0.82rem; min-width: 0; width: 100%; }
.arc-row > div { min-width: 0; }
.arc-bar { height: 7px; border-radius: 99px; background: rgba(0, 0, 0, 0.06); overflow: hidden; margin-top: 4px; width: 100%; }
.arc-bar span { display: block; height: 100%; border-radius: 99px; background: var(--c); }
.arc-label { text-align: right; color: var(--c); font-weight: 600; font-variant-numeric: tabular-nums; white-space: nowrap; }
.arc-text { color: var(--ink); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; max-width: 100%; }

/* ---------- lower sections ---------- */
.section { scroll-margin-top: 80px; padding-top: 80px; }
.section .eyebrow { font-size: 13px; font-weight: 600; color: #A07800; letter-spacing: 0.04em; text-transform: uppercase; margin: 0; }
.section h2 { font-size: clamp(28px, 3vw, 38px); font-weight: 600; letter-spacing: -0.02em; margin: 6px 0 8px; padding: 0; line-height: 1.1; }
.section p.lead { color: var(--muted); margin: 0 0 20px; max-width: 64ch; line-height: 1.65; }
.section p.lead code { color: var(--ink); }
.honest { font-size: 0.85rem; color: var(--muted); border-left: 3px solid var(--gold); padding: 6px 0 6px 12px; margin: 12px 0; }

.footer {
    margin-top: 80px; padding-top: 20px; border-top: 1px solid var(--line);
    display: flex; justify-content: space-between; flex-wrap: wrap; gap: 8px; font-size: 13px; color: var(--muted);
}

/* gentle one-time entrance for the hero text only */
@keyframes rise { from { opacity: 0; transform: translate3d(0, 14px, 0); } to { opacity: 1; transform: none; } }
.rise { animation: rise 0.9s var(--ease) both; }
.rise-1 { animation-delay: 80ms; }
.rise-2 { animation-delay: 160ms; }
@media (prefers-reduced-motion: reduce) { .rise { animation: none; } }

@media (max-width: 900px) {
    .nav-links { gap: 20px; }
    .brand small { display: none; }
}
@media (max-width: 640px) {
    .nav-links { display: none; }
    .hero { padding-top: 28px; }
    .st-key-prompt textarea { font-size: 17px; } /* stay >= 16px or iOS zooms on focus */
    /* letters get too small and crowded on phones; keep only the tint */
    [data-testid="stMain"] {
        background: linear-gradient(180deg, #E9EFE6 0px, #FAFAF7 700px) top / 100% 700px no-repeat local, #FAFAF7;
    }
}
</style>
"""


def page_css() -> str:
    """Full stylesheet, with the hero letter SVG inlined."""
    return CUSTOM_CSS.replace("__LETTERS__", HERO_LETTERS_SVG) + FEELING_CSS
