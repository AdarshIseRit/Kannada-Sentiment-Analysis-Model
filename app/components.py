"""
Pure HTML builders for the dashboard.

Everything here is a function from data to a string: no Streamlit calls, no I/O.
That makes the presentation layer testable and keeps ``dashboard.py`` focused on
layout and interaction.
"""

from __future__ import annotations

import html
from typing import Dict, Iterable, List, Optional

from app.theme import KANNADA_NAMES, feeling_class


def feeling_chip(label: str, extra: str = "") -> str:
    """Small coloured pill: English name, Kannada name, optional extra text."""
    kn = KANNADA_NAMES.get(str(label).lower(), "")
    return (
        f"<span class='chip {feeling_class(label)}'>"
        f"{html.escape(str(label).title())}<span class='kn'>{kn}</span>{extra}</span>"
    )


def panel_html(feelings: Iterable[str]) -> str:
    """Placeholder panel shown before a prediction exists."""
    chips = "".join(feeling_chip(f) for f in feelings)
    return (
        "<div class='panel'><p class='panel-title'>Your result will show up here. "
        f"It can spot six feelings:</p><div class='chips'>{chips}</div></div>"
    )


def result_card_html(result: Dict[str, object]) -> str:
    """Coloured result card: label, confidence meter and the full score breakdown."""
    sentiment = str(result.get("sentiment") or "")
    confidence = min(max(float(result.get("confidence") or 0.0), 0.0), 100.0)
    cleaned = str(result.get("cleaned") or "")
    preview = cleaned[:120] + ("..." if len(cleaned) > 120 else "")
    probabilities = result.get("probabilities") or {}

    rows = "".join(
        f"<div class='row {feeling_class(label)}'>"
        f"<span>{html.escape(str(label).title())}</span>"
        f"<span class='bar'><span style='width:{min(max(float(p), 0.0), 100.0):.1f}%'></span></span>"
        f"<span class='pct'>{float(p):.0f}%</span></div>"
        for label, p in sorted(probabilities.items(), key=lambda kv: -float(kv[1]))
    )
    breakdown = f"<div class='breakdown'>{rows}</div>" if rows else "<div style='height:14px'></div>"

    if result.get("is_uncertain"):
        ordered = sorted(
            probabilities.items(), key=lambda kv: -float(kv[1])
        )[:2]
        between = " and ".join(
            f"{html.escape(str(label).title())} ({float(p):.0f}%)" for label, p in ordered
        )
        note = (
            f"<div class='uncertain-note'>Not sure — this reads between {between}. "
            "There is too little separating the top two feelings to call it.</div>"
        )
        top_text = "This looks like"
    else:
        note = ""
        top_text = "This sounds"

    return (
        f"<div class='result-card {feeling_class(sentiment)}'>"
        f"<div class='result-top'><span>{top_text}</span><b>{confidence:.0f}% sure</b></div>"
        f"<div class='result-title'><span class='en'>{html.escape(sentiment.title())}</span>"
        f"<span class='kn'>{KANNADA_NAMES.get(sentiment.lower(), '')}</span></div>"
        f"<div class='meter'><span style='width:{confidence:.1f}%'></span></div>"
        f"{breakdown}{note}"
        f"<div class='result-read'>What the model read: <span class='kn'>{html.escape(preview)}</span></div>"
        "</div>"
    )


def explanation_html(words: List[Dict[str, object]], sentiment: str) -> str:
    """
    Highlight words by how much they pushed the prediction.

    Strong supporters are highlighted; the size of the tint encodes contribution.
    """
    if not words:
        return ""
    max_delta = max((abs(float(w["delta"])) for w in words), default=0.0) or 1.0
    parts: List[str] = []
    for item in words:
        word = html.escape(str(item["word"]))
        delta = float(item["delta"])
        if abs(delta) < 0.002:
            parts.append(f"<span class='why-tok'>{word}</span>")
            continue
        strength = 0.15 + 0.35 * min(abs(delta) / max_delta, 1.0)
        title = f"{delta:+.1%} when removed"
        parts.append(
            f"<mark title='{title}' style='background: color-mix(in srgb, var(--c) "
            f"{strength * 100:.0f}%, white)'>"
            f"{word}</mark>"
        )
    return (
        f"<div class='detail-card'><div class='why {feeling_class(sentiment)}'>"
        "<div class='detail-title'>Words that mattered</div>"
        "<div class='detail-sub'>Highlighted words pushed the answer; "
        "hover to see how much the confidence dropped when removed.</div>"
        f"<div class='why-tokens kn'>{''.join(parts)}</div></div></div>"
    )


def sentence_arc_html(sentences: List[Dict[str, object]]) -> str:
    """Per-sentence emotion strip for multi-sentence input."""
    if len(sentences) < 2:
        return ""
    rows = []
    for item in sentences:
        label = str(item.get("sentiment") or "")
        confidence = float(item.get("confidence") or 0.0)
        text = html.escape(str(item.get("text") or "")[:90])
        rows.append(
            f"<div class='arc-row {feeling_class(label)}'>"
            f"<div><div class='arc-text kn'>{text}</div>"
            f"<div class='arc-bar'><span style='width:{confidence:.1f}%'></span></div></div>"
            f"<div class='arc-label'>{html.escape(label.title())} {confidence:.0f}%</div></div>"
        )
    return (
        "<div class='detail-card'><div class='why'>"
        "<div class='detail-title'>Sentence by sentence</div>"
        "<div class='detail-sub'>Long text is scored clause by clause, "
        "so a mixed paragraph shows its arc instead of one blended label.</div>"
        f"<div class='arc'>{''.join(rows)}</div></div></div>"
    )


def hero_html(accuracy: Optional[float], baseline: Optional[float]) -> str:
    """Hero copy. Numbers come from metrics.json, never from prose."""
    if accuracy is None:
        badge = "<b>measuring</b>run the training pipeline to score the model"
    else:
        badge = f"<b>{accuracy * 100:.1f}%</b>on our held-out test split"
    return (
        "<div class='hero' id='try'>"
        f"<div class='badge rise'>{badge}</div>"
        "<h1 class='headline rise rise-1'>Find the <em>feeling</em> behind<br>every Kannada sentence.</h1>"
        "<p class='sub rise rise-2'>Write something in Kannada and BhavaSpandana tells you whether "
        "it sounds happy, sad, angry, afraid, disgusted or neutral. One sentence here, or a whole "
        "spreadsheet further down.</p>"
        "</div>"
    )


def section_heading_html(anchor: str, eyebrow: str, title: str, lead: str) -> str:
    return (
        f"<div class='section' id='{anchor}'><p class='eyebrow'>{eyebrow}</p>"
        f"<h2>{title}</h2><p class='lead'>{lead}</p></div>"
    )
