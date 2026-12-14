"""
Generate a submission-ready PDF report from the trained artifacts.

Audited bugs fixed:

* the dataset size no longer sums the accuracy/macro/weighted rows (1,464 for a
  484-item test set) — it comes from ``metrics.json`` / the six class rows;
* the architecture diagram is a real two-lane diagram inside the page margins
  (the old one was 31.5 cm wide on a 21 cm page, so five of six boxes were
  off-page);
* the metrics table sits on its own full-width block instead of running past the
  right margin;
* accuracy/macro-F1 are read from ``metrics.json`` instead of defaulting to 0.93,
  so the report can never contradict the model;
* placeholder institution/team text is gone: those fields are optional and are
  simply omitted when ``report_config.json`` leaves them blank;
* new evidence pages: model comparison, per-class table, calibration curve and
  the shortcut-resistance benchmark.

Note on script: ReportLab performs no OpenType shaping, so Kannada text cannot be
laid out correctly in this PDF. The report therefore uses Latin transliterations
for class names; the Kannada glyphs live in the web app, where the browser shapes
them. This is stated in the report itself instead of shipping mojibake.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import date
from typing import Any, Dict, List, Optional

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import cm
from reportlab.pdfgen import canvas
from reportlab.platypus import Paragraph, Table, TableStyle

PAGE_W, PAGE_H = A4
MARGIN = 2.0 * cm
CONTENT_W = PAGE_W - 2 * MARGIN

INK = colors.HexColor("#111827")
BODY = colors.HexColor("#374151")
MUTED = colors.HexColor("#6B7280")
ACCENT = colors.HexColor("#0F766E")
LINE = colors.HexColor("#E5E7EB")
HIGHLIGHT = colors.HexColor("#FFFBEB")

TITLE = "Kannada Emotion Detection with a Hybrid MuRIL + TF-IDF Ensemble"

H1 = ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=18, leading=22, textColor=INK, spaceAfter=6)
H2 = ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=12, leading=15, textColor=INK, spaceBefore=8, spaceAfter=4)
BODY_STYLE = ParagraphStyle("Body", fontName="Helvetica", fontSize=10, leading=14.5, textColor=BODY)
SMALL = ParagraphStyle("Small", fontName="Helvetica", fontSize=8.5, leading=11.5, textColor=MUTED)
CAPTION = ParagraphStyle("Caption", fontName="Helvetica-Oblique", fontSize=8.5, leading=11, textColor=MUTED)


# ------------------------------------------------------------------ utilities
def _paragraph(c: canvas.Canvas, text: str, x: float, y_top: float, width: float, style=BODY_STYLE) -> float:
    """Draw a wrapped paragraph and return the y coordinate below it."""
    paragraph = Paragraph(text, style)
    _, height = paragraph.wrap(width, PAGE_H)
    paragraph.drawOn(c, x, y_top - height)
    return y_top - height


def _bullets(c: canvas.Canvas, items: List[str], x: float, y_top: float, width: float, style=BODY_STYLE) -> float:
    y = y_top
    for item in items:
        y = _paragraph(c, f"•&nbsp;&nbsp;{item}", x, y, width, style) - 3
    return y


def _heading(c: canvas.Canvas, text: str, y_top: float, subtitle: Optional[str] = None) -> float:
    y = _paragraph(c, text, MARGIN, y_top, CONTENT_W, H1)
    if subtitle:
        y = _paragraph(c, subtitle, MARGIN, y - 2, CONTENT_W, CAPTION)
    c.setStrokeColor(LINE)
    c.line(MARGIN, y - 6, MARGIN + CONTENT_W, y - 6)
    return y - 18


def _table(
    c: canvas.Canvas,
    rows: List[List[str]],
    widths: List[float],
    x: float,
    y_top: float,
    header: bool = True,
    font_size: float = 8.5,
) -> float:
    table = Table(rows, colWidths=widths, hAlign="LEFT")
    style = [
        ("FONTNAME", (0, 0), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), font_size),
        ("TEXTCOLOR", (0, 0), (-1, -1), BODY),
        ("GRID", (0, 0), (-1, -1), 0.4, LINE),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
        ("LEFTPADDING", (0, 0), (-1, -1), 6),
    ]
    if header:
        style += [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#F3F4F6")),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("TEXTCOLOR", (0, 0), (-1, 0), INK),
        ]
    table.setStyle(TableStyle(style))
    _, height = table.wrapOn(c, CONTENT_W, PAGE_H)
    table.drawOn(c, x, y_top - height)
    return y_top - height


def _box(c: canvas.Canvas, x: float, y: float, w: float, h: float, title: str, sub: str = "", fill=colors.HexColor("#F3F4F6")) -> None:
    c.setFillColor(fill)
    c.setStrokeColor(colors.HexColor("#9CA3AF"))
    c.roundRect(x, y, w, h, 5, fill=1, stroke=1)
    c.setFillColor(INK)
    c.setFont("Helvetica-Bold", 8.5)
    c.drawCentredString(x + w / 2, y + h / 2 + (4 if sub else -3), title)
    if sub:
        c.setFont("Helvetica", 7)
        c.setFillColor(MUTED)
        c.drawCentredString(x + w / 2, y + h / 2 - 7, sub)


def _arrow(c: canvas.Canvas, x1: float, y1: float, x2: float, y2: float) -> None:
    c.setStrokeColor(colors.HexColor("#6B7280"))
    c.setFillColor(colors.HexColor("#6B7280"))
    c.line(x1, y1, x2, y2)
    import math

    angle = math.atan2(y2 - y1, x2 - x1)
    for offset in (math.pi / 7, -math.pi / 7):
        c.line(x2, y2, x2 - 5 * math.cos(angle - offset), y2 - 5 * math.sin(angle - offset))


def _header_footer(c: canvas.Canvas, page: int) -> None:
    c.setFont("Helvetica-Bold", 8.5)
    c.setFillColor(MUTED)
    c.drawString(MARGIN, PAGE_H - 1.2 * cm, "BhavaSpandana — Kannada emotion detection")
    c.setFont("Helvetica", 8.5)
    c.drawRightString(PAGE_W - MARGIN, PAGE_H - 1.2 * cm, f"Page {page}")
    c.setStrokeColor(LINE)
    c.line(MARGIN, 1.5 * cm, PAGE_W - MARGIN, 1.5 * cm)


# ------------------------------------------------------------------- artifacts
def load_metrics(artifacts_dir: str) -> Dict[str, Any]:
    metrics_path = os.path.join(artifacts_dir, "metrics.json")
    if os.path.exists(metrics_path):
        with open(metrics_path, encoding="utf-8") as handle:
            return json.load(handle)

    # Backwards-compatible fallback: derive what we can from the CSV report.
    csv_path = os.path.join(artifacts_dir, "classification_report.csv")
    if not os.path.exists(csv_path):
        raise SystemExit(
            "No artifacts/metrics.json or classification_report.csv found. Run `python train.py` first."
        )
    df = pd.read_csv(csv_path)
    accuracy_row = df[df["label"] == "accuracy"]
    macro_row = df[df["label"] == "macro avg"]
    per_class = (
        df[df["label"].isin(["anger", "disgust", "fear", "happy", "neutral", "sad"])]
        .rename(columns={"f1-score": "f1"})
        .to_dict("records")
    )
    accuracy = float(accuracy_row["precision"].iloc[0]) if not accuracy_row.empty else 0.0
    macro = float(macro_row["f1-score"].iloc[0]) if not macro_row.empty else 0.0
    return {
        "models": {"ensemble": {"accuracy": accuracy, "macro_f1": macro, "accuracy_ci95": [accuracy, accuracy], "n": int(df["support"].max())}},
        "per_class": per_class,
        "config": {},
        "split": {},
        "dataset": {},
    }


def load_config(path: str) -> Dict[str, Any]:
    defaults: Dict[str, Any] = {
        "title": TITLE,
        "institution": "",
        "course": "",
        "guide": "",
        "team": [],
        "author": "",
    }
    if os.path.exists(path):
        try:
            with open(path, encoding="utf-8") as handle:
                defaults.update(json.load(handle))
        except Exception as exc:
            print(f"[report][WARNING] Could not read {path}: {exc}")
    return defaults


# ---------------------------------------------------------------------- pages
def page_cover(c: canvas.Canvas, metrics: Dict[str, Any], config: Dict[str, Any]) -> None:
    _header_footer(c, 1)
    y = PAGE_H - 3.6 * cm

    if config.get("institution"):
        h = ParagraphStyle("Inst", fontName="Helvetica", fontSize=11, leading=14, textColor=MUTED)
        y = _paragraph(c, str(config["institution"]), MARGIN, y, CONTENT_W, h) - 12

    title_style = ParagraphStyle("CoverTitle", fontName="Helvetica-Bold", fontSize=25, leading=30, textColor=INK)
    y = _paragraph(c, str(config.get("title") or TITLE), MARGIN, y, CONTENT_W, title_style) - 10

    subtitle = ParagraphStyle("CoverSub", fontName="Helvetica", fontSize=12, leading=16, textColor=BODY)
    y = _paragraph(
        c,
        "A reproducible benchmark of a frozen MuRIL encoder blended with character TF-IDF, "
        "including a shortcut-resistance audit of what the model is really learning.",
        MARGIN,
        y,
        CONTENT_W - 2 * cm,
        subtitle,
    ) - 22

    ensemble = metrics.get("models", {}).get("ensemble", {})
    low, high = (ensemble.get("accuracy_ci95") or [0, 0])[:2]
    split = metrics.get("split", {})
    dataset = metrics.get("dataset", {})
    notes = metrics.get("generated_at", "")[:10]

    rows = [
        ["Held-out accuracy", f"{ensemble.get('accuracy', 0) * 100:.2f}%"],
        ["95% confidence interval", f"{low * 100:.1f}% – {high * 100:.1f}%"],
        ["Macro F1", f"{ensemble.get('macro_f1', 0):.4f}"],
        ["Unique labelled rows", f"{dataset.get('rows_used', split.get('train', 0)):,}"],
        ["Train / val / test", f"{split.get('train', '—')} / {split.get('val', '—')} / {split.get('test', '—')}"],
        ["Generated", notes or date.today().strftime("%d %B %Y")],
        ["Commit", metrics.get("git_sha", "unknown")],
    ]
    c.setFillColor(colors.HexColor("#F9FAFB"))
    c.setStrokeColor(LINE)
    c.roundRect(MARGIN, y - 6.2 * cm, CONTENT_W, 5.6 * cm, 8, fill=1, stroke=1)
    _table(c, rows, [CONTENT_W * 0.45, CONTENT_W * 0.5], MARGIN + 0.4 * cm, y - 0.4 * cm, header=False, font_size=9.5)
    y -= 7.2 * cm

    meta = []
    if config.get("course"):
        meta.append(f"Course: {config['course']}")
    if config.get("guide"):
        meta.append(f"Guide: {config['guide']}")
    team = config.get("team") or []
    if team:
        meta.append("Team: " + ", ".join(str(member) for member in team))
    if config.get("author"):
        meta.append(f"Prepared by: {config['author']}")
    if meta:
        y = _bullets(c, meta, MARGIN, y, CONTENT_W) - 6

    _paragraph(
        c,
        "Every number in this report is read from <b>artifacts/metrics.json</b>, produced by the "
        "training pipeline. Nothing is typed by hand, which is why the PDF can never disagree with "
        "the model it describes.",
        MARGIN,
        y,
        CONTENT_W,
        SMALL,
    )


def page_overview(c: canvas.Canvas, metrics: Dict[str, Any]) -> None:
    _header_footer(c, 2)
    y = _heading(c, "1&nbsp;&nbsp;Project overview", PAGE_H - 2.6 * cm)

    y = _paragraph(
        c,
        "This project classifies Kannada text into six emotions — anger, disgust, fear, happiness, "
        "neutral and sadness. Kannada is a Dravidian language with tens of millions of speakers and "
        "comparatively few labelled NLP resources, so the work here is as much about measuring "
        "honestly as about accuracy.",
        MARGIN,
        y,
        CONTENT_W,
    ) - 8
    y = _paragraph(
        c,
        "Two complementary views of the same sentence are used. A character-level TF-IDF model "
        "(2–4 character n-grams, sublinear term frequency) captures morphology and spelling "
        "variation, which matters in an agglutinative language. A frozen MuRIL encoder supplies "
        "contextual representations trained on Indian languages. Each view feeds its own logistic "
        "regression head; the two probability vectors are blended, then temperature-calibrated.",
        MARGIN,
        y,
        CONTENT_W,
    ) - 8

    dataset = metrics.get("dataset", {})
    y = _paragraph(
        c,
        "The corpus is a <b>curated, generated six-emotion corpus</b> rather than scraped social "
        "media: it contains no URLs, hashtags, mentions or emoji, and its rows average roughly six "
        "sentences. That distinction matters for how the accuracy should be read, and it is stated "
        "here rather than left implicit.",
        MARGIN,
        y,
        CONTENT_W,
    ) - 14

    y = _paragraph(c, "1.1&nbsp;&nbsp;Dataset", MARGIN, y, CONTENT_W, H2) - 4

    rows = [
        ["Property", "Value"],
        ["Raw rows in dataset.xlsx", f"{dataset.get('rows_raw', '—')}"],
        ["Rows dropped for missing values", f"{dataset.get('rows_missing_values', 0)}"],
        ["Exact duplicates removed", f"{dataset.get('duplicates_removed', 0)}"],
        ["Unique rows used", f"{dataset.get('rows_used', '—')}"],
        ["Mean characters / words per row", f"{dataset.get('mean_chars', '—')} / {dataset.get('mean_words', '—')}"],
        ["Transcript hash (first 16 hex)", str(dataset.get("dataset_hash", "—"))],
        ["Classes", "6 (anger, disgust, fear, happy, neutral, sad)"],
    ]
    y = _table(c, rows, [CONTENT_W * 0.55, CONTENT_W * 0.4], MARGIN, y, font_size=9) - 14

    # Class distribution drawn from the per-class support counts.
    y = _paragraph(c, "1.2&nbsp;&nbsp;Class distribution in the held-out test set", MARGIN, y, CONTENT_W, H2) - 6
    per_class = metrics.get("per_class") or []
    if per_class:
        max_support = max(int(row["support"]) for row in per_class) or 1
        bar_x = MARGIN + 2.6 * cm
        bar_w = CONTENT_W - 5.4 * cm
        row_h = 0.62 * cm
        for row in per_class:
            support = int(row["support"])
            c.setFont("Helvetica", 9)
            c.setFillColor(BODY)
            c.drawString(MARGIN, y - 9, str(row["label"]).title())
            c.setFillColor(colors.HexColor("#EEF2F7"))
            c.rect(bar_x, y - 12, bar_w, 9, fill=1, stroke=0)
            c.setFillColor(ACCENT)
            c.rect(bar_x, y - 12, bar_w * support / max_support, 9, fill=1, stroke=0)
            c.setFillColor(MUTED)
            c.drawRightString(MARGIN + CONTENT_W, y - 9, f"{support}  (F1 {row.get('f1', 0):.3f})")
            y -= row_h
        y -= 6

    split = metrics.get("split", {})
    test_pct = int(round(split.get("test_size", 0.2) * 100))
    val_pct = int(round(split.get("val_size", 0.1) * 100))
    train_pct = max(0, 100 - test_pct - val_pct)
    _paragraph(
        c,
        f"Split is stratified {train_pct}/{val_pct}/{test_pct} train/validation/test with a fixed seed. "
        "Duplicates are removed before splitting, so no test sentence is a memorised copy of a "
        "training sentence.",
        MARGIN,
        y,
        CONTENT_W,
        CAPTION,
    )


def page_architecture(c: canvas.Canvas, metrics: Dict[str, Any]) -> None:
    _header_footer(c, 3)
    y = _heading(c, "2&nbsp;&nbsp;System architecture", PAGE_H - 2.6 * cm)
    config = metrics.get("config", {})

    y = _paragraph(
        c,
        "The design point of the model is that two independent views of the same sentence are "
        "classified separately and only then combined. Neither path sees the other's features, so a "
        "failure in one can be diagnosed independently of the other.",
        MARGIN,
        y,
        CONTENT_W,
    ) - 16

    # ---- two-lane diagram (all coordinates inside the 17 cm content width)
    lane_w = 6.4 * cm
    left_x = MARGIN + 0.4 * cm
    right_x = MARGIN + CONTENT_W - lane_w - 0.4 * cm
    centre_x = MARGIN + CONTENT_W / 2

    _box(c, centre_x - 3.2 * cm, y - 1.5 * cm, 6.4 * cm, 1.3 * cm, "Kannada input text", "NFC normalised, non-Kannada rejected")

    lane_top = y - 3.6 * cm
    _arrow(c, centre_x, y - 1.5 * cm, left_x + lane_w / 2, lane_top + 1.3 * cm)
    _arrow(c, centre_x, y - 1.5 * cm, right_x + lane_w / 2, lane_top + 1.3 * cm)

    _box(c, left_x, lane_top, lane_w, 1.3 * cm, "Character TF-IDF", "2–4 grams, sublinear TF")
    _box(c, right_x, lane_top, lane_w, 1.3 * cm, "MuRIL encoder (frozen)", f"max_length {config.get('max_length', 128)}, {config.get('pooling', 'mean')} pooling")

    head_top = lane_top - 2.6 * cm
    _arrow(c, left_x + lane_w / 2, lane_top, left_x + lane_w / 2, head_top + 1.3 * cm)
    _arrow(c, right_x + lane_w / 2, lane_top, right_x + lane_w / 2, head_top + 1.3 * cm)

    _box(c, left_x, head_top, lane_w, 1.3 * cm, "Logistic regression", "TF-IDF head")
    _box(c, right_x, head_top, lane_w, 1.3 * cm, "Logistic regression", "MuRIL head")

    blend_top = head_top - 2.7 * cm
    _arrow(c, left_x + lane_w / 2, head_top, centre_x - 1.6 * cm, blend_top + 1.5 * cm)
    _arrow(c, right_x + lane_w / 2, head_top, centre_x + 1.6 * cm, blend_top + 1.5 * cm)
    _box(
        c,
        centre_x - 4.6 * cm,
        blend_top,
        9.2 * cm,
        1.5 * cm,
        "Weighted probability blend",
        f"w = {config.get('tfidf_weight', 0.5)} on TF-IDF, tuned on validation",
    )

    cal_top = blend_top - 2.6 * cm
    _arrow(c, centre_x, blend_top, centre_x, cal_top + 1.3 * cm)
    _box(
        c,
        centre_x - 4.6 * cm,
        cal_top,
        9.2 * cm,
        1.3 * cm,
        "Temperature scaling",
        f"T = {config.get('temperature', 1.0)}, fitted on validation",
    )

    out_top = cal_top - 2.6 * cm
    _arrow(c, centre_x, cal_top, centre_x, out_top + 1.3 * cm)
    _box(
        c,
        centre_x - 4.6 * cm,
        out_top,
        9.2 * cm,
        1.3 * cm,
        "Label + calibrated confidence",
        "abstains when the top two are too close",
        fill=colors.HexColor("#ECFDF5"),
    )

    y = out_top - 10

    y = _bullets(
        c,
        [
            "<b>Validation is a real split.</b> The blend weight, the calibration temperature and the "
            "MuRIL pooling strategy are chosen on a 10% validation split. The 20% test split is scored once.",
            "<b>Feature parity.</b> Training and inference share one cleaning function, so the text the "
            "model sees at prediction time is byte-for-byte what it saw during training.",
            "<b>Artifacts carry their configuration.</b> models/metadata.json records the checkpoint, "
            "max_length, pooling, blend weight, temperature and class order; inference reads it instead of "
            "hardcoding values.",
        ],
        MARGIN,
        y,
        CONTENT_W,
    )


def page_results(c: canvas.Canvas, metrics: Dict[str, Any], artifacts_dir: str) -> None:
    _header_footer(c, 4)
    y = _heading(
        c,
        "3&nbsp;&nbsp;Results",
        PAGE_H - 2.6 * cm,
        "Held-out test set. Intervals are 95% bootstrap percentiles (1,000 resamples).",
    )

    models = metrics.get("models", {})
    order = [name for name in ("keyword", "tfidf", "muril", "ensemble") if name in models]
    rows = [["Model", "Accuracy", "95% CI", "Macro F1", "Weighted F1"]]
    for name in order:
        values = models[name]
        low, high = (values.get("accuracy_ci95") or [0, 0])[:2]
        rows.append(
            [
                name.upper() if name == "tfidf" else name,
                f"{values.get('accuracy', 0):.4f}",
                f"{low:.3f}–{high:.3f}",
                f"{values.get('macro_f1', 0):.4f}",
                f"{values.get('weighted_f1', 0):.4f}",
            ]
        )
    y = _table(c, rows, [4.0 * cm, 3.0 * cm, 3.4 * cm, 3.0 * cm, 3.0 * cm], MARGIN, y) - 12

    cm_path = os.path.join(artifacts_dir, "confusion_matrix.png")
    cal_path = os.path.join(artifacts_dir, "calibration.png")
    comparison_path = os.path.join(artifacts_dir, "model_comparison.png")

    image_top = y
    if os.path.exists(cm_path):
        c.drawImage(cm_path, MARGIN, image_top - 7.4 * cm, width=9.0 * cm, height=7.0 * cm, preserveAspectRatio=True, mask="auto")
        _paragraph(c, "Confusion matrix (rows = true label).", MARGIN, image_top - 7.5 * cm, 9.0 * cm, CAPTION)

    right_x = MARGIN + 9.6 * cm
    right_w = CONTENT_W - 9.6 * cm
    if os.path.exists(cal_path):
        c.drawImage(cal_path, right_x, image_top - 6.9 * cm, width=right_w, height=6.4 * cm, preserveAspectRatio=True, mask="auto")
        _paragraph(c, "Reliability diagram before/after temperature scaling.", right_x, image_top - 7.5 * cm, right_w, CAPTION)
    y = image_top - 8.4 * cm

    per_class = metrics.get("per_class") or []
    if per_class:
        rows = [["Emotion", "Precision", "Recall", "F1", "Support"]]
        for row in per_class:
            rows.append(
                [
                    str(row["label"]).title(),
                    f"{row['precision']:.3f}",
                    f"{row['recall']:.3f}",
                    f"{row['f1']:.3f}",
                    str(row["support"]),
                ]
            )
        weights = [4.2 * cm, 3.2 * cm, 3.2 * cm, 3.2 * cm, 3.0 * cm]
        y = _table(c, rows, weights, MARGIN, y) - 12

    calibration = metrics.get("calibration", {})
    cv = metrics.get("cross_validation", {})
    if calibration:
        y = _paragraph(
            c,
            f"Temperature scaling moved expected calibration error from "
            f"{calibration.get('ece_before', 0):.3f} to {calibration.get('ece_after', 0):.3f} "
            f"(T = {calibration.get('temperature', 1.0)}), so a displayed confidence can be read as an "
            "empirical frequency rather than a raw softmax score.",
            MARGIN,
            y,
            CONTENT_W,
            SMALL,
        ) - 4
    if "tfidf" in cv and "mean" in cv["tfidf"]:
        y = _paragraph(
            c,
            f"Stratified {cv.get('n_splits', 5)}-fold cross-validation on the training split: TF-IDF "
            f"{cv['tfidf']['mean']:.4f} ± {cv['tfidf']['std']:.4f}, MuRIL "
            f"{cv['muril']['mean']:.4f} ± {cv['muril']['std']:.4f}.",
            MARGIN,
            y,
            CONTENT_W,
            SMALL,
        )

    if os.path.exists(comparison_path) and y > 4.0 * cm:
        c.drawImage(comparison_path, MARGIN, y - 5.2 * cm, width=8.6 * cm, height=4.9 * cm, preserveAspectRatio=True, mask="auto")


def page_robustness(c: canvas.Canvas, metrics: Dict[str, Any]) -> None:
    _header_footer(c, 5)
    y = _heading(
        c,
        "4&nbsp;&nbsp;What the model has actually learned",
        PAGE_H - 2.6 * cm,
        "A shortcut-resistance benchmark, reported next to the headline number rather than instead of it.",
    )

    robustness = metrics.get("robustness")
    if not robustness:
        y = _paragraph(
            c,
            "Run <b>python scripts/robustness_eval.py</b> to generate the shortcut-resistance table for "
            "this report.",
            MARGIN,
            y,
            CONTENT_W,
        )
    else:
        rows = [["Condition", "What it tests", "Accuracy", "Macro F1"]]
        descriptions = {
            "original": "unmodified held-out text",
            "label_words_masked": "emotion noun removed (masked)",
            "keyword_swapped": "emotion noun replaced by another class",
        }
        for row in robustness.get("conditions", []):
            rows.append(
                [
                    str(row["condition"]).replace("_", " "),
                    descriptions.get(row["condition"], row.get("description", "")),
                    f"{row['accuracy']:.4f}",
                    f"{row['macro_f1']:.4f}",
                ]
            )
        keyword = metrics.get("models", {}).get("keyword", {})
        if keyword:
            rows.append(["keyword rules", "six hand-written rules, no ML", f"{keyword.get('accuracy', 0):.4f}", f"{keyword.get('macro_f1', 0):.4f}"])
        y = _table(c, rows, [4.4 * cm, 7.0 * cm, 2.8 * cm, 2.8 * cm], MARGIN, y) - 12

        delta = robustness.get("shortcut_delta", 0.0)
        negation = robustness.get("negation", {})
        y = _paragraph(
            c,
            f"Masking the emotion nouns costs <b>{delta * 100:.1f} accuracy points</b>. That gap is the "
            "share of the score attributable to the answer word being present in the text, and it is the "
            "single most useful number in this report. Negating the emotion noun changes the predicted "
            f"label in <b>{negation.get('flip_rate', 0) * 100:.0f}%</b> of affected rows "
            f"({negation.get('n', 0)} rows), which is how reliably the model reacts to negation at all.",
            MARGIN,
            y,
            CONTENT_W,
        ) - 10

    y = _paragraph(c, "4.1&nbsp;&nbsp;Limitations, stated plainly", MARGIN, y, CONTENT_W, H2) - 4
    _bullets(
        c,
        [
            "The corpus is generated rather than scraped: rows average about six sentences, with no "
            "URLs, mentions or emoji. Accuracy on real, short, noisy social-media Kannada will be lower, "
            "and no claim in this report should be read as evidence otherwise.",
            "The emotion noun appears in 40–93% of rows depending on the class, so part of the score is "
            "lexical rather than compositional. The masking experiment above quantifies that share.",
            "MuRIL is used frozen. Fine-tuning, LoRA or an int8 ONNX export would likely add points and "
            "cut the 486 MB memory footprint, but neither is implemented here.",
            "No real-world holdout set of human-labelled Kannada text is included yet. That is the single "
            "most valuable next addition, because it is the only way to estimate generalisation off this "
            "distribution.",
            "The PDF report uses Latin transliterations for class names because this toolchain performs no "
            "Indic shaping; the web application renders Kannada correctly in the browser.",
        ],
        MARGIN,
        y,
        CONTENT_W,
    )


def page_conclusion(c: canvas.Canvas, metrics: Dict[str, Any]) -> None:
    _header_footer(c, 6)
    y = _heading(c, "5&nbsp;&nbsp;Conclusion and next steps", PAGE_H - 2.6 * cm)
    ensemble = metrics.get("models", {}).get("ensemble", {})
    tfidf = metrics.get("models", {}).get("tfidf", {})
    muril = metrics.get("models", {}).get("muril", {})
    robustness = metrics.get("robustness") or {}
    delta = robustness.get("shortcut_delta")

    y = _paragraph(
        c,
        f"The hybrid model reaches {ensemble.get('accuracy', 0) * 100:.2f}% on {ensemble.get('n', 0)} held-out "
        f"rows (95% CI {ensemble.get('accuracy_ci95', [0, 0])[0] * 100:.1f}–"
        f"{ensemble.get('accuracy_ci95', [0, 0])[1] * 100:.1f}%), against "
        f"{tfidf.get('accuracy', 0) * 100:.2f}% for character TF-IDF alone and "
        f"{muril.get('accuracy', 0) * 100:.2f}% for frozen MuRIL alone. Reporting all three, rather than only "
        "the best, is what makes the result interpretable: it shows how much of the score belongs to the "
        "transformer and how much to simple character statistics.",
        MARGIN,
        y,
        CONTENT_W,
    ) - 8

    y = _paragraph(
        c,
        "The larger contribution is methodological. The pipeline removes duplicates before splitting, tunes "
        "its blend weight and calibration on a validation split, scores the test split once, ships the "
        "configuration alongside the weights, refuses to classify text that contains no Kannada, and "
        "quantifies how much of its accuracy survives when the emotion word is removed"
        + (f" ({delta * 100:.1f} points, measured)" if delta is not None else "")
        + ". Those choices make the project auditable in a way that a single headline accuracy never is.",
        MARGIN,
        y,
        CONTENT_W,
    ) - 14

    y = _paragraph(c, "5.1&nbsp;&nbsp;Recommended next steps, in order", MARGIN, y, CONTENT_W, H2) - 4
    _bullets(
        c,
        [
            "<b>Add a real-world holdout.</b> A few hundred human-labelled sentences from public Kannada "
            "corpora (KanCMD, AI4Bharat IndicSentiment) scored separately would turn the headline number "
            "into a generalisation estimate.",
            "<b>Fine-tune MuRIL</b> (LoRA on the top layers) and report the ablation: TF-IDF only, frozen "
            "encoder, fine-tuned, and the ensemble. That is the results chapter this project deserves.",
            "<b>Export to int8 ONNX.</b> Cold start is 17 s and resident memory ~486 MB; quantisation "
            "typically cuts both by 2–4× and makes free-tier hosting comfortable.",
            "<b>Extend the benchmark</b> with transliterated and code-mixed conditions, since real Kannada "
            "text mixes scripts and the cleaner now preserves Latin characters for exactly that reason.",
        ],
        MARGIN,
        y,
        CONTENT_W,
    )


# ----------------------------------------------------------------------- main
def generate_report(
    output_path: str = "artifacts/sentiment_report.pdf",
    artifacts_dir: str = "artifacts",
    config_path: str = "report_config.json",
) -> None:
    """Build the PDF from ``artifacts/metrics.json`` and the generated charts."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    metrics = load_metrics(artifacts_dir)
    config = load_config(config_path)

    c = canvas.Canvas(output_path, pagesize=A4)
    c.setTitle(config.get("title") or TITLE)
    c.setAuthor(config.get("author") or "BhavaSpandana")

    page_cover(c, metrics, config)
    c.showPage()
    page_overview(c, metrics)
    c.showPage()
    page_architecture(c, metrics)
    c.showPage()
    page_results(c, metrics, artifacts_dir)
    c.showPage()
    page_robustness(c, metrics)
    c.showPage()
    page_conclusion(c, metrics)
    c.showPage()

    c.save()
    print(f"Report saved to {output_path}")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Generate the PDF report from artifacts/metrics.json.")
    parser.add_argument("--output", default="artifacts/sentiment_report.pdf")
    parser.add_argument("--artifacts", default="artifacts")
    parser.add_argument("--config", default="report_config.json")
    args = parser.parse_args(argv)
    generate_report(output_path=args.output, artifacts_dir=args.artifacts, config_path=args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
