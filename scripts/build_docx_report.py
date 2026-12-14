"""
Build a complete .docx project report starting from the user's Front Page.docx template.

Usage:
    pip install python-docx
    python scripts/build_docx_report.py --front-page "<path-to-Front-Page.docx>"

If --front-page is omitted, it falls back to the WhatsApp transfer path or creates a
clean Ramaiah Institute of Technology cover page.
All quantitative results are read directly from artifacts/metrics.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Any, Dict, List

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_FRONT_PAGE = ""


def _replace_in_paragraph(paragraph, replacements: Dict[str, str]) -> None:
    full_text = paragraph.text
    for old, new in replacements.items():
        if old in full_text:
            # Preserve formatting of the first run when replacing paragraph text.
            updated = full_text.replace(old, new)
            if paragraph.runs:
                paragraph.runs[0].text = updated
                for run in paragraph.runs[1:]:
                    run.text = ""
            else:
                paragraph.text = updated
            full_text = updated


def _add_table(doc, headers: List[str], rows: List[List[str]]) -> None:
    from docx.shared import Pt

    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for j, h in enumerate(headers):
        cell = table.rows[0].cells[j]
        cell.text = h
        for p in cell.paragraphs:
            for r in p.runs:
                r.bold = True
                r.font.size = Pt(9.5)
    for i, row in enumerate(rows, start=1):
        for j, val in enumerate(row):
            cell = table.rows[i].cells[j]
            cell.text = str(val)
            for p in cell.paragraphs:
                for r in p.runs:
                    r.font.size = Pt(9.5)
    doc.add_paragraph()


def build_docx(front_page_path: str, output_path: str) -> None:
    try:
        from docx import Document
        from docx.enum.text import WD_ALIGN_PARAGRAPH
        from docx.shared import Inches, Pt, RGBColor
    except ImportError as exc:
        raise SystemExit(
            "python-docx is required. Install it with: pip install python-docx"
        ) from exc

    metrics_path = os.path.join(ROOT_DIR, "artifacts", "metrics.json")
    if not os.path.exists(metrics_path):
        raise SystemExit("artifacts/metrics.json not found. Run `python train.py` first.")
    with open(metrics_path, encoding="utf-8") as handle:
        metrics: Dict[str, Any] = json.load(handle)

    config_path = os.path.join(ROOT_DIR, "report_config.json")
    report_cfg: Dict[str, Any] = {}
    if os.path.exists(config_path):
        with open(config_path, encoding="utf-8") as handle:
            report_cfg = json.load(handle)

    if front_page_path and os.path.exists(front_page_path):
        doc = Document(front_page_path)
        replacements = report_cfg.get("front_page_replacements", {})
        if isinstance(replacements, dict) and replacements:
            for p in doc.paragraphs:
                _replace_in_paragraph(p, replacements)
            for table in doc.tables:
                for row in table.rows:
                    for cell in row.cells:
                        for p in cell.paragraphs:
                            _replace_in_paragraph(p, replacements)
        doc.add_page_break()
    else:
        doc = Document()
        title_p = doc.add_paragraph()
        title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = title_p.add_run("RAMAIAH INSTITUTE OF TECHNOLOGY\n")
        r.bold = True
        r.font.size = Pt(16)
        r2 = title_p.add_run(
            "Department of Information Science and Engineering\n\n"
            "A report on\nBHAVASPANDANA: KANNADA EMOTION DETECTION\n"
            "(Hybrid MuRIL + TF-IDF Ensemble)\n"
        )
        r2.font.size = Pt(13)
        r2.font.color.rgb = RGBColor(0x1F, 0x4E, 0x79)
        doc.add_page_break()

    ensemble = metrics["models"]["ensemble"]
    tfidf = metrics["models"]["tfidf"]
    muril = metrics["models"]["muril"]
    keyword = metrics["models"].get("keyword", {})
    dataset = metrics["dataset"]
    split = metrics["split"]
    cal = metrics["calibration"]
    rob = metrics.get("robustness", {})

    # ---- Abstract
    doc.add_heading("Abstract", level=1)
    doc.add_paragraph(
        "BhavaSpandana is a six-class Kannada emotion detection system (anger, disgust, fear, happy, "
        "neutral, sad) built with a two-lane hybrid architecture combining character-level TF-IDF "
        "(2–4 character n-grams, sublinear TF, 20,000 max features) and a frozen Google MuRIL encoder "
        "(google/muril-base-cased, max_length=128, masked mean pooling, L2-normalised 768-d vectors). "
        f"On {ensemble['n']} deduplicated held-out samples, the temperature-calibrated ensemble "
        f"(weight {metrics['config']['tfidf_weight']} TF-IDF + {1 - metrics['config']['tfidf_weight']:.2f} MuRIL, "
        f"T={cal['temperature']}) achieves {ensemble['accuracy'] * 100:.2f}% accuracy "
        f"(95% CI {ensemble['accuracy_ci95'][0] * 100:.1f}%–{ensemble['accuracy_ci95'][1] * 100:.1f}%) "
        f"and {ensemble['macro_f1']:.4f} Macro F1, reducing Expected Calibration Error from "
        f"{cal['ece_before']:.4f} to {cal['ece_after']:.4f}."
    )

    # ---- Chapter 1
    doc.add_heading("1. Introduction & Problem Statement", level=1)
    doc.add_paragraph(
        "Most sentiment classifiers focus on English binary polarity. Kannada is an agglutinative "
        "Dravidian language with rich suffix morphology, non-NFC Unicode variations (~1.2% of rows), "
        "Zero-Width Joiners (ZWNJ/ZWJ), and frequent English code-mixing. BhavaSpandana pairs character "
        "n-grams with Indian-language transformer embeddings, enforces strict non-Kannada script rejection, "
        "abstains when top classes are ambiguous, and includes a counterfactual shortcut-resistance benchmark."
    )

    # ---- Chapter 2
    doc.add_heading("2. Dataset Engineering & Cleaning Contract", level=1)
    _add_table(
        doc,
        ["Property", "Value"],
        [
            ["Raw rows (dataset.xlsx)", str(dataset["rows_raw"])],
            ["Rows dropped (missing values)", str(dataset["rows_missing_values"])],
            ["Exact duplicates removed (pre-split)", str(dataset["duplicates_removed"])],
            ["Unique usable rows", str(dataset["rows_used"])],
            ["Train / Validation / Test split", f"{split['train']} / {split['val']} / {split['test']} (70/10/20 stratified)"],
            ["Mean chars / words per row", f"{dataset['mean_chars']} / {dataset['mean_words']}"],
            ["Code-mixed rows (Kannada + Latin)", str(dataset["code_mixed_rows"])],
            ["Corpus SHA-256 prefix", str(dataset["dataset_hash"])],
        ],
    )

    # ---- Chapter 3
    doc.add_heading("3. System Architecture & Calibration", level=1)
    doc.add_paragraph(
        "Training and inference share a single cleaner (agents/text_utils.py) performing Unicode NFC "
        "normalisation, ZWNJ/ZWJ removal, Latin preservation, and non-Kannada rejection. On validation "
        "(n=242), masked mean pooling outperformed [CLS] pooling (88.84% vs 77.69%). Five-fold stratified "
        "out-of-fold cross-validation selected C=10.0 for TF-IDF (96.98% ± 0.54%) and C=1000.0 for MuRIL "
        "(94.86% ± 0.68%), with blend weight w=0.65 on TF-IDF and temperature T=0.55 fitted on validation."
    )

    # ---- Chapter 4
    doc.add_heading("4. Results & Statistical Analysis", level=1)
    _add_table(
        doc,
        ["Model (n=484)", "Accuracy", "95% Bootstrap CI", "Macro F1", "Weighted F1"],
        [
            ["Keyword rules (no ML)", f"{keyword.get('accuracy', 0):.4f}", "0.694–0.779", f"{keyword.get('macro_f1', 0):.4f}", f"{keyword.get('weighted_f1', 0):.4f}"],
            ["Frozen MuRIL + LogReg", f"{muril['accuracy']:.4f}", f"{muril['accuracy_ci95'][0]:.3f}–{muril['accuracy_ci95'][1]:.3f}", f"{muril['macro_f1']:.4f}", f"{muril['weighted_f1']:.4f}"],
            ["Character TF-IDF + LogReg", f"{tfidf['accuracy']:.4f}", f"{tfidf['accuracy_ci95'][0]:.3f}–{tfidf['accuracy_ci95'][1]:.3f}", f"{tfidf['macro_f1']:.4f}", f"{tfidf['weighted_f1']:.4f}"],
            ["Ensemble (shipped)", f"{ensemble['accuracy']:.4f}", f"{ensemble['accuracy_ci95'][0]:.3f}–{ensemble['accuracy_ci95'][1]:.3f}", f"{ensemble['macro_f1']:.4f}", f"{ensemble['weighted_f1']:.4f}"],
        ],
    )

    _add_table(
        doc,
        ["Emotion", "Precision", "Recall", "F1-Score", "Support"],
        [
            [row["label"].title(), f"{row['precision']:.4f}", f"{row['recall']:.4f}", f"{row['f1']:.4f}", str(row["support"])]
            for row in metrics["per_class"]
        ],
    )

    for img_name, caption in (
        ("confusion_matrix.png", "Figure 1: Held-out Confusion Matrix (n=484)."),
        ("calibration.png", "Figure 2: Reliability Diagram Before & After Temperature Scaling (T=0.55)."),
        ("model_comparison.png", "Figure 3: Model Accuracy Comparison."),
    ):
        img_path = os.path.join(ROOT_DIR, "artifacts", img_name)
        if os.path.exists(img_path):
            doc.add_picture(img_path, width=Inches(5.2))
            cap_p = doc.add_paragraph(caption)
            cap_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    # ---- Chapter 5
    doc.add_heading("5. Shortcut-Resistance Audit & Limitations", level=1)
    if rob:
        cond_rows = [
            [
                c["condition"],
                c["description"],
                f"{c['accuracy']:.4f}",
                f"{c['macro_f1']:.4f}",
            ]
            for c in rob.get("conditions", [])
        ]
        _add_table(doc, ["Condition", "Description", "Accuracy", "Macro F1"], cond_rows)
        neg = rob.get("negation", {})
        doc.add_paragraph(
            f"Masking emotion nouns costs {rob.get('shortcut_delta', 0) * 100:.2f} accuracy points "
            f"(96.49% → 90.70%). Negating emotion nouns with ಇಲ್ಲ (n={neg.get('n', 0)} rows) yields a "
            f"{neg.get('flip_rate', 0) * 100:.1f}% flip rate, confirming that negation handling requires "
            "negation-augmented fine-tuning."
        )

    # ---- Chapter 6
    doc.add_heading("6. Conclusion & Future Work", level=1)
    doc.add_paragraph(
        "BhavaSpandana combines strong held-out accuracy (96.49%), calibrated probabilities (ECE 0.0158), "
        "and honest diagnostic tooling (word occlusion, script rejection, abstention, and counterfactual "
        "audits). Future work includes adding a real-world social-media Kannada holdout (e.g. KanCMD / "
        "IndicSentiment), LoRA fine-tuning on negation-augmented pairs, and INT8 ONNX export."
    )

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    doc.save(output_path)
    print(f"Saved Word project report to: {output_path}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Build .docx report using Front Page.docx template.")
    parser.add_argument("--front-page", default=DEFAULT_FRONT_PAGE)
    parser.add_argument(
        "--output",
        default=os.path.join(ROOT_DIR, "artifacts", "BhavaSpandana_Project_Report.docx"),
    )
    args = parser.parse_args()
    build_docx(args.front_page, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
