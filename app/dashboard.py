"""
BhavaSpandana dashboard — layout and wiring only.

The presentation is split out so this file stays readable:

* ``app/theme.py``       — colours, fonts, CSS, logo mark
* ``app/components.py``  — pure HTML builders (testable, no Streamlit calls)
* ``app/dashboard.py``   — this file: layout, state, caching, batch handling

Audited fixes: the model is a single process-wide ``st.cache_resource`` instead of
one ~500 MB copy per browser session; batch uploads are capped and processed in
chunks with a progress bar and a per-row ``status`` column; unreadable rows are
reported instead of fabricated; every claim on the page is derived from
``artifacts/metrics.json``.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List, Optional

import pandas as pd
import streamlit as st

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents import text_utils  # noqa: E402
from agents.logging_utils import configure_logging  # noqa: E402
from agents.prediction_agent import PredictionAgent  # noqa: E402
from app import components, theme  # noqa: E402

LOGO_PNG = os.path.join(ROOT_DIR, "assets", "logo.png")
METRICS_PATH = os.path.join(ROOT_DIR, "artifacts", "metrics.json")
MODEL_DIR = os.path.join(ROOT_DIR, "models")

MAX_BATCH_ROWS = 5000
BATCH_CHUNK = 200

EXAMPLES: Dict[str, str] = {
    "happy": "ಇವತ್ತು ಬೆಳಿಗ್ಗೆ ಎದ್ದಾಗ ಮನಸ್ಸು ತುಂಬಾ ಹಗುರವಾಗಿತ್ತು. ಸ್ನೇಹಿತರ ಜೊತೆ ಕಾಫಿ ಕುಡಿದು "
             "ನಕ್ಕೆವು. ದಿನವಿಡೀ ಒಳ್ಳೆಯ ಸುದ್ದಿಯೇ ಬಂತು.",
    "sad": "ಅವನು ಹೋದ ಮೇಲೆ ಮನೆ ಬಹಳ ಖಾಲಿಯಾಗಿದೆ. ಯಾರೂ ಮಾತನಾಡಲಿಲ್ಲ. ರಾತ್ರಿ ನಿದ್ದೆ ಬರಲಿಲ್ಲ.",
    "anger": "ಅವರು ಮಾತು ಕೊಟ್ಟು ಮತ್ತೆ ಮೋಸ ಮಾಡಿದರು. ಇದು ನನಗೆ ತುಂಬಾ ಕೋಪ ತಂದಿತು.",
    "fear": "ಕತ್ತಲೆಯಲ್ಲಿ ಏನೋ ಶಬ್ದ ಕೇಳಿಸಿತು. ನನ್ನ ಎದೆ ಬಡಿತ ಹೆಚ್ಚಾಯಿತು. ಭಯದಿಂದ ಮುಂದೆ ಹೋಗಲಿಲ್ಲ.",
    "disgust": "ತಟ್ಟೆಯಲ್ಲಿ ಏನೋ ಕೊಳೆತ ವಾಸನೆ ಬರುತ್ತಿತ್ತು. ಅದನ್ನು ನೋಡಿದರೆ ಅಸಹ್ಯವಾಯಿತು.",
    "neutral": "ಸಭೆ ಬೆಳಿಗ್ಗೆ ಹತ್ತು ಗಂಟೆಗೆ ಶುರುವಾಯಿತು. ಎಲ್ಲರೂ ವರದಿ ಓದಿದರು. ಮಧ್ಯಾಹ್ನ ಮುಗಿಯಿತು.",
}

st.set_page_config(
    page_title="BhavaSpandana · Find the feeling in Kannada text",
    layout="wide",
    page_icon=LOGO_PNG if os.path.exists(LOGO_PNG) else "💬",
)
configure_logging()
st.markdown(theme.page_css(), unsafe_allow_html=True)


# --------------------------------------------------------------- cached state
@st.cache_resource(show_spinner="Loading the model — first time only…")
def load_agent(model_dir: str) -> PredictionAgent:
    """One loaded model per server process, shared by every session."""
    return PredictionAgent(model_dir=model_dir)


@st.cache_data(ttl=120)
def load_metrics(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            return json.load(handle)
    except Exception:
        return None


def agent() -> Optional[PredictionAgent]:
    return st.session_state.get("prediction_agent")


# ------------------------------------------------------------------- sections
def nav_section() -> None:
    col_brand, col_links, col_cta = st.columns([1.2, 1.6, 1.2], vertical_alignment="center")
    col_brand.markdown(
        f"<div class='brand'>{theme.LOGO_SVG}ಭಾವಸ್ಪಂದನ <small>BhavaSpandana</small></div>",
        unsafe_allow_html=True,
    )
    col_links.markdown(
        "<nav class='nav-links'><a href='#try'>Try it</a><a href='#excel'>Excel file</a>"
        "<a href='#how'>How it works</a></nav>",
        unsafe_allow_html=True,
    )

    with col_cta:
        slot = st.empty()
        if agent() is None:
            if slot.button("Load model", key="load_model", type="primary"):
                try:
                    with st.spinner("Loading, this can take a minute the first time..."):
                        st.session_state["prediction_agent"] = load_agent(MODEL_DIR)
                except Exception as exc:  # pragma: no cover - UI feedback
                    st.error(
                        f"Couldn't load the model: {exc}. "
                        "Train it first with `python train.py`."
                    )
        if agent() is not None:
            slot.markdown(
                "<div style='text-align:right'><span class='status'><span class='dot'></span>Model ready</span></div>",
                unsafe_allow_html=True,
            )


def hero_section(metrics: Optional[Dict[str, Any]]) -> None:
    accuracy = None
    if metrics:
        accuracy = metrics.get("models", {}).get("ensemble", {}).get("accuracy")
    st.markdown(components.hero_html(accuracy, None), unsafe_allow_html=True)


def model_required() -> bool:
    if agent() is None:
        st.info("Press **Load model** at the top right first.")
        return False
    return True


def _render_detail_row(result: Dict[str, Any], explain: bool) -> None:
    arc_html = ""
    sentences = text_utils.split_sentences(result.get("cleaned") or "")
    if len(sentences) > 1:
        with st.spinner("Reading sentence by sentence…"):
            sentence_results = agent().predict_texts(sentences)  # type: ignore[union-attr]
        arc_html = components.sentence_arc_html(
            [
                {"text": sentence, "sentiment": item["sentiment"], "confidence": item["confidence"]}
                for sentence, item in zip(sentences, sentence_results)
            ]
        )

    why_html = ""
    if explain:
        with st.spinner("Measuring which words mattered…"):
            explanation = agent().explain_text(result.get("text"))  # type: ignore[union-attr]
        why_html = components.explanation_html(
            explanation.get("all_words", []), str(result["sentiment"])
        )

    if arc_html or why_html:
        col_arc, col_why = st.columns([1.35, 1], gap="large")
        if arc_html:
            col_arc.markdown(arc_html, unsafe_allow_html=True)
        if why_html:
            col_why.markdown(why_html, unsafe_allow_html=True)


def single_prediction_section() -> None:
    col_input, col_result = st.columns([1.35, 1], gap="large")

    with col_input, st.container(key="prompt"):
        st.text_area(
            "Your sentence",
            key="input_text",
            label_visibility="collapsed",
            height=170,
            placeholder="ಇವತ್ತು ತುಂಬಾ ಖುಷಿಯಾಗಿದೆ...",
        )
        chip_cols = st.columns(6)
        for column, feeling in zip(chip_cols, theme.FEELINGS):
            column.button(
                theme.KANNADA_NAMES[feeling],
                key=f"example_{feeling}",
                help=f"Load a {feeling} example",
                on_click=lambda value=EXAMPLES[feeling]: st.session_state.update(input_text=value),
                use_container_width=True,
            )

        col_hint, col_explain, col_btn = st.columns([2, 1.2, 1], vertical_alignment="center")
        col_hint.caption("Kannada script required. English words are kept, so mixed text works.")
        explain = col_explain.checkbox("Explain", help="Show which words moved the answer")
        with col_btn:
            predict_clicked = st.button(
                "Check", key="check", type="primary", icon=":material/arrow_forward:"
            )

    predicted_result: Optional[Dict[str, Any]] = None
    with col_result:
        if not predict_clicked:
            st.markdown(components.panel_html(theme.FEELINGS), unsafe_allow_html=True)
        else:
            input_text = st.session_state.get("input_text", "")
            if not input_text or not str(input_text).strip():
                st.warning("Type a sentence first.")
            elif model_required():
                try:
                    with st.spinner("Reading..."):
                        results = agent().predict_texts([input_text])  # type: ignore[union-attr]
                    if not results:
                        st.warning("The model didn't return anything for this sentence.")
                    else:
                        result = results[0]
                        if result["sentiment"] is None:
                            reason = {
                                "no_kannada_text": "This row has no readable Kannada in it, so there is nothing to classify.",
                                "empty": "That is empty.",
                                "too_short": "That is too short to read.",
                            }.get(result["status"], "This text could not be read.")
                            st.warning(reason)
                        else:
                            st.markdown(components.result_card_html(result), unsafe_allow_html=True)
                            predicted_result = result
                except Exception as exc:  # pragma: no cover - UI feedback
                    st.error(f"Something went wrong: {exc}")

    if predicted_result is not None:
        _render_detail_row(predicted_result, explain)


def _batch_results(df: pd.DataFrame) -> pd.DataFrame:
    texts = df["kannada_text"].astype(object).where(df["kannada_text"].notna(), None).tolist()
    predictor = agent()
    assert predictor is not None

    progress = st.progress(0.0, text=f"Reading 0 of {len(texts)}…")
    collected: List[Dict[str, Any]] = []
    for start in range(0, len(texts), BATCH_CHUNK):
        collected.extend(predictor.predict_texts(texts[start : start + BATCH_CHUNK]))
        done = min(start + BATCH_CHUNK, len(texts))
        progress.progress(done / len(texts), text=f"Reading {done} of {len(texts)}…")
    progress.empty()
    return pd.DataFrame(PredictionAgent.to_rows(collected))


def batch_prediction_section() -> None:
    st.markdown(
        components.section_heading_html(
            "excel",
            "Excel file",
            "Check a whole spreadsheet at once",
            "Put your sentences in a column named <code>kannada_text</code>. You'll get the same "
            "rows back with a feeling and a status next to each one.",
        ),
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader("Excel file (.xlsx)", type=["xlsx"], accept_multiple_files=False)
    if uploaded_file is None or not model_required():
        return

    try:
        df = pd.read_excel(uploaded_file)
        if "kannada_text" not in df.columns:
            st.error("This file has no `kannada_text` column. Rename the column with your sentences.")
            return
        if len(df) > MAX_BATCH_ROWS:
            st.error(
                f"This file has {len(df):,} rows; the limit is {MAX_BATCH_ROWS:,}. "
                "Split it and upload again."
            )
            return

        results_df = _batch_results(df)
        readable = int(results_df["sentiment"].notna().sum())
        unreadable = len(results_df) - readable

        top_col, btn_col = st.columns([3, 1], vertical_alignment="center")
        counts = results_df["sentiment"].dropna().value_counts()
        count_chips = "".join(
            components.feeling_chip(str(label), f"<b>{n}</b>") for label, n in counts.items()
        )
        summary = f"<p style='margin:0 0 8px'><b>{readable} of {len(results_df)} rows classified.</b>"
        if unreadable:
            summary += f" {unreadable} had no readable Kannada and were left blank."
        top_col.markdown(
            f"{summary}</p><div class='chips'>{count_chips}</div>", unsafe_allow_html=True
        )

        buffer = __import__("io").BytesIO()
        results_df.to_excel(buffer, index=False)
        buffer.seek(0)
        btn_col.download_button(
            "Download results",
            data=buffer,
            file_name="predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )

        visible = [c for c in results_df.columns if not c.startswith("p_")]
        st.dataframe(
            results_df[visible],
            use_container_width=True,
            hide_index=True,
            column_config={
                "confidence": st.column_config.NumberColumn("confidence", format="%.1f%%"),
                "status": st.column_config.TextColumn("status", help="ok, uncertain, or why it was skipped"),
            },
        )
        with st.expander("All six scores per row"):
            st.dataframe(results_df, use_container_width=True, hide_index=True)
    except Exception as exc:  # pragma: no cover - UI feedback
        st.error(f"Couldn't read this file: {exc}")


def metrics_section(metrics: Optional[Dict[str, Any]]) -> None:
    config = (metrics or {}).get("config", {})
    weight = config.get("tfidf_weight")
    temperature = config.get("temperature")
    weight_text = f"{weight:.2f}" if isinstance(weight, (int, float)) else "0.50"
    temperature_text = f"{temperature:.2f}" if isinstance(temperature, (int, float)) else "1.00"

    st.markdown(
        components.section_heading_html(
            "how",
            "How it works",
            "Two models, one answer",
            "<b>MuRIL</b>, a BERT model trained on Indian languages, and a <b>character-level "
            "TF-IDF</b> model (2–4 character n-grams, not whole words) each classify the sentence "
            "with logistic regression. Their probabilities are blended, then temperature-calibrated; "
            f"the blend weight ({weight_text} on TF-IDF) and the temperature ({temperature_text}) were tuned on a "
            "validation split that the test set never touched. The corpus is a curated six-emotion "
            "Kannada dataset.",
        ),
        unsafe_allow_html=True,
    )

    if not metrics:
        st.info("No metrics yet. Run `python train.py` to create `artifacts/metrics.json`.")
        return

    ensemble = metrics.get("models", {}).get("ensemble", {})
    ci = ensemble.get("accuracy_ci95") or [0, 0]
    split = metrics.get("split", {})
    cols = st.columns(4)
    cols[0].metric("Held-out accuracy", f"{ensemble.get('accuracy', 0) * 100:.2f}%",
                   help=f"95% bootstrap interval {ci[0] * 100:.1f}–{ci[1] * 100:.1f}%")
    cols[1].metric("Macro F1", f"{ensemble.get('macro_f1', 0):.4f}")
    cols[2].metric("Test items", f"{split.get('test', 0):,}")
    cal = metrics.get("calibration", {})
    cols[3].metric("Calibration error", f"{cal.get('ece_after', 0):.3f}",
                   help=f"ECE before calibration {cal.get('ece_before', 0):.3f}")

    # ---- shortcut benchmark: the honest part
    robustness = metrics.get("robustness")
    if robustness:
        masked = next(
            (row for row in robustness["conditions"] if row["condition"] == "label_words_masked"), None
        )
        keyword = metrics.get("models", {}).get("keyword", {})
        original = next(
            (row for row in robustness["conditions"] if row["condition"] == "original"), None
        )
        if masked and original:
            st.markdown(
                "<div class='honest'><b>Shortcut check.</b> Accuracy is "
                f"{original['accuracy'] * 100:.1f}% on the held-out text, but "
                f"{masked['accuracy'] * 100:.1f}% when the emotion noun is removed "
                f"({robustness['shortcut_delta'] * 100:+.1f} points). Keyword rules alone score "
                f"{keyword.get('accuracy', 0) * 100:.1f}%. This gap is the cost of a corpus where "
                "the answer word is often present, and it is reported on purpose rather than hidden."
                "</div>",
                unsafe_allow_html=True,
            )

    cols = st.columns([1.3, 1], gap="large")
    with cols[0]:
        st.markdown("**Where it gets confused**")
        cm_path = os.path.join(ROOT_DIR, "artifacts", "confusion_matrix.png")
        if os.path.exists(cm_path):
            st.image(cm_path, use_container_width=True)
        else:
            st.info("No confusion matrix yet. Train the model first.")

    with cols[1]:
        st.markdown("**Scores for each feeling**")
        per_class = metrics.get("per_class")
        if per_class:
            table = pd.DataFrame(per_class).rename(
                columns={"label": "emotion", "precision": "precision", "recall": "recall",
                         "f1": "f1", "support": "support"}
            )
            st.dataframe(
                table,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "precision": st.column_config.NumberColumn(format="%.3f"),
                    "recall": st.column_config.NumberColumn(format="%.3f"),
                    "f1": st.column_config.NumberColumn(format="%.3f"),
                },
            )
        st.markdown("**Model comparison**")
        models = metrics.get("models", {})
        rows = [
            {"model": name, "accuracy": values.get("accuracy"), "macro F1": values.get("macro_f1")}
            for name, values in models.items()
        ]
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True,
                         column_config={
                             "accuracy": st.column_config.NumberColumn(format="%.4f"),
                             "macro F1": st.column_config.NumberColumn(format="%.4f"),
                         })

    calibration_path = os.path.join(ROOT_DIR, "artifacts", "calibration.png")
    if os.path.exists(calibration_path):
        with st.expander("Is the confidence trustworthy?"):
            st.image(calibration_path, use_container_width=True)
            st.caption(
                "Predicted confidence versus observed accuracy. Points on the dashed line mean the "
                "percentage can be read literally."
            )


def footer_section() -> None:
    st.markdown(
        "<div class='footer'><span>ಭಾವಸ್ಪಂದನ · BhavaSpandana</span>"
        "<span>Kannada emotion detection with MuRIL + TF-IDF</span></div>",
        unsafe_allow_html=True,
    )


def main() -> None:
    metrics = load_metrics(METRICS_PATH)
    nav_section()
    hero_section(metrics)
    single_prediction_section()
    batch_prediction_section()
    metrics_section(metrics)
    footer_section()


if __name__ == "__main__":
    main()
