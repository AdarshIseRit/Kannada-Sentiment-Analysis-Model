"""Command-line inference.

Usage:
    python predict.py "ನಾನು ತುಂಬಾ ಸಂತೋಷವಾಗಿದ್ದೇನೆ"
    python predict.py --file texts.csv --column kannada_text --json
    python predict.py --examples
    python predict.py "ಇದು ಒಳ್ಳೆಯದಲ್ಲ" --explain

The old version hardcoded six sentences and accepted no arguments, so it could
not be used or scripted. It also crashed on empty output because
``sentiment`` may now legitimately be ``None``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents.logging_utils import configure_logging  # noqa: E402
from agents.prediction_agent import PredictionAgent  # noqa: E402

EXAMPLES = [
    "ನಾನು ಇಂದು ತುಂಬಾ ಸಂತೋಷವಾಗಿದ್ದೇನೆ",
    "ನನಗೆ ತುಂಬಾ ದುಃಖವಾಗಿದೆ",
    "ಇದು ತುಂಬಾ ಕೋಪ ತರಿಸುತ್ತದೆ",
    "ಅದು ತುಂಬಾ ಭಯಂಕರವಾಗಿದೆ",
    "ಇದು ತುಂಬಾ ಅಸಹ್ಯವಾಗಿದೆ",
    "ಇಂದು ಹವಾಮಾನ ಸಾಮಾನ್ಯವಾಗಿದೆ",
]


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict the emotion in Kannada text.")
    parser.add_argument("text", nargs="*", help="one or more Kannada sentences")
    parser.add_argument("--file", help="CSV/Excel/JSONL file with a text column")
    parser.add_argument("--column", default="kannada_text", help="text column name in --file")
    parser.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    parser.add_argument("--json", action="store_true", help="emit JSON instead of a table")
    parser.add_argument("--explain", action="store_true", help="show per-word contributions (single text only)")
    parser.add_argument("--examples", action="store_true", help="run the six built-in example sentences")
    parser.add_argument("--out", help="write results to this CSV/Excel path")
    return parser.parse_args(argv)


def _read_texts(path: str, column: str) -> list[str]:
    import pandas as pd

    suffix = os.path.splitext(path)[1].lower()
    if suffix in (".xlsx", ".xlsm", ".xls"):
        df = pd.read_excel(path)
    elif suffix == ".jsonl":
        df = pd.read_json(path, lines=True)
    else:
        df = pd.read_csv(path)
    if column not in df.columns:
        raise SystemExit(f"[ERROR] column '{column}' not found; available: {list(df.columns)}")
    return df[column].astype(object).tolist()


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging()

    texts = list(args.text)
    if args.examples:
        texts = EXAMPLES
    if args.file:
        texts.extend(_read_texts(args.file, args.column))
    if not texts:
        print("[ERROR] Give some Kannada text, --examples, or --file.", file=sys.stderr)
        return 2

    try:
        agent = PredictionAgent(model_dir=args.model_dir)
    except Exception as exc:
        print(f"[ERROR] Could not load models: {exc}", file=sys.stderr)
        return 1

    if args.explain:
        if len(texts) != 1:
            print("[ERROR] --explain works with exactly one text.", file=sys.stderr)
            return 2
        output = agent.explain_text(texts[0])
        print(json.dumps(output, ensure_ascii=False, indent=2))
        return 0

    results = agent.predict_texts(texts)

    if args.out:
        import pandas as pd

        pd.DataFrame(PredictionAgent.to_rows(results)).to_csv(args.out, index=False, encoding="utf-8")
        print(f"Results written to {args.out}")

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
    else:
        for result in results:
            label = str(result["sentiment"]).upper() if result["sentiment"] else "-"
            note = "" if result["status"] == "ok" else f"  [{result['status']}]"
            print(f"{label:<9} {result['confidence']:5.1f}%  {result['cleaned'][:70]}{note}")

    return 0 if any(r["sentiment"] for r in results) else 3


if __name__ == "__main__":
    raise SystemExit(main())
