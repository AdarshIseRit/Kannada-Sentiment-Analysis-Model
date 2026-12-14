"""Training entry point.

Fixes: failures now exit non-zero (previously every exception was swallowed and
the process returned 0, so CI and cron jobs believed training succeeded), the
dataset path resolves relative to this file, and paths/seed are configurable.
"""

from __future__ import annotations

import argparse
import os
import sys
import traceback

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from agents.logging_utils import configure_logging  # noqa: E402
from agents.orchestrator_agent import OrchestratorAgent, set_seed  # noqa: E402

BANNER = r"""
============================================================
   BHAVASPANDANA - KANNADA EMOTION MODEL - TRAINING
============================================================
"""


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the BhavaSpandana Kannada emotion model.")
    parser.add_argument("--data", default=os.path.join(ROOT_DIR, "dataset.xlsx"),
                        help="dataset file (.xlsx, .csv or .jsonl)")
    parser.add_argument("--model-dir", default=os.path.join(ROOT_DIR, "models"))
    parser.add_argument("--output-dir", default=os.path.join(ROOT_DIR, "artifacts"))
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--val-size", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--muril-model", default="google/muril-base-cased")
    parser.add_argument("--max-length", type=int, default=128)
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    configure_logging()
    print(BANNER)
    print(f"dataset    : {args.data}")
    print(f"models     : {args.model_dir}")
    print(f"artifacts  : {args.output_dir}")
    print()

    set_seed(args.seed)
    try:
        orchestrator = OrchestratorAgent(
            data_path=args.data,
            model_dir=args.model_dir,
            output_dir=args.output_dir,
            test_size=args.test_size,
            val_size=args.val_size,
            random_state=args.seed,
            max_length=args.max_length,
            muril_model=args.muril_model,
        )
        metrics = orchestrator.run_training_pipeline()
    except FileNotFoundError as exc:
        print(f"[ERROR] Dataset or model file not found: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        print(f"[ERROR] Training pipeline failed: {exc}", file=sys.stderr)
        traceback.print_exc()
        return 1

    ensemble = metrics["models"]["ensemble"]
    print(
        f"""
============================================================
                    TRAINING SUMMARY
------------------------------------------------------------
 Held-out accuracy      : {ensemble['accuracy']:.4f}
 Macro F1 (held-out)    : {ensemble['macro_f1']:.4f}
 Accuracy 95% CI        : {ensemble['accuracy_ci95'][0]:.3f} - {ensemble['accuracy_ci95'][1]:.3f}
 TF-IDF weight (val)    : {metrics['config']['tfidf_weight']}
 Temperature (val)      : {metrics['config']['temperature']}
 Test items             : {metrics['split']['test']}

 Artifacts: artifacts/metrics.json, leaderboard.md, confusion_matrix.png
 Next step: streamlit run app/dashboard.py
============================================================
"""
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
