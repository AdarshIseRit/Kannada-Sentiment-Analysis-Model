# Contributing

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
```

## Before opening a pull request

```bash
ruff check .
pytest
```

Both run in CI. The test suite stubs out MuRIL, so it needs no model download.

## Ground rules that keep the numbers honest

These are not style preferences; each exists because the corresponding mistake was
found in this repository's history.

1. **One cleaner.** Text normalisation lives in `agents/text_utils.py`. Training
   and inference must never define their own regex.
2. **Never tune on test.** The ensemble weight and the calibration temperature are
   fitted on the validation split. The test split is scored once, in
   `OrchestratorAgent.run_training_pipeline`.
3. **Never hardcode a metric.** The README, the dashboard and the PDF all read
   `artifacts/metrics.json`. If a number is wrong there, retrain — do not edit
   the prose.
4. **Report the shortcut.** Any change in accuracy should be accompanied by
   `python scripts/robustness_eval.py`, so we know how much comes from the label
   word.
5. **Do not classify non-Kannada text.** `clean()` returning `""` means "do not
   guess"; prediction results must carry `sentiment=None` and a `status`.
6. **Every model change updates `models/metadata.json`** (checkpoint,
   `max_length`, pooling, weight, temperature, class order). Inference reads it.

## Adding a new model

Add it as a head that produces a probability matrix aligned to
`label_encoder.classes_`, register its metrics in `EvaluationAgent.evaluate`, and
report it in the leaderboard. A model that is not in the leaderboard is not part
of the project.
