# Model card — BhavaSpandana Kannada emotion classifier

## Overview

| | |
| :--- | :--- |
| Task | Six-class emotion classification of Kannada text |
| Labels | `anger`, `disgust`, `fear`, `happy`, `neutral`, `sad` |
| Architecture | Frozen MuRIL encoder + character TF-IDF, each with a logistic-regression head, blended and temperature-calibrated |
| Version | 2.0.0 (schema 2 bundle) |
| Artefacts | `models/model_tfidf.pkl`, `model_muril.pkl`, `tfidf_vectorizer.pkl`, `label_encoder.pkl`, `metadata.json` |
| Numbers | `artifacts/metrics.json` — the single source of truth; nothing below is typed by hand in the app |

## How a prediction is made

1. **Clean** (`agents/text_utils.py`): NFC normalise, remove ZWNJ/ZWJ, keep the
   Kannada block, Latin letters, digits and basic punctuation, collapse
   whitespace. Text with **no Kannada character** is rejected rather than
   classified — `sentiment=None`, `status="no_kannada_text"`.
2. **Two heads**: character 2–4-gram TF-IDF → logistic regression; MuRIL
   (`google/muril-base-cased`, frozen, `max_length=128`, masked mean pooling,
   L2-normalised) → logistic regression.
3. **Blend**: `0.65 × p_tfidf + 0.35 × p_muril`. The weight is selected on
   out-of-fold predictions over the training split; class order is aligned to
   `label_encoder.classes_` before blending.
4. **Calibrate**: one temperature (T = 0.55) fitted on the validation split,
   which moves expected calibration error from 0.105 to 0.016.
5. **Abstain**: if the top probability is below 0.45 or the top-two margin is
   below 0.10, the result is marked `uncertain` and the UI says so instead of
   presenting a confident wrong label.

## Performance

Measured on 484 held-out rows (stratified 70/10/20 split, seed 42, after
deduplication). 95% intervals are bootstrap percentiles.

| Model | Accuracy | Macro F1 |
| :--- | ---: | ---: |
| Keyword rules (no ML) | 0.7397 | 0.7447 |
| Character TF-IDF + LogReg | 0.9628 | 0.9628 |
| Frozen MuRIL + LogReg | 0.9525 | 0.9524 |
| **Ensemble (shipped)** | **0.9649** | **0.9647** |

Ensemble vs TF-IDF alone: McNemar p ≈ 1.0 on 5 discordant items, i.e. **not
statistically distinguishable** on this test set. The honest reading is that
MuRIL matches TF-IDF with a different error profile, and the blend is a small,
not-yet-significant gain — not that the transformer is doing the heavy lifting.

## Intended use

Research, coursework and demos of Kannada emotion classification. Batch
annotation of Kannada text where a human reviews low-confidence rows.

## Out of scope

* English, Hindi or other-script text (rejected explicitly).
* Clinical, safety-critical or moderation decisions.
* Claims about real social-media Kannada: the corpus is generated and its register
  is long-form (see `DATASET_CARD.md`).

## Known limitations

1. **The label word is often present.** 40–93% of rows per class contain the
   emotion noun itself, so part of the accuracy is lexical. `scripts/robustness_eval.py`
   measures exactly how much (masked / swapped / negated conditions).
2. **Synthetic corpus.** No URLs, hashtags, mentions or emoji; ~6 sentences per
   row. Expect a substantial drop on real short posts.
3. **No fine-tuning.** MuRIL is frozen; LoRA or a fine-tuned head would likely
   add points. No ONNX/int8 export yet, so cold start ≈ 17 s and RSS ≈ 486 MB.
4. **Long text is truncated at 128 tokens** (mean corpus length is ~80 tokens,
   p90 ~104), so the tail of a very long paragraph is not read.
5. **Calibration is per-corpus.** Re-fit the temperature if the model is
   retrained on a different distribution.

## Artefact contract

`models/metadata.json` records the MuRIL checkpoint, `max_length`, pooling,
blend weight, temperature, abstain thresholds, class order, dataset hash, git
SHA and the metrics achieved. `PredictionAgent` reads these values; it never
hardcodes them. `tests/test_artifact_contract.py` asserts that the encoder's
class order, the 768-dimensional MuRIL head, the vectorizer width and
`metrics.json` all agree.

## Ethical notes

Emotion labels are subjective and culturally situated; six classes cannot capture
mixed or ambivalent feeling. The UI presents a distribution and an explicit
"not sure" state for that reason. Do not use the output to make decisions about
people.
