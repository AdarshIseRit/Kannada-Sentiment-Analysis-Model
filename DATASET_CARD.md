# Dataset card — BhavaSpandana Kannada emotion corpus

## What this dataset is

A six-class Kannada emotion corpus used to train and evaluate the BhavaSpandana
model. It ships as `dataset.xlsx` (the original) and `dataset.csv` (written by the
training pipeline so the data is diffable and portable).

| Property | Value |
| :--- | :--- |
| Raw rows | 2,439 |
| Rows dropped for missing text/label | 3 |
| Exact duplicates removed | 19 |
| Unique usable rows | 2,417 |
| Columns | `kannada_text`, `sentiment` |
| Classes | `anger`, `disgust`, `fear`, `happy`, `neutral`, `sad` |
| Rows per class | 388–423 |
| Mean characters per row | ≈ 306 |
| Mean words per row | ≈ 38 |
| Rows mixing Latin with Kannada | 51 |

The exact numbers for any given checkout are written to
`artifacts/metrics.json` under `dataset`, including a transcript hash.

## What this dataset is **not**

It is **not** scraped social media. Measured: 0 URLs, 0 hashtags, 0 @-mentions,
0 emoji; the average row is about six sentences long and 96% of rows exceed 200
characters. Real Kannada social text is short, noisy, code-mixed and emoji-heavy.

It is a **curated/generated** corpus. The rows are fluent Kannada but their
register is closer to short essays than to posts, which inflates accuracy
compared with real-world text.

## Known bias: the label word is often present

| Class | Rows containing the class emotion noun |
| :--- | ---: |
| anger | 92.8% |
| happy | 77.6% |
| fear | 73.6% |
| sad | 68.9% |
| disgust | 46.3% |
| neutral | 40.3% |

A six-rule keyword matcher scores about 70% accuracy on its own. The repository
therefore ships `scripts/robustness_eval.py`, which re-scores the model with the
emotion nouns masked, swapped into other classes, and negated. Those numbers are
reported alongside the headline accuracy instead of being hidden.

## Cleaning contract

Cleaning lives in `agents/text_utils.py` and is shared by training and inference:

1. Unicode **NFC** normalisation.
2. ZWNJ / ZWJ removed (they break Kannada conjuncts if replaced by a space).
3. Kannada block (U+0C80–U+0CFF), Kannada danda, Latin letters, ASCII digits and
   basic punctuation kept; everything else becomes a space. Latin is kept
   deliberately so code-mixed input is not destroyed.
4. Whitespace collapsed.
5. A row is rejected when it has fewer than 3 characters **or contains no Kannada
   character at all** — which also rejects the pandas artifact `"nan"`.

## Splits

Stratified, fixed seed 42: **70% train / 10% validation / 20% test**, computed
after deduplication. The test rows are written to `artifacts/test_split.jsonl` so
external evaluations score the exact same holdout.

## Licensing and provenance

The dataset ships with the repository and no separate licence file was provided
with it. Before redistributing or publishing it, confirm its provenance and terms
with the repository owner. `CITATION.cff` describes the software, not the corpus.
