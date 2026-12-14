# Model leaderboard

Generated from `artifacts/metrics.json`. Accuracy intervals are 95% bootstrap percentiles.

| Model | Accuracy | 95% CI | Macro F1 | Weighted F1 |
| :--- | ---: | :---: | ---: | ---: |
| tfidf | 0.9628 | 0.944–0.979 | 0.9628 | 0.9629 |
| muril | 0.9525 | 0.932–0.971 | 0.9524 | 0.9524 |
| ensemble | 0.9649 | 0.946–0.981 | 0.9647 | 0.9649 |
| keyword | 0.7397 | 0.698–0.779 | 0.7447 | 0.7464 |

Ensemble TF-IDF weight (tuned on validation): **0.65**
Calibration temperature (fitted on validation): **0.55**
