# Evaluation

Predicting no recorded defects gives 8,779 / 10,885 = 80.65% accuracy but zero recall. The positive fraction of 19.35% provides an approximate random ranking AP reference.

The existing five-model study supplied the logistic rows in evidence/logistic.csv. Mean training AP was 0.424 and validation AP was 0.417. The small gap suggests limited overfitting on these splits. Mean validation ROC AUC was 0.728. Ranking metrics alone cannot establish savings or determine the review threshold.

Run python check.py after python run.py to compare against the archived measurements. The extended comparison and final application are outside this snapshot.

## Logistic baseline versus lines-of-code-only comparator

Both models used the same five grouped folds. Mean held-out AP was 0.417 (std 0.026, range 0.372 to 0.438) for the full model and 0.394 (std 0.025, range 0.361 to 0.425) for the LOC-only model, against a 0.193 random reference. The full model was ahead in all five folds, by 0.023 on average (range 0.002 to 0.042). Lines of code alone captures most of the ranking signal. The additional metrics give a small, consistent gain, similar in size to the fold-to-fold variation. Five folds are too few to establish statistical significance. Per-fold values are in evidence/comparison.csv.