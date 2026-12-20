# Evaluation

Predicting no recorded defects gives 8,779 / 10,885 = 80.65% accuracy but zero recall. The positive fraction of 19.35% provides an approximate random ranking AP reference.

The existing five-model study supplied the logistic rows in evidence/logistic.csv. Mean training AP was 0.424 and validation AP was 0.417. The small gap suggests limited overfitting on these splits. Mean validation ROC AUC was 0.728. Ranking metrics alone cannot establish savings or determine the review threshold.

Run python check.py after python run.py to compare against the archived measurements. The extended comparison and final application are outside this snapshot.
