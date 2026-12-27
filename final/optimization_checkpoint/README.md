# DefectIQ — Model optimization checkpoint

## Purpose
Evaluate a predeclared alternative candidate-selection procedure using the same five outer grouped folds and three inner grouped folds as the existing DefectIQ research. This is exploratory retrospective evidence using previously examined datasets, not a fresh blind test.

## Candidate set
- Reference Extra Trees
- Smoothed Extra Trees
- Class-balanced Extra Trees
- Shallow histogram gradient boosting
- Regularized histogram gradient boosting
- Distance-weighted nearest neighbors
- Fixed blended score (five unweighted learners)

All preprocessing, candidate selection, and threshold selection occur inside each outer training fold. A 90% inner-recall constraint is held constant; the candidate with highest inner validation accuracy is selected, then refit and scored on the outer fold. Duplicate metric profiles remain grouped. ID and label are excluded from all predictors.

## Adoption rule
Do not replace the existing model unless pooled outer accuracy improves and pooled outer recall is at least the existing revised policy's 89.7436%. Compare false positives, precision, average precision, and AUC as supporting evidence. If the gate fails, retain the existing model and report the experiment honestly. If it passes, further validate uncertainty, external transfer, reproducibility and deployment parity before replacing the model.

## Reproduce
Extract the existing DefectIQ project and place the `defectiq_v3_experiment` folder next to the `defectiq` folder (rename extracted `DefectIQ` to `defectiq` if necessary).
Install the existing Python dependencies. Run `python defectiq_v3_experiment/optimize.py`. The experiment saves inner validation results, outer-fold results, predictions and a summary. Keep the original project unchanged until a replacement is justified.
