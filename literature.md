# Literature Review

## Background

Software defect prediction investigates whether historical
software metrics can help identify modules that deserve
additional testing and code inspection.

## Menzies, Greenwald and Frank (2007)

The study investigated static software metrics as inputs
for defect prediction. Its findings support predictive
prioritization when inspection resources are limited.

Relevance: DefectIQ investigates software size, complexity
and vocabulary metrics for additional review prioritization.

Reference: https://doi.org/10.1109/TSE.2007.256941

## Hall et al. (2012)

This systematic literature review identified 208 fault
prediction studies and synthesized evidence from 36 studies
meeting its reporting criteria.

Relevance: The findings support comparing simple models
such as Logistic Regression with more complex algorithms.

Reference: https://doi.org/10.1109/TSE.2011.103

## Shepperd et al. (2013)

The study examined data quality problems and inconsistencies
between versions of NASA software defect datasets.

Relevance: This motivates our dataset audit, preprocessing,
duplicate-profile investigation and leakage controls.

Reference: https://doi.org/10.1109/TSE.2013.11

## Saito and Rehmsmeier (2015)

The study highlighted the importance of precision-recall
analysis when evaluating classifiers on imbalanced datasets.

Relevance: Defective modules are a minority of the supplied
datasets, making accuracy alone insufficient.

Reference: https://doi.org/10.1371/journal.pone.0118432

## Research Contribution

DefectIQ investigates software defect prediction through
dataset quality assessment, reproducible machine learning,
model comparison and risk-based testing analysis.

## Limitations

The findings are limited to the supplied historical records.
Independent prospective evaluation is necessary before
operational deployment.
