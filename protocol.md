# Study plan

Compare logistic regression with RBF SVM, Random Forest, Gradient Boosting and Extra Trees in the extended study. Select candidates and thresholds inside three grouped inner folds. Reserve five outer folds for evaluation. Compare training and validation average precision (AP), recall, precision, ROC AUC, runtime and size. Check transfer on non-overlapping CM1 records and seek future independent data.


## Research Design

DefectIQ uses a quantitative experimental research approach
to investigate software defect prediction using historical
software measurements and recorded defect labels.

## Machine Learning Approach

The problem is formulated as supervised binary classification.
Each software module is represented by numerical features,
while the target indicates recorded defect status.

## Data Preparation

The preparation process includes:

- Dataset quality assessment.
- Missing-value identification.
- Duplicate profile investigation.
- Identifier and target exclusion from predictors.
- Feature engineering.
- Training-only preprocessing.

## Model Comparison

The initial research checkpoint uses Logistic Regression
with static software metrics and engineered features.

The next experiment will compare this model against a
simpler lines-of-code-only Logistic Regression baseline.

The broader research also considers SVM, Random Forest,
Gradient Boosting and Extra Trees.

## Validation Strategy

The baseline comparison uses five stratified grouped folds.

Identical software measurement profiles must remain within
the same partition to prevent data leakage.

Model settings and decision thresholds that require tuning
must be selected using inner validation folds rather than
outer evaluation records.

## Evaluation Metrics

The research uses the following evaluation measures:

- Accuracy
- Precision
- Recall
- F1-score
- Specificity
- Average precision
- ROC-AUC
- Confusion matrix

Ranking metrics and threshold-based classification metrics
are interpreted separately.

## Overfitting Assessment

Training and held-out validation performance will be
compared to investigate model generalization.

A large difference between training and validation results
may indicate potential overfitting.

## Reproducibility

The research preserves dataset versions, preprocessing
procedures, model parameters, random seeds, evaluation
partitions and experimental results.

## Research Success Criteria

1. Reproduce the dataset audit.
2. Verify data leakage prevention.
3. Compare models using consistent evaluation partitions.
4. Independently verify performance metrics.
5. Interpret findings within the business context.
6. Document limitations and future research directions.

## Threats to Validity

Historical data from a limited number of software projects
cannot establish performance across every software system.

Class imbalance, conflicting labels, repeated measurements
and uncertain dataset provenance limit interpretation.

Independent prospective evaluation is necessary before
making operational claims.