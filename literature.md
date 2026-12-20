&#x20;**Research Design**



The study follows a quantitative experimental research approach using historical software measurements and recorded defect labels.



It investigates whether machine learning algorithms can learn useful relationships between software metrics and recorded software defect status.

**Dataset Selection**



The supplied JM1 and CM1 datasets contain static software measurements and Boolean defect labels.



They contain 21 original predictors, an identifier and a target column. The original download provenance is not fully documented; therefore, conclusions apply to the exact supplied dataset copies.



&#x20;**Problem Formulation**



The research is formulated as supervised binary classification.



The predictors are software metrics available for each module. The target represents whether a defect was recorded.



The identifier and target must not be included as predictive features.



&#x20;**Experimental Stages**



&#x20;**Stage 1: Dataset Understanding**



Investigate dataset structure, class distribution, missing values, repeated metric profiles and potential leakage risks.



&#x20;**Stage 2: Data Preparation**



Convert invalid numeric measurements into missing values and perform appropriate imputation inside the training pipeline.



Construct additional ratios representing relationships between software size, complexity, effort and vocabulary.



&#x20;**Stage 3: Baseline Development**



The existing checkpoint contains Logistic Regression with raw and engineered features.



The next experiment will compare this model with a simpler Logistic Regression configuration that uses only lines of code.



Both models must be evaluated on identical grouped partitions.



&#x20;**Stage 4: Extended Model Comparison**



The broader research investigates Logistic Regression, SVM, Random Forest, Gradient Boosting and Extra Trees.



These extended experiments are distinct from the smaller baseline checkpoint maintained in this repository.



&#x20;**Stage 5: Validation Strategy**



Use five stratified grouped outer folds with a fixed random seed for the baseline comparison.



Identical metric profiles must remain within the same partition.



Where model settings or classification thresholds require tuning, perform the selection within inner grouped validation folds.



The outer held-out records must not influence model fitting or model selection.



&#x20;**Stage 6: Evaluation**



Use average precision and ROC-AUC to compare ranking performance.



For classification decisions based on a defined threshold, additionally investigate accuracy, precision, recall, specificity, F1-score and confusion matrices.



Ranking performance must not be confused with threshold-based classification performance.



&#x20;**Stage 7: Generalization and Overfitting**



Compare training performance with held-out validation performance.



Investigate whether stronger training performance is accompanied by stronger validation performance or whether the results demonstrate a possible generalization gap.



Do not interpret overlapping cross-validation folds as independent experiments.



&#x20;**Reproducibility**



The research should preserve:



\- Dataset versions and verification records.

\- Python and dependency versions.

\- Model hyperparameters.

\- Random seeds.

\- Preprocessing procedures.

\- Evaluation partitions.

\- Recorded experimental results.



&#x20;**Research Success Criteria**



The research milestone is successful when:



1\. The dataset audit can be independently reproduced.

2\. Data leakage controls are verified.

3\. Models are compared using consistent evaluation partitions.

4\. Recorded performance metrics can be independently recalculated.

5\. Conclusions accurately represent the experimental evidence.

6\. Limitations and practical implications are clearly documented.



A useful model does not need to achieve perfect accuracy. The objective is to evaluate predictive usefulness honestly without compromising methodological integrity.



**Threats to Validity**



The available datasets contain historical records from a limited number of software projects.



The dataset versions, duplicated measurements, conflicting labels, class imbalance and absence of prospective deployment evidence limit generalization.



Consequently, further independent software project data would be required before making operational claims.



