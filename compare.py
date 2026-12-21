"""Compare the full logistic baseline with a lines-of-code-only logistic model.

Both models use the same five stratified grouped folds as run.py
(StratifiedGroupKFold, seed 42, grouped by metric profile), so every
fold's validation records are identical for both models.

Run after the audit data is available:  python compare.py
Writes evidence/comparison.csv and prints a summary for evaluation.md.
"""
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from audit import jm, features, pd
from baseline import baseline


def _loc_only(x):
    return x[['loc']]


def loc_baseline():
    """Same preprocessing and classifier settings as baseline(), but one feature."""
    return Pipeline([
        ('select', FunctionTransformer(_loc_only, validate=False)),
        ('log', FunctionTransformer(np.log1p, validate=False)),
        ('median', SimpleImputer(strategy='median', add_indicator=True)),
        ('scale', StandardScaler()),
        ('classifier', LogisticRegression(C=0.3, max_iter=1500, random_state=42)),
    ])


MODELS = {'full': baseline, 'loc_only': loc_baseline}

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for fold, (train, valid) in enumerate(cv.split(jm[features], jm.target, jm.profile)):
    a, b = jm.iloc[train], jm.iloc[valid]
    assert set(a.profile).isdisjoint(b.profile)
    row = {'fold': fold, 'prevalence': b.target.mean()}
    for name, make in MODELS.items():
        scores = make().fit(a[features], a.target).predict_proba(b[features])[:, 1]
        row[f'{name}_val_AP'] = average_precision_score(b.target, scores)
        row[f'{name}_val_AUC'] = roc_auc_score(b.target, scores)
    row['AP_gain'] = row['full_val_AP'] - row['loc_only_val_AP']
    rows.append(row)

table = pd.DataFrame(rows)
table.to_csv('evidence/comparison.csv', index=False)

pd.set_option('display.width', 200)
print('\nPer-fold held-out (validation) results\n', table.round(4).to_string(index=False))
print('\nSummary across the 5 folds')
for col in ['prevalence', 'loc_only_val_AP', 'full_val_AP', 'AP_gain',
            'loc_only_val_AUC', 'full_val_AUC']:
    s = table[col]
    print(f'{col:18s} mean {s.mean():.3f}  std {s.std(ddof=1):.3f}  '
          f'min {s.min():.3f}  max {s.max():.3f}')
print(f"\nFull model beats LOC-only on AP in {(table.AP_gain > 0).sum()} of {len(table)} folds")
