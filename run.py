from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from audit import jm, features, OUT, pd
from baseline import baseline

cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
rows = []
for fold, (train, valid) in enumerate(cv.split(jm[features], jm.target, jm.profile)):
    a, b = jm.iloc[train], jm.iloc[valid]
    assert set(a.profile).isdisjoint(b.profile)
    model = baseline().fit(a[features], a.target)
    row = {'fold': fold}
    for name, frame in [('train', a), ('validation', b)]:
        scores = model.predict_proba(frame[features])[:, 1]
        row[name + '_AP'] = average_precision_score(frame.target, scores)
        row[name + '_AUC'] = roc_auc_score(frame.target, scores)
    rows.append(row)
table = pd.DataFrame(rows)
print(table, table.mean().drop('fold'))
table.to_csv(OUT / 'baseline.csv', index=False)
