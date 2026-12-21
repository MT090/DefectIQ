import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score
from baseline import baseline, loc_baseline


def compare(data, features):
    if set(features).intersection({'id', 'profile', 'target', 'defects'}):
        raise ValueError('Predictors include identifiers or labels')
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for fold, (train, valid) in enumerate(cv.split(data[features], data.target, data.profile)):
        a, b = data.iloc[train], data.iloc[valid]
        if not set(a.profile).isdisjoint(b.profile):
            raise ValueError('Profile overlap across folds')
        for label, build in [('baseline', baseline), ('loc', loc_baseline)]:
            model = build().fit(a[features], a.target)
            row = {'model': label, 'fold': fold}
            for name, frame in [('train', a), ('validation', b)]:
                scores = model.predict_proba(frame[features])[:, 1]
                row[name + '_AP'] = average_precision_score(frame.target, scores)
                row[name + '_AUC'] = roc_auc_score(frame.target, scores)
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == '__main__':
    from audit import jm, features, OUT
    table = compare(jm, features)
    print(table.groupby('model').mean().drop(columns='fold'))
    for label, group in table.groupby('model'):
        group.drop(columns='model').to_csv(OUT / f'{label}.csv', index=False)
