from pathlib import Path
import hashlib
import pandas as pd
ROOT = Path('data')
OUT = Path('results')
OUT.mkdir(exist_ok=True)
raw={n:pd.read_csv(ROOT/f'{n}.csv') for n in ['jm1','cm1']}
features=[c for c in raw['jm1'].columns if c not in ['id','defects']]
assert len(features)==21 and list(raw['cm1'].columns)==list(raw['jm1'].columns)
audit=[];clean={}
for name,d in raw.items():
    assert d.id.is_unique and d.id.notna().all() and d.defects.isin([True,False]).all()
    x=d[features].apply(pd.to_numeric,errors='coerce')
    invalid=int((x.isna()&d[features].notna()).sum().sum())
    assert not x.lt(0).any().any()
    # Hash the full numeric metric vector (NaN included) independently of id and label.
    profile=pd.util.hash_pandas_object(x,index=False).astype(str)
    assert profile.nunique()==len(x.drop_duplicates())
    z=x.assign(id=d.id,target=d.defects.astype(int),profile=profile)
    g=z.groupby('profile').target.agg(['size','nunique'])
    audit.append(dict(project=name,rows=len(d),columns=d.shape[1],defective=int(d.defects.sum()),prevalence=float(d.defects.mean()),
        exact_duplicates=int(d.duplicated().sum()),duplicate_metric_rows=int(len(d)-len(g)),distinct_profiles=len(g),
        conflicting_profiles=int((g['nunique']>1).sum()),rows_in_conflicts=int(g.loc[g['nunique']>1,'size'].sum()),
        nonnumeric_cells=invalid,missing_numeric_cells=int(x.isna().sum().sum()),rows_with_missing=int(x.isna().any(axis=1).sum()),
        sha256=hashlib.sha256((ROOT/f'{name}.csv').read_bytes()).hexdigest()))
    clean[name]=z
    print(name,'nonnumeric tokens:',{c:sorted(d.loc[x[c].isna()&d[c].notna(),c].astype(str).unique()) for c in features if x[c].isna().any()})
    x.describe().T.to_csv(OUT/f'{name}_summary.csv')
a=pd.DataFrame(audit);print(a.drop(columns='sha256').to_string(index=False));a.to_csv(OUT/'audit.csv',index=False)
jm=clean['jm1'];cm=clean['cm1']
shared=set(jm.profile)&set(cm.profile)
cm_external=cm.loc[~cm.profile.isin(shared)].copy()
print('Cross-project shared metric profiles:',len(shared),'CM1 rows removed:',len(cm)-len(cm_external),'External CM1:',len(cm_external),'defective:',cm_external.target.sum())
print('No labels or IDs used as predictors:',features)
id_audit=jm.groupby(pd.qcut(jm.id,10,duplicates='drop'),observed=True).target.agg(n='size',defective='sum',rate='mean').reset_index()
id_audit['id']=id_audit.id.astype(str);id_audit.to_csv(OUT/'id_order_audit.csv',index=False)
print('Identifier ordering diagnostic (not a model feature):\n',id_audit.to_string(index=False))
