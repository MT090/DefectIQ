"""Predeclared retrospective nested experiment. No outer labels used for selection."""
from pathlib import Path
import sys, json
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import FunctionTransformer,StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import precision_recall_curve,confusion_matrix,average_precision_score,roc_auc_score
from threadpoolctl import threadpool_limits
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'defectiq'))
from model import engineer,FEATURES
SEED=42
TARGET=.90
def pipeline(model, log=False):
    steps=[('engineer',FunctionTransformer(engineer,validate=False))]
    if log:steps.append(('log',FunctionTransformer(np.log1p,validate=False)))
    steps.append(('impute',SimpleImputer(strategy='median',add_indicator=True)))
    if log:steps.append(('scale',StandardScaler()))
    return Pipeline(steps+[('model',model)])
def candidates():
    return {
        'ET-reference':pipeline(ExtraTreesClassifier(n_estimators=140,max_depth=12,min_samples_leaf=9,max_features=.8,random_state=SEED,n_jobs=2)),
        'ET-smoother':pipeline(ExtraTreesClassifier(n_estimators=180,max_depth=14,min_samples_leaf=18,max_features=.5,random_state=SEED,n_jobs=2)),
        'ET-balanced':pipeline(ExtraTreesClassifier(n_estimators=180,max_depth=16,min_samples_leaf=10,max_features=.6,class_weight='balanced',random_state=SEED,n_jobs=2)),
        'HGB-shallow':pipeline(HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,min_samples_leaf=45,l2_regularization=5,learning_rate=.06,random_state=SEED)),
        'HGB-regularized':pipeline(HistGradientBoostingClassifier(max_iter=180,max_leaf_nodes=12,min_samples_leaf=50,l2_regularization=6,learning_rate=.04,random_state=SEED)),
        'KNN-local':pipeline(KNeighborsClassifier(n_neighbors=75,weights='distance',n_jobs=2),log=True),
    }
BLEND=['ET-reference','ET-smoother','HGB-shallow','HGB-regularized','KNN-local']
def score(est,x):return est.predict_proba(x)[:,1]
def threshold(y,p):
    _,r,t=precision_recall_curve(y,p);return t[np.flatnonzero(r[:-1]>=TARGET)[-1]]
def metrics(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return {'TN':int(tn),'FP':int(fp),'FN':int(fn),'TP':int(tp),'accuracy':(tp+tn)/len(y),'recall':tp/(tp+fn),'precision':tp/(tp+fp),'AP':average_precision_score(y,p),'AUC':roc_auc_score(y,p),'threshold':float(t)}
def inner(x,y,g,seed):
    names=list(candidates());ps={n:np.zeros(len(y)) for n in names}
    for a,b in StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed).split(x,y,g):
        assert not set(g[a])&set(g[b])
        for n,est in candidates().items():
            est.fit(x.iloc[a],y[a]);ps[n][b]=score(est,x.iloc[b])
    ps['Blend-local']=np.mean([ps[n] for n in BLEND],axis=0)
    rows=[{'name':n,**metrics(y,p,threshold(y,p))} for n,p in ps.items()]
    rank=sorted(rows,key=lambda v:(v['accuracy'],v['AP']),reverse=True)
    return rank[0],rows
def fit_and_score(name,x,y,v):
    selected=BLEND if name=='Blend-local' else [name]
    a=candidates()
    return np.mean([score(a[n].fit(x,y),v) for n in selected],axis=0)
raw=pd.read_csv(ROOT.parent/'defectiq/data/jm1.csv')
x=raw[FEATURES].apply(pd.to_numeric,errors='coerce');y=raw.defects.astype(int).to_numpy();g=pd.util.hash_pandas_object(x,index=False).astype(str).to_numpy()
folds=[];inners=[];preds=[]
with threadpool_limits(limits=2):
    for k,(a,b) in enumerate(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y,g)):
        assert not set(g[a])&set(g[b])
        win,rows=inner(x.iloc[a],y[a],g[a],SEED+100+k)
        inners.extend([dict(fold=k,**r) for r in rows])
        p=fit_and_score(win['name'],x.iloc[a],y[a],x.iloc[b]);m=metrics(y[b],p,win['threshold'])
        folds.append(dict(fold=k,selected=win['name'],**m));preds.extend(dict(id=int(raw.id.iloc[i]),fold=k,target=int(y[i]),score=float(s),prediction=int(s>=win['threshold'])) for i,s in zip(b,p))
        print('fold',k,'selected',win['name'], 'accuracy',round(m['accuracy'],4),'recall',round(m['recall'],4),flush=True)
f=pd.DataFrame(folds);f.to_csv(ROOT/'fold_results.csv',index=False);pd.DataFrame(inners).to_csv(ROOT/'inner_results.csv',index=False);pd.DataFrame(preds).to_csv(ROOT/'oof_predictions.csv',index=False)
t=f[['TN','FP','FN','TP']].sum();tn,fp,fn,tp=[int(t[n]) for n in ['TN','FP','FN','TP']]
summary={'accuracy':(tp+tn)/len(y),'recall':tp/(tp+fn),'precision':tp/(tp+fp),'mean_AP':float(f.AP.mean()),'mean_AUC':float(f.AUC.mean()),'TN':tn,'FP':fp,'FN':fn,'TP':tp}
baseline=json.loads(pd.read_csv(ROOT.parent/'defectiq/results/aggregate_metrics.csv').iloc[1].to_json())
summary['adoption_gate']=bool(summary['accuracy']>baseline['accuracy'] and summary['recall']>=baseline['recall'])
(ROOT/'summary.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2),flush=True)
