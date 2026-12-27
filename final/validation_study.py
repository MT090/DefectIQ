"""Teacher-requested overfitting and complexity audit.
Fixed model settings; nested thresholds from training folds only; outer fold identity verified.
Previous exploration means this is retrospective, not a new blind test."""
import json, time, io, sys, platform
from pathlib import Path
import pandas as pd, numpy as np, sklearn, joblib
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.metrics import precision_recall_curve, average_precision_score, roc_auc_score, confusion_matrix
from scipy.special import expit
from threadpoolctl import threadpool_limits
from model import FEATURES, engineer
ROOT=Path(__file__).parent; OUT=ROOT/'results'; OUT.mkdir(exist_ok=True)
SEED=42
def pipe(est, log=False):
    s=[('engineer',FunctionTransformer(engineer,validate=False))]
    if log:s.append(('log',FunctionTransformer(np.log1p,validate=False)))
    s.append(('impute',SimpleImputer(strategy='median',add_indicator=True)))
    if log:s.append(('scale',StandardScaler()))
    return Pipeline(s+[('model',est)])
def candidates():
    return {'Logistic Regression':pipe(LogisticRegression(max_iter=1500,C=.3,random_state=SEED),True),
    'SVM RBF':pipe(SVC(C=2,gamma='scale',probability=False,random_state=SEED),True),
    'Random Forest':pipe(RandomForestClassifier(n_estimators=140,max_depth=12,min_samples_leaf=10,max_features=.7,random_state=SEED,n_jobs=2)),
    'Gradient Boosting':pipe(HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=3,learning_rate=.045,random_state=SEED)),
    'Extra Trees':pipe(ExtraTreesClassifier(n_estimators=140,max_depth=12,min_samples_leaf=9,max_features=.8,random_state=SEED,n_jobs=2))}
def score(est,x):
    return est.predict_proba(x)[:,1] if hasattr(est,'predict_proba') else expit(est.decision_function(x))
def threshold(y,p):
    _,r,t=precision_recall_curve(y,p);return float(t[np.flatnonzero(r[:-1]>=.90)[-1]])
def metrics(y,p,t):
    tn,fp,fn,tp=confusion_matrix(y,p>=t,labels=[0,1]).ravel()
    return dict(TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp),accuracy=(tp+tn)/len(y),recall=tp/(tp+fn),precision=tp/max(1,tp+fp),AP=average_precision_score(y,p),AUC=roc_auc_score(y,p))
raw=pd.read_csv(ROOT/'data/jm1.csv'); x=raw[FEATURES].apply(pd.to_numeric,errors='coerce'); y=raw.defects.astype(int).to_numpy();g=pd.util.hash_pandas_object(x,index=False).astype(str).to_numpy()
folds=list(StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED).split(x,y,g))
old=pd.read_csv(OUT/'oof_predictions.csv'); old=old[old.policy=='Recall-targeted'].set_index('id')
rows=[]; curve=[]; predictions=[]
with threadpool_limits(limits=2):
    for k,(a,b) in enumerate(folds):
        assert not set(g[a])&set(g[b]); assert (old.loc[raw.id.iloc[b],'fold']==k).all()
        xv=x.iloc[a];yv=y[a];gv=g[a]
        inner=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED+100+k).split(xv,yv,gv))
        for name in candidates():
            p=np.zeros(len(a))
            for u,v in inner:
                assert not set(gv[u])&set(gv[v])
                est=candidates()[name].fit(xv.iloc[u],yv[u]);p[v]=score(est,xv.iloc[v])
            thr=threshold(yv,p);est=candidates()[name];start=time.perf_counter();est.fit(xv,yv);fit=time.perf_counter()-start
            tr=score(est,xv);start=time.perf_counter();val=score(est,x.iloc[b]);infer=time.perf_counter()-start
            buf=io.BytesIO();joblib.dump(est,buf,compress=3)
            mtrain=metrics(yv,tr,thr);mval=metrics(y[b],val,thr)
            rows.append(dict(fold=k,model=name,threshold=thr,n_train=len(a),n_val=len(b),fit_s=fit,score_ms_per_1000=infer*1000*1000/len(b),compressed_kib=len(buf.getvalue())/1024,**{'train_'+key:v for key,v in mtrain.items()},**{'val_'+key:v for key,v in mval.items()}))
            predictions.extend(dict(id=int(raw.id.iloc[i]),fold=k,model=name,target=int(y[i]),score=float(s),prediction=int(s>=thr)) for i,s in zip(b,val))
        for frac in [.25,.5,.75,1.]:
            if frac==1.:ids=a
            else:
                sub,_=next(GroupShuffleSplit(n_splits=1,train_size=frac,random_state=SEED+k).split(xv,yv,gv));ids=a[sub]
            assert not set(g[ids])&set(g[b])
            est=candidates()['Extra Trees'].fit(x.iloc[ids],y[ids]);p1=score(est,x.iloc[ids]);p2=score(est,x.iloc[b])
            curve.append(dict(fold=k,fraction=frac,train_n=len(ids),train_AP=average_precision_score(y[ids],p1),validation_AP=average_precision_score(y[b],p2),train_AUC=roc_auc_score(y[ids],p1),validation_AUC=roc_auc_score(y[b],p2)))
        print('Completed fold',k+1,'of 5',flush=True)
r=pd.DataFrame(rows);r.to_csv(OUT/'teacher_fold_metrics.csv',index=False);pd.DataFrame(curve).to_csv(OUT/'teacher_learning_curve.csv',index=False);pd.DataFrame(predictions).to_csv(OUT/'teacher_oof.csv',index=False)
summary=[]
for n,h in r.groupby('model',sort=False):
    tn,fp,fn,tp=[int(h['val_'+c].sum()) for c in ['TN','FP','FN','TP']]
    summary.append(dict(model=n,train_AP=h.train_AP.mean(),validation_AP=h.val_AP.mean(),AP_gap=h.train_AP.mean()-h.val_AP.mean(),train_AUC=h.train_AUC.mean(),validation_AUC=h.val_AUC.mean(),AUC_gap=h.train_AUC.mean()-h.val_AUC.mean(),train_accuracy=h.train_accuracy.mean(),train_recall=h.train_recall.mean(),validation_accuracy=(tn+tp)/(tn+tp+fn+fp),validation_recall=tp/(tp+fn),validation_precision=tp/(tp+fp),FP=fp,FN=fn,TP=tp,TN=tn,fit_s_median=h.fit_s.median(),score_ms_per_1000_median=h.score_ms_per_1000.median(),compressed_kib_median=h.compressed_kib.median()))
s=pd.DataFrame(summary);s.to_csv(OUT/'teacher_summary.csv',index=False);print(s.to_string(index=False),flush=True)
(OUT/'teacher_protocol.json').write_text(json.dumps(dict(seed=SEED,inner_seeds=list(range(142,147)),fold_membership='verified same as existing JM1 OOF',target_recall=.90,sklearn=sklearn.__version__,python=sys.version,platform=platform.platform(),cpu=platform.processor(),parameters={name:{key:str(value) for key,value in est.named_steps['model'].get_params().items()} for name,est in candidates().items()},limitations='Timing from current environment; training AP/AUC are resubstitution; outer metrics retrospective; no new blind dataset.'),indent=2))
