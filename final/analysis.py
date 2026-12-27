# %% [markdown]
# # NASA software defect prediction: JM1 and CM1
# BITS College final analytics project | Software quality assurance
#
# Goal: improve accuracy and reduce unnecessary code reviews at approximately the previous 88.84% recall, without using test outcomes to choose thresholds. All data have been analyzed before; this is a new nested grouped evaluation, not a completely fresh independent dataset.
# True = at least one recorded defect; False = no recorded defect. This is module classification, not certification of safety or future defect timing.
# %% [markdown]
# ## 1. Data loading and quality checks
# Place cm1.csv and jm1.csv in data/ (or next to the notebook), or place the supplied ZIP next to the notebook.
# %%
from pathlib import Path
import zipfile, hashlib, math, json, sys
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, FunctionTransformer
from sklearn.pipeline import Pipeline
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score,roc_auc_score,precision_score,recall_score,f1_score,
    fbeta_score,accuracy_score,balanced_accuracy_score,confusion_matrix,brier_score_loss,precision_recall_curve,roc_curve)
import sklearn
SEED=42
OUT=Path('results');OUT.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi':130,'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
ROOT=next((p for p in [Path('data'),Path('.')] if all((p/f'{n}.csv').exists() for n in ['jm1','cm1'])),None)
if ROOT is None:
    archives=list(Path('.').glob('*.zip'))
    if len(archives)!=1:raise FileNotFoundError('Place CSV files or original ZIP here.')
    ROOT=Path('data');ROOT.mkdir(exist_ok=True)
    with zipfile.ZipFile(archives[0]) as z:
        for n in ['jm1','cm1']:(ROOT/f'{n}.csv').write_bytes(z.read(f'{n}.csv'))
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
# %% [markdown]
# ## 2. Exploratory analysis and experimental controls
# The first JM1 report already examined these files. No new unseen project is available, so all revised results are retrospective. Nested stratified group cross-validation (five outer folds, three inner folds) separates candidate and threshold selection from outer scoring. Exact numeric profiles—including inconsistent labels—remain together. No ID, row order, profile hash, project label, target-derived or future information is used as a predictor.
# %%
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.svm import SVC
from sklearn.base import clone
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve
import warnings,time
def savefig(name):
    plt.tight_layout();plt.savefig(OUT/f'{name}.png',bbox_inches='tight');plt.show();plt.close()
outer=StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
outer_splits=list(outer.split(jm[features],jm.target,jm.profile))
# Display EDA on the fixed first outer training partition, not its holdout.
eda=jm.iloc[outer_splits[0][0]].copy()
fig,axs=plt.subplots(1,2,figsize=(8.4,3))
for ax,name in zip(axs,['jm1','cm1']):
    d=clean[name];v=d.target.value_counts().reindex([0,1])
    ax.bar(['No recorded defect','Defect'],v,color=['#8197a6','#b34e35']);ax.set_title(name.upper());ax.set_ylabel('Module records')
    for i,n in enumerate(v):ax.text(i,n+max(v)*.025,f'{n:,}',ha='center')
savefig('class_balance')
fig,axs=plt.subplots(1,3,figsize=(9,3))
for ax,col in zip(axs,['loc','v(g)','e']):
    ax.boxplot([np.log1p(eda.loc[eda.target==t,col].dropna()) for t in [0,1]],tick_labels=['No defect','Defect'],showfliers=False)
    ax.set_title(col);ax.set_ylabel('log(1 + metric)')
savefig('distributions')
bands=[]
for col in ['loc','v(g)','e']:
    gr=pd.qcut(eda[col],4,duplicates='drop')
    t=eda.groupby(gr,observed=True).target.agg(n='size',defective='sum',rate='mean').reset_index().rename(columns={col:'band'})
    t['band']=t.band.astype(str);t['metric']=col;bands.append(t)
bands=pd.concat(bands,ignore_index=True);bands.to_csv(OUT/'training_segments.csv',index=False);print(bands.to_string(index=False))
fig,axs=plt.subplots(1,3,figsize=(9.5,3.3))
for ax,col in zip(axs,['loc','v(g)','e']):
    t=bands[bands.metric==col];ax.bar(range(len(t)),100*t.rate,color='#36768a');ax.set_xticks(range(len(t)),[f'Q{i+1}\n{n:,}' for i,n in enumerate(t.n)]);ax.set_title(col);ax.set_ylabel('Defective (%)')
savefig('segments')
corr=eda[features].corr(method='spearman')
fig,ax=plt.subplots(figsize=(7.5,6));im=ax.imshow(corr,cmap='RdBu_r',vmin=-1,vmax=1);ax.set_xticks(range(len(features)),features,rotation=90,fontsize=8);ax.set_yticks(range(len(features)),features,fontsize=8);fig.colorbar(im,ax=ax,shrink=.75,label='Spearman correlation');savefig('correlation')
# %% [markdown]
# ## 3. Feature engineering and candidate models
# Raw metrics measure size, complexity and Halstead vocabulary. Engineered features use only one module at a time: relative complexity, comment density, token density, vocabulary diversity and effort relative to size. Ratios use denominator + 1 to avoid zero division; they are descriptive proxies, not exact software quality formulas.
# Candidate configurations are fixed before the new nested run. All imputation, scaling, fitting, selection and threshold tuning happen on the corresponding training/inner-validation data. No oversampling of validation or test data.
# %%
def engineer(x):
    x=x.copy()
    x['cyclomatic_per_loc']=x['v(g)']/(x['loc']+1)
    x['design_per_cyclomatic']=x['iv(g)']/(x['v(g)']+1)
    x['essential_per_cyclomatic']=x['ev(g)']/(x['v(g)']+1)
    x['branch_per_loc']=x.branchCount/(x['loc']+1)
    x['comment_per_loc']=x.lOComment/(x['loc']+1)
    x['blank_per_loc']=x.lOBlank/(x['loc']+1)
    x['token_per_loc']=x.n/(x['loc']+1)
    x['operator_diversity']=x.uniq_Op/(x.total_Op+1)
    x['operand_diversity']=x.uniq_Opnd/(x.total_Opnd+1)
    x['effort_per_loc']=x.e/(x['loc']+1)
    x['volume_per_loc']=x.v/(x['loc']+1)
    x['code_per_loc']=x.lOCode/(x['loc']+1)
    return x
def prep(eng=False,log=False):
    steps=[]
    if eng:steps.append(('engineer',FunctionTransformer(engineer,validate=False)))
    if log:steps.append(('log',FunctionTransformer(np.log1p,validate=False)))
    steps.append(('impute',SimpleImputer(strategy='median',add_indicator=True)))
    if log:steps.append(('scale',StandardScaler()))
    return steps
def pipeline(m,eng=False,log=False):
    return Pipeline(prep(eng,log)+[('model',m)])
def candidates():
    return {
      'LOC-only':Pipeline([('loc',FunctionTransformer(lambda x:x[['loc']],validate=False)),('impute',SimpleImputer()),('model',LogisticRegression(max_iter=800,random_state=SEED))]),
      'Logistic engineered':pipeline(LogisticRegression(max_iter=1500,C=.3,random_state=SEED),True,True),
      'SVM RBF engineered':pipeline(SVC(C=2,gamma='scale',probability=False,random_state=SEED),True,True),
      'Original boosting':pipeline(HistGradientBoostingClassifier(max_iter=120,max_leaf_nodes=15,min_samples_leaf=25,l2_regularization=1,learning_rate=.07,random_state=SEED,class_weight='balanced')),
      'Regularized boosting':pipeline(HistGradientBoostingClassifier(max_iter=160,max_leaf_nodes=15,min_samples_leaf=35,l2_regularization=3,learning_rate=.045,random_state=SEED),True),
      'Shallow boosting':pipeline(HistGradientBoostingClassifier(max_iter=150,max_leaf_nodes=7,min_samples_leaf=45,l2_regularization=5,learning_rate=.06,random_state=SEED),True),
      'Extra trees engineered':pipeline(ExtraTreesClassifier(n_estimators=140,max_depth=12,min_samples_leaf=9,max_features=.8,random_state=SEED,n_jobs=2),True),
      'Random forest engineered':pipeline(RandomForestClassifier(n_estimators=140,max_depth=12,min_samples_leaf=10,max_features=.7,random_state=SEED,n_jobs=2),True)
    }
# SVM produces a decision score; logistic sigmoid is a monotonic mapping, not probability calibration.
def scores(pipe,x):
    if hasattr(pipe,'predict_proba'):return pipe.predict_proba(x)[:,1]
    from scipy.special import expit
    return expit(pipe.decision_function(x))
def fit_score(name,train,valid):
    pipe=candidates()[name];pipe.fit(train[features],train.target);return scores(pipe,valid[features])
BLEND=['Logistic engineered','Regularized boosting','Shallow boosting','Extra trees engineered','Random forest engineered']
# Score blending uses unweighted models only; score scale is not calibrated.
def blend_scores(d):return np.mean([d[n] for n in BLEND],axis=0)
def threshold_recall(y,p,target=.90):
    # Highest threshold giving target recall; ties included. This maximizes specificity among
    # thresholds satisfying recall for this score vector. No test labels are used here.
    pp,rr,thr=precision_recall_curve(y,p)
    feasible=np.where(rr[:-1]>=target)[0]
    return float(thr[feasible[-1]]) if len(feasible) else float(np.min(p))
def threshold_f2(y,p):
    pp,rr,thr=precision_recall_curve(y,p)
    f=5*pp[:-1]*rr[:-1]/np.maximum(4*pp[:-1]+rr[:-1],1e-12)
    return float(thr[np.argmax(f)])
def metric(y,p,threshold):
    pred=p>=threshold
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),precision=precision_score(y,pred,zero_division=0),recall=recall_score(y,pred,zero_division=0),specificity=tn/(tn+fp),
      balanced_accuracy=balanced_accuracy_score(y,pred),F1=f1_score(y,pred,zero_division=0),F2=fbeta_score(y,pred,beta=2,zero_division=0),
      AP=average_precision_score(y,p),ROC_AUC=roc_auc_score(y,p),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))
TARGET=.90
# %% [markdown]
# ## 4. Nested grouped cross-validation
# The earlier model used weighted gradient boosting and an F2 threshold. Reproduce that policy within each outer fold for a fair comparator. For the improvement, choose the inner out-of-fold candidate and threshold maximizing accuracy subject to at least 90% inner recall, then refit on all outer training data and score its untouched outer fold. Outer recall is not guaranteed. Candidate and threshold selection never looks at the current outer fold.
# %%
def inner_select(frame,seed):
    cv=StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=seed)
    names=list(candidates())
    preds={n:np.full(len(frame),np.nan) for n in names}
    for train_idx,valid_idx in cv.split(frame[features],frame.target,frame.profile):
        t=frame.iloc[train_idx];v=frame.iloc[valid_idx]
        assert not set(t.profile)&set(v.profile)
        for n in names:preds[n][valid_idx]=fit_score(n,t,v)
    assert all(np.isfinite(p).all() for p in preds.values())
    preds['Score ensemble']=blend_scores(preds)
    rows=[]
    y=frame.target.to_numpy()
    for n,p in preds.items():
        thr=threshold_recall(y,p,TARGET)
        rows.append({'candidate':n,'threshold':thr,**metric(y,p,thr)})
    table=pd.DataFrame(rows).sort_values(['accuracy','AP'],ascending=False)
    feasible=table[table.recall>=TARGET-1e-10];assert len(feasible)>0
    win=feasible.iloc[0]
    oldthr=threshold_f2(y,preds['Original boosting'])
    # Additionally predefine a more conservative target of 95% to quantify recall/accuracy trade-off.
    hi_thr=threshold_recall(y,preds[win.candidate],.95)
    # F1-balanced operating point for education only; not presented as recall-preserving improvement.
    pp,rr,tt=precision_recall_curve(y,preds[win.candidate])
    f=2*pp[:-1]*rr[:-1]/np.maximum(pp[:-1]+rr[:-1],1e-12);f1_thr=float(tt[np.argmax(f)])
    return win.candidate,float(win.threshold),oldthr,hi_thr,f1_thr,table
def train_selected(name,frame):
    ns=BLEND if name=='Score ensemble' else [name]
    pipes={}
    for n in ns:
        pipe=candidates()[n];pipe.fit(frame[features],frame.target);pipes[n]=pipe
    return pipes
def predict_selected(pipes,frame):
    return np.mean([scores(p,frame[features]) for p in pipes.values()],axis=0)
fold_rows=[];val_rows=[];pred_rows=[]
for k,(itr,ite) in enumerate(outer_splits):
    t=jm.iloc[itr];v=jm.iloc[ite]
    assert not set(t.profile)&set(v.profile)
    name,thr,oldthr,highthr,f1thr,tab=inner_select(t,SEED+k+100)
    tab['fold']=k;val_rows.append(tab)
    p=predict_selected(train_selected(name,t),v)
    old=fit_score('Original boosting',t,v)
    y=v.target.to_numpy()
    for policy,score,threshold in [('Old F2 policy',old,oldthr),('Recall-targeted',p,thr),('95% inner recall',p,highthr),('F1 alternative',p,f1thr)]:
        fold_rows.append(dict(fold=k,policy=policy,selected=name if policy!='Old F2 policy' else 'Original boosting',threshold=threshold,n=len(v),**metric(y,score,threshold)))
        for j,(id_,profile,label) in enumerate(zip(v.id,v.profile,y)):
            pred_rows.append((id_,profile,label,k,policy,score[j],int(score[j]>=threshold)))
    print(f'Outer fold {k}: selected {name}, threshold {thr:.4f}; old vs revised:',[(r['policy'],round(r['accuracy'],3),round(r['recall'],3)) for r in fold_rows[-4:]],flush=True)
folds=pd.DataFrame(fold_rows);folds.to_csv(OUT/'outer_fold_metrics.csv',index=False)
validation=pd.concat(val_rows,ignore_index=True);validation.to_csv(OUT/'inner_candidate_metrics.csv',index=False)
preds=pd.DataFrame(pred_rows,columns=['id','profile','target','fold','policy','score','prediction'])
preds.to_csv(OUT/'oof_predictions.csv',index=False)
assert all(len(g)==len(jm) and g.id.is_unique for _,g in preds.groupby('policy'))
assert preds.groupby('profile').fold.nunique().max()==1
# %% [markdown]
# ## 5. Aggregate results and uncertainty
# Use pooled confusion counts for threshold metrics and fold-mean AP/AUC (models and score scales differ by fold). Bootstrap paired metric profiles across outer predictions for intervals on changes in accuracy and recall. This measures sampling variability, not full retraining uncertainty; folds share training data.
# %%
def classification_metrics(y,pred):
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(accuracy=accuracy_score(y,pred),recall=recall_score(y,pred,zero_division=0),precision=precision_score(y,pred,zero_division=0),specificity=tn/(tn+fp),balanced_accuracy=balanced_accuracy_score(y,pred),F1=f1_score(y,pred,zero_division=0),F2=fbeta_score(y,pred,beta=2,zero_division=0),TN=int(tn),FP=int(fp),FN=int(fn),TP=int(tp))
agg=[]
for policy,g in preds.groupby('policy',sort=False):
    f=folds[folds.policy==policy];agg.append({'policy':policy,**classification_metrics(g.target,g.prediction),'mean_AP':f.AP.mean(),'mean_ROC_AUC':f.ROC_AUC.mean(),'review_rate':g.prediction.mean()})
agg=pd.DataFrame(agg);agg.to_csv(OUT/'aggregate_metrics.csv',index=False);print(agg.round(4).to_string(index=False))
base=preds[preds.policy=='Old F2 policy'].sort_values('id')
new=preds[preds.policy=='Recall-targeted'].sort_values('id')
assert base.id.tolist()==new.id.tolist()
y=base.target.to_numpy();b=base.prediction.to_numpy();n=new.prediction.to_numpy()
groups=list(base.groupby('profile',sort=False).indices.values());rng=np.random.default_rng(SEED);samples=[]
for _ in range(600):
    ix=np.concatenate([groups[k] for k in rng.integers(0,len(groups),len(groups))])
    if y[ix].sum():
      samples.append([(n[ix]==y[ix]).mean()-(b[ix]==y[ix]).mean(),(n[ix]*y[ix]).sum()/y[ix].sum()-(b[ix]*y[ix]).sum()/y[ix].sum()])
ci=np.percentile(samples,[2.5,97.5],axis=0)
json.dump({'accuracy_change_ci':ci[:,0].tolist(),'recall_change_ci':ci[:,1].tolist()},open(OUT/'paired_intervals.json','w'),indent=2)
print('Paired profile bootstrap interval: accuracy change',ci[:,0],'recall change',ci[:,1])
fig,ax=plt.subplots(figsize=(7,3.6));sel=agg[agg.policy.isin(['Old F2 policy','Recall-targeted','95% inner recall','F1 alternative'])]
x=np.arange(len(sel));w=.24
for i,(col,label) in enumerate([('accuracy','Accuracy'),('recall','Recall'),('precision','Precision')]):ax.bar(x+(i-1)*w,100*sel[col],w,label=label)
ax.set_xticks(x,sel.policy,rotation=12);ax.set_ylabel('Percent');ax.set_ylim(0,105);ax.legend();savefig('comparison')
fig,axs=plt.subplots(1,2,figsize=(8.1,3.6))
for ax,pol in zip(axs,['Old F2 policy','Recall-targeted']):
 g=preds[preds.policy==pol];m=confusion_matrix(g.target,g.prediction);ax.imshow(m,cmap='Blues')
 for (i,j),v in np.ndenumerate(m):ax.text(j,i,f'{v:,}',ha='center',va='center',color='white' if v>m.max()/2 else 'black')
 ax.set_xticks([0,1],['No defect','Defect']);ax.set_yticks([0,1],['No defect','Defect']);ax.set(xlabel='Predicted',ylabel='Actual',title=pol)
savefig('confusion')
# %% [markdown]
# ## 6. Final model training and reused external CM1 benchmark
# Re-select the candidate and operating thresholds with three-fold grouped cross-validation on all JM1, then fit on all JM1. CM1 was evaluated in the previous project and is not a fresh independent confirmation. Its two matching metric profiles remain excluded. Report the different base rates and transfer performance honestly.
# %%
final_name,final_thr,final_oldthr,final_highthr,final_f1thr,final_candidates=inner_select(jm,SEED+999)
final_candidates.to_csv(OUT/'final_candidate_metrics.csv',index=False)
print('Final selected model:',final_name,'threshold:',final_thr)
final_pipes=train_selected(final_name,jm)
external_score=predict_selected(final_pipes,cm_external)
external_old=fit_score('Original boosting',jm,cm_external)
ext_rows=[]
for label,p,thr in [('Old F2 policy',external_old,final_oldthr),('Recall-targeted',external_score,final_thr),('95% inner recall',external_score,final_highthr),('F1 alternative',external_score,final_f1thr)]:
  ext_rows.append({'policy':label,'threshold':thr,**metric(cm_external.target,p,thr),'review_rate':float((p>=thr).mean())})
external=pd.DataFrame(ext_rows);external.to_csv(OUT/'external_metrics.csv',index=False);print(external.round(4).to_string(index=False))
json.dump({'selected':final_name,'threshold':final_thr,'old_threshold':final_oldthr,'target':TARGET,'shared_profiles':len(shared),'external_rows':len(cm_external)},open(OUT/'final_selection.json','w'),indent=2)
# Budget ranking uses random seeded tie-breaks independent of ordered IDs.
def top_metrics(frame,p,f):
    k=math.ceil(len(frame)*f);idx=np.lexsort((np.random.default_rng(SEED).random(len(frame)),-p))[:k];y=frame.target.to_numpy()
    return k,int(y[idx].sum()),float(y[idx].sum()/y.sum()),float(y[idx].mean()/y.mean())
# Aggregate within outer folds, avoiding comparisons between differently scaled fold scores.
budget=[]
for f in [.1,.2,.3,.5,.75,1.]:
    rows=[]
    for k,g in new.groupby('fold'):
        k_,found,capture,lift=top_metrics(g,g.score.to_numpy(),f);rows.append((k_,found))
    k=sum(x[0] for x in rows);found=sum(x[1] for x in rows)
    ek,ef,ec,el=top_metrics(cm_external,external_score,f)
    budget.append({'fraction':f,'JM1_review':k,'JM1_found':found,'JM1_capture':found/jm.target.sum(),'JM1_lift':(found/k)/jm.target.mean(),'CM1_review':ek,'CM1_found':ef,'CM1_capture':ec,'CM1_lift':el})
bud=pd.DataFrame(budget);bud.to_csv(OUT/'budget.csv',index=False);print(bud.round(4).to_string(index=False))
fig,ax=plt.subplots(figsize=(6.2,3.4));ax.plot(100*bud.fraction,100*bud.JM1_capture,marker='o',label='JM1 outer folds');ax.plot(100*bud.fraction,100*bud.CM1_capture,marker='o',label='CM1 external');ax.plot([0,100],[0,100],ls='--',color='gray',label='Random expectation');ax.set(xlabel='Review budget (%)',ylabel='Defects captured (%)');ax.legend();savefig('gains')
# %% [markdown]
# ## 7. Demonstration: score a real module (classroom use only)
# The sample below is taken from CM1; actual label is shown only after scoring. In production the new module would have only the 21 input metrics. This model score is not a calibrated probability and cannot authorize skipping tests.
# %%
sample=cm_external.iloc[[0]][features]
score=float(predict_selected(final_pipes,sample)[0])
print('Sample module metrics:\n',sample.to_string(index=False))
print('Risk score:',round(score,4),'Review flag:',score>=final_thr,'Recorded label (for demonstration):',bool(cm_external.iloc[0].target))
# %% [markdown]
# ## 8. Conclusions, limitations and ethics
# Accuracy cannot be promised while recall remains high: lower thresholds capture more defective modules but send more nondefective modules for review. The primary success criterion is a meaningful accuracy gain with no material recall reduction on retrospective grouped outer predictions; confidence intervals and external benchmark show uncertainty. A higher accuracy at reduced recall is an alternate business trade-off, not a successful recall-preserving improvement. New future data are required for independent confirmation. Static metrics exclude code changes, defect severity, developer context and test effort. Use predictions only to prioritize additional human QA.
# Sources: Shepperd et al. (2013), https://doi.org/10.1109/TSE.2013.11; Hall et al. (2012), https://doi.org/10.1109/TSE.2011.103; Saito and Rehmsmeier (2015), https://doi.org/10.1371/journal.pone.0118432.

# ==== Final model feature attribution ====
# Final model feature attribution: descriptive, not causal.
# Extra Trees impurity importance measures how the fitted training model uses splits.
if final_name=='Extra trees engineered':
    pipe=final_pipes[final_name]
    names=pipe.named_steps['impute'].get_feature_names_out()
    imps=pipe.named_steps['model'].feature_importances_
    imp=pd.DataFrame({'feature':names,'importance':imps}).sort_values('importance',ascending=False)
    imp.to_csv(OUT/'final_feature_importance.csv',index=False)
    print(imp.head(12).to_string(index=False))
    fig,ax=plt.subplots(figsize=(6.3,3.5))
    t=imp.head(12).iloc[::-1];ax.barh(t.feature,t.importance,color='#36768a')
    ax.set_xlabel('Impurity-based importance (final fitted Extra Trees)');plt.tight_layout();plt.savefig(OUT/'importance.png',dpi=130,bbox_inches='tight');plt.show();plt.close()

# ==== Post-evaluation matched-recall diagnostic ====
# Post-evaluation diagnostic, never a deployed threshold or new model selection.
from pathlib import Path
import pandas as pd,numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve
OUT=Path('results')
d=pd.read_csv(OUT/'oof_predictions.csv')
rows=[]
goals=[.8694,.8884,.90,.95]
for goal in goals:
    for policy in ['Old F2 policy','Recall-targeted']:
        ss=d[d.policy==policy];n=0;tp=0;tn=0
        for k,g in ss.groupby('fold'):
            fpr,tpr,_=roc_curve(g.target,g.score,drop_intermediate=False)
            j=np.where(tpr>=goal)[0][0]
            pos=g.target.sum();neg=len(g)-pos
            n+=len(g);tp+=tpr[j]*pos;tn+=(1-fpr[j])*neg
        rows.append({'requested_recall':goal,'policy':policy,'achieved_recall':tp/ss.target.sum(),'accuracy':(tp+tn)/n,'true_negatives':round(tn)})
matched=pd.DataFrame(rows);matched.to_csv(OUT/'matched_recall_diagnostic.csv',index=False)
print(matched.round(4).to_string(index=False))
fig,ax=plt.subplots(figsize=(6.4,3.6))
for policy,g in matched.groupby('policy',sort=False):
    ax.plot(g.achieved_recall*100,g.accuracy*100,marker='o',label=policy)
ax.set(xlabel='Recall on outer-fold score curves (%)',ylabel='Accuracy at matched recall (%)',title='Retrospective ranking diagnostic (not a deployed threshold)')
ax.legend();plt.tight_layout();plt.savefig(OUT/'matched_recall.png',dpi=130,bbox_inches='tight');plt.show();plt.close()
