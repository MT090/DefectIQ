"""Check fold identities and compute paired group-bootstrap intervals."""
import pathlib,json
import numpy as np,pandas as pd
root=pathlib.Path(__file__).resolve().parent
old=pd.read_csv(root.parent/'defectiq/results/oof_predictions.csv',dtype={'profile':str})
old=old.loc[old.policy=='Recall-targeted',['id','profile','target','fold','prediction']].rename(columns={'prediction':'previous'})
new=pd.read_csv(root/'oof_predictions.csv').rename(columns={'prediction':'new'})
m=old.merge(new,on=['id','target','fold'],validate='one_to_one')
assert len(m)==len(old)==len(new)==10885, 'Outer fold identity mismatch'
m['old_correct']=m.previous==m.target;m['new_correct']=m.new==m.target
m['old_tp']=m.previous*m.target;m['new_tp']=m.new*m.target
m['count']=1;cols=['count','target','old_correct','new_correct','old_tp','new_tp']
g=m.groupby('profile')[cols].sum().to_numpy(dtype=float)
rng=np.random.default_rng(42);delta=[]
for _ in range(1000):
    n,pos,oc,nc,ot,nt=g[rng.integers(0,len(g),len(g))].sum(axis=0)
    delta.append([100*(nc-oc)/n,100*(nt-ot)/pos])
a=np.asarray(delta);result={'same_outer_fold_membership':True,'records':len(m),'accuracy_delta_pp':100*(m.new_correct.mean()-m.old_correct.mean()),'recall_delta_pp':100*(m.new_tp.sum()-m.old_tp.sum())/m.target.sum(),'accuracy_interval_pp':np.percentile(a[:,0],[2.5,97.5]).tolist(),'recall_interval_pp':np.percentile(a[:,1],[2.5,97.5]).tolist(),'interpretation':'Paired exact-profile bootstrap conditional on fitted predictions; not full retraining uncertainty.'}
(root/'paired_comparison.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
