from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
import sklearn
ROOT=Path(__file__).resolve().parent
FEATURES=['loc','v(g)','ev(g)','iv(g)','n','v','l','d','i','e','b','t','lOCode','lOComment','lOBlank','locCodeAndComment','uniq_Op','uniq_Opnd','total_Op','total_Opnd','branchCount']
def engineer(x):
    x=x.copy()
    for name,num,den in [('cyclomatic_per_loc','v(g)','loc'),('design_per_cyclomatic','iv(g)','v(g)'),('essential_per_cyclomatic','ev(g)','v(g)'),('branch_per_loc','branchCount','loc'),('comment_per_loc','lOComment','loc'),('blank_per_loc','lOBlank','loc'),('token_per_loc','n','loc'),('operator_diversity','uniq_Op','total_Op'),('operand_diversity','uniq_Opnd','total_Opnd'),('effort_per_loc','e','loc'),('volume_per_loc','v','loc'),('code_per_loc','lOCode','loc')]:
        x[name]=x[num]/(x[den]+1)
    return x
def normalize(frame):
    missing=[c for c in FEATURES if c not in frame]
    if missing:raise ValueError('Missing required metrics: '+', '.join(missing))
    x=frame[FEATURES].apply(pd.to_numeric,errors='coerce')
    # Known NASA missing token and blank values may be imputed; reject arbitrary text.
    for c in FEATURES:
        invalid=x[c].isna() & frame[c].notna() & ~frame[c].astype(str).str.strip().isin(['','?'])
        if invalid.any():raise ValueError(f'Invalid numeric data in {c}, row {int(np.flatnonzero(invalid.to_numpy())[0])+1}')
    if np.isinf(x.to_numpy()).any() or x.lt(0).any().any():raise ValueError('Metrics must be finite and non-negative.')
    if x.isna().all(axis=1).any():raise ValueError('Each row must provide at least one numeric metric.')
    return x
def train():
    raw=pd.read_csv(ROOT/'data/jm1.csv')
    x=normalize(raw);y=raw.defects.astype(int)
    model=Pipeline([('engineer',FunctionTransformer(engineer,validate=False)),('impute',SimpleImputer(strategy='median',add_indicator=True)),('model',ExtraTreesClassifier(n_estimators=140,max_depth=12,min_samples_leaf=9,max_features=.8,random_state=42,n_jobs=2))])
    model.fit(x,y)
    meta=json.loads((ROOT/'results/final_selection.json').read_text())
    assert meta['selected']=='Extra trees engineered'
    bundle={'pipeline':model,'threshold':meta['threshold'],'sklearn':sklearn.__version__,'training_sha256':hashlib.sha256((ROOT/'data/jm1.csv').read_bytes()).hexdigest()}
    joblib.dump(bundle,ROOT/'models/defectiq.joblib',compress=3)
    return bundle
def load():
    # Trusted artifact generated from supplied data only. Never accept uploaded pickle files.
    f=ROOT/'models/defectiq.joblib'
    if not f.exists():return train()
    bundle=joblib.load(f)
    if bundle['sklearn']!=sklearn.__version__:raise RuntimeError('scikit-learn version mismatch. Run python model.py to rebuild with local version.')
    if bundle['training_sha256']!=hashlib.sha256((ROOT/'data/jm1.csv').read_bytes()).hexdigest():raise RuntimeError('Training data changed. Rebuild and re-evaluate before use.')
    return bundle
def predict(bundle,frame):
    x=normalize(frame);scores=bundle['pipeline'].predict_proba(x)[:,1];thr=bundle['threshold']
    return pd.DataFrame({'review_score':scores,'review_flag':scores>=thr,'missing_metrics':x.isna().sum(axis=1)})
if __name__=='__main__':
    from model import train as imported_train; b=imported_train();print('Trained final Extra Trees model on JM1; threshold',b['threshold'])
