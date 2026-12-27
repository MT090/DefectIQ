"""Reproducible local HTTP and model parity checks. No browser dependency."""
import json, os, subprocess, time, sys
from pathlib import Path
from urllib.request import urlopen, Request
from urllib.error import HTTPError
import pandas as pd
from sklearn.metrics import confusion_matrix, average_precision_score, roc_auc_score
ROOT=Path(__file__).resolve().parent
URL='http://127.0.0.1:8767'
def get(path, body=None):
    data=None if body is None else json.dumps(body).encode()
    with urlopen(Request(URL+path,data=data,headers={'Content-Type':'application/json'}),timeout=30) as r:
        return json.load(r)
def reject(path,body):
    try:get(path,body)
    except HTTPError as e:assert e.code==400,e.code
    else:raise AssertionError('Invalid input accepted')
p=subprocess.Popen([sys.executable,'server.py'],cwd=ROOT,env=dict(os.environ,PORT='8767'),stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
try:
    for _ in range(60):
        try:e=get('/api/evidence');break
        except Exception:time.sleep(.25)
    else:raise RuntimeError('Local server unavailable')
    assert len(e['features'])==21 and len(e['tables']['aggregate_metrics'])==4
    assert len(e['tables']['teacher_summary'])==5 and len(e['tables']['teacher_learning_curve'])==20
    assert get('/api/dataset?project=jm1')['total']==10885
    assert get('/api/dataset?project=cm1&page=1')['total']==498
    example=get('/api/sample?project=cm1&index=37')['row']
    single=get('/api/predict',{'metrics':{k:example[k] for k in e['features']}})['result']
    assert 0<=single['review_score']<=1
    csv=(ROOT/'data/cm1.csv').read_text()
    batch=get('/api/batch',{'csv':csv})
    assert batch['count']==498 and len(batch['rows'])==498
    assert all(batch['rows'][i]['review_score']>=batch['rows'][i+1]['review_score'] for i in range(497))
    assert abs(next(r['review_score'] for r in batch['rows'] if r['row']==38)-single['review_score'])<1e-12
    assert all('id' in r for r in batch['rows'])
    reject('/api/predict',{'metrics':{'loc':1}})
    reject('/api/predict',{'metrics':{k:-1 for k in e['features']}})
    reject('/api/batch',{'csv':'a,b\n1,2'})
    for path in ['/','/style.css','/app.js','/charts/confusion.png','/charts/teacher_overfit.png','/charts/teacher_learning.png','/charts/teacher_curves.png']:
        with urlopen(URL+path) as r:assert r.status==200 and len(r.read())>100
    # Reproduce external benchmark by excluding metric profiles also present in JM1.
    features=e['features'];jm=pd.read_csv(ROOT/'data/jm1.csv');cm=pd.read_csv(ROOT/'data/cm1.csv')
    # Use normalized metric profiles exactly as research evaluation does.
    j=jm[features].apply(pd.to_numeric,errors='coerce');c=cm[features].apply(pd.to_numeric,errors='coerce')
    jp=set(pd.util.hash_pandas_object(j,index=False));mask=~pd.util.hash_pandas_object(c,index=False).isin(jp)
    pred=pd.DataFrame(batch['rows']).sort_values('row')
    y=cm.defects.astype(int)[mask];score=pred.review_score.to_numpy()[mask];flag=pred.review_flag.to_numpy()[mask]
    matrix=confusion_matrix(y,flag)
    assert len(y)==496 and matrix.tolist()==[[94,354],[1,47]],matrix
    print('PASS HTTP: evidence, 2 dataset pages, sample, single inference, full 498-row batch, ranking, ID retention, invalid-input rejection, 7 static assets, five-model audit and learning curve')
    print(f'PASS exact CM1 parity: n={len(y)} confusion={matrix.tolist()}, AP={average_precision_score(y,score):.12f}, AUC={roc_auc_score(y,score):.12f}')
finally:
    p.terminate();p.wait(timeout=10)
