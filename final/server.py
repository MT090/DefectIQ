from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse,parse_qs
import csv,io,json,math,os
import pandas as pd
import numpy as np
from model import ROOT,FEATURES,load,predict
BUNDLE=load()
TABLES={n:pd.read_csv(ROOT/'results'/f'{n}.csv') for n in ['audit','aggregate_metrics','external_metrics','budget','final_candidate_metrics','final_feature_importance','outer_fold_metrics','matched_recall_diagnostic','training_segments','teacher_summary','teacher_learning_curve']}
DATA={n:pd.read_csv(ROOT/'data'/f'{n}.csv') for n in ['jm1','cm1']}
def records(df):return json.loads(df.to_json(orient='records'))
def payload(frame):
    out=predict(BUNDLE,frame)
    return records(out)
class Handler(BaseHTTPRequestHandler):
    def respond(self,data,status=200,ctype='application/json'):
        body=data if isinstance(data,bytes) else json.dumps(data,allow_nan=False).encode()
        self.send_response(status);self.send_header('Content-Type',ctype);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def do_GET(self):
        u=urlparse(self.path)
        try:
            if u.path=='/api/evidence':
                self.respond({'tables':{k:records(v) for k,v in TABLES.items()},'features':FEATURES,'threshold':BUNDLE['threshold'],'model':'Extra Trees (engineered)','training_sha256':BUNDLE['training_sha256'],'dictionary':records(pd.read_csv(ROOT/'docs/data_dictionary.csv'))});return
            if u.path=='/api/dataset':
                q=parse_qs(u.query);name=q.get('project',['jm1'])[0];df=DATA[name];page=max(0,int(q.get('page',['0'])[0]));search=q.get('search',[''])[0].strip()
                if search:df=df[df.id.astype(str).str.contains(search,regex=False)]
                self.respond({'rows':records(df.iloc[page*20:(page+1)*20]),'total':len(df),'page':page});return
            if u.path=='/api/sample':
                q=parse_qs(u.query);name=q.get('project',['cm1'])[0];idx=int(q.get('index',['0'])[0]);df=DATA[name]
                if idx<0 or idx>=len(df):raise ValueError('Sample row out of range')
                self.respond({'row':records(df.iloc[[idx]])[0],'project':name});return
            if u.path in ['/','/index.html','/style.css','/app.js']:
                fn='index.html' if u.path=='/' else u.path[1:];p=ROOT/'app'/fn;self.respond(p.read_bytes(),ctype={'html':'text/html; charset=utf-8','css':'text/css','js':'application/javascript'}[fn.split('.')[-1]]);return
            if u.path.startswith('/charts/'):
                fn=u.path.split('/')[-1];p=ROOT/'results'/fn
                if p.suffix=='.png' and p.is_file():self.respond(p.read_bytes(),ctype='image/png');return
            self.respond({'error':'Not found'},404)
        except (ValueError,KeyError,IndexError) as e:self.respond({'error':str(e)},400)
    def do_POST(self):
        try:
            size=int(self.headers.get('Content-Length','0'))
            if not 0<size<=8_000_000:raise ValueError('Request is empty or exceeds 8 MB.')
            body=json.loads(self.rfile.read(size))
            if self.path=='/api/predict':
                self.respond({'result':payload(pd.DataFrame([body['metrics']]))[0],'threshold':BUNDLE['threshold']});return
            if self.path=='/api/batch':
                frame=pd.read_csv(io.StringIO(body['csv']))
                if not 0<len(frame)<=20000:raise ValueError('CSV must contain 1–20,000 rows.')
                out=predict(BUNDLE,frame);out.insert(0,'row',np.arange(1,len(frame)+1))
                if 'id' in frame:out.insert(1,'id',frame['id'])
                out=out.sort_values('review_score',ascending=False,kind='stable')
                self.respond({'rows':records(out),'count':len(out),'flagged':int(out.review_flag.sum()),'threshold':BUNDLE['threshold']});return
            self.respond({'error':'Not found'},404)
        except (ValueError,KeyError,TypeError,AttributeError,pd.errors.ParserError) as e:self.respond({'error':str(e)},400)
        except Exception as e:self.respond({'error':'Unable to process input: '+str(e)},500)
if __name__=='__main__':
    port=int(os.getenv('PORT','8765'));print(f'DefectIQ: http://127.0.0.1:{port}',flush=True);ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
