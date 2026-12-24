"""Local human-in-the-loop planner. Sessions are ephemeral; no payment operation exists."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,os,re,secrets,threading,time
import pandas as pd,joblib
from data_build import ROOT,TUNE
from language import Language,amount,enum
from planner import candidates,resolve,solve
class Manager:
    def __init__(self):
        self.m,self.tr=joblib.load(ROOT/'results/models.joblib');self.lm=Language()
        self.d=pd.read_parquet(ROOT/'data/development.parquet');self.sessions={}
    def new(self,text,budget):
        before=time.perf_counter();tok=self.lm.tokens;brief=self.lm.brief(text)
        opts=candidates(self.d,TUNE,brief,self.m,self.tr);conf=resolve(opts,self.lm);p=solve(opts,budget,conf=conf)
        p.update(brief=brief,date=str(TUNE.date()),tokens=self.lm.tokens-tok,seconds=round(time.perf_counter()-before,2),api_fee_inr=0)
        sid=secrets.token_urlsafe(20);self.sessions[sid]=p,opts
        return dict(session=sid,plan=p,answer='Review the allocations and evidence before approving.')
    def chat(self,sid,text):
        if sid not in self.sessions:raise ValueError('Build a plan first.')
        p,opts=self.sessions[sid];before=time.perf_counter();tok=self.lm.tokens
        action=self.lm.fields('Classify this manager request about a campaign plan.',text,{'action':enum(['budget','brief','why','what would change','approve'])})['action']
        if re.search(r'budget|reduce|cut',text,re.I) and amount(text) is not None:action='budget'
        if text.lower()=='approve this plan':action='approve'
        if re.search(r'C[a-f0-9]{10}\b',text,re.I) and re.search('why|reject',text,re.I):action='why'
        if action=='budget':
            n=amount(text)
            if not n:raise ValueError('Enter the new budget as a rupee amount.')
            p.update(solve(opts,n,conf=p['conflict']));answer='The new budget changes the per-creator cap. Review the revised purchases.'
        elif action=='brief':return self.new(text,p['budget'])
        elif action=='approve':
            if text.lower()=='approve this plan':
                p['approval']='Approved';answer='Recommendation approved for this session. No funds are transferred.'
            else:answer='Use the Approve plan button to confirm.'
        elif action=='what would change':answer='New mature post results, a changed exclusion, a confirmed audit issue or a different budget can change these purchases.'
        else:
            allrows=p['selected']+p['rejected'];named=re.search(r'C[a-f0-9]{10}\b',text,re.I)
            r=next((x for x in allrows if x['creator'].lower() in text.lower()),None)
            if r is None and named:raise ValueError('That creator is outside the eligible roster.')
            if not r:r=(p['rejected'] or allrows)[0]
            facts={'price':f"Price per post: ₹{r['price']:,}.",'range':f"Model range per post: {r['low']:,}–{r['high']:,} views.",'history':f"Median of the latest ten eligible posts: {r['usual']:,.0f} views.",'fit':f"Matched {r['fit']:.0%} of the recent titles."}
            key=self.lm.fields('Select one supplied evidence field to answer the manager.',json.dumps([text,facts]),{'field':enum(facts)})['field']
            answer=r['creator']+' — '+r.get('reason',f"selected at ₹{r.get('spend',0):,}")+'. '+facts[key]
        p['tokens']+=self.lm.tokens-tok;p['seconds']=round(time.perf_counter()-before,2)
        return dict(session=sid,plan=p,answer=answer)
class Handler(BaseHTTPRequestHandler):
    def answer(self,status,data,mime):
        self.send_response(status);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(data)));self.end_headers();self.wfile.write(data)
    def do_GET(self):
        if self.path!='/':return self.answer(404,b'Not found','text/plain')
        self.answer(200,(ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length',0))
            if self.headers.get_content_type()!='application/json' or not 0<n<=16000:raise ValueError('Invalid JSON request size or type.')
            d=json.loads(self.rfile.read(n));msg=d['text'].strip()
            if not 0<len(msg)<=1500:raise ValueError('Use 1–1500 characters.')
            with lock:
                if self.path=='/plan':r=manager.new(msg,d['budget'])
                elif self.path=='/chat':r=manager.chat(d['session'],msg)
                else:return self.answer(404,b'Not found','text/plain')
            self.answer(200,json.dumps(r).encode(),'application/json')
        except (KeyError,ValueError,TypeError) as e:self.answer(400,json.dumps({'error':str(e)}).encode(),'application/json')
if __name__=='__main__':
    lock=threading.Lock();manager=Manager();port=int(os.environ.get('PORT','8080'))
    print(f'Open http://127.0.0.1:{port}',flush=True)
    ThreadingHTTPServer(('127.0.0.1',port),Handler).serve_forever()
