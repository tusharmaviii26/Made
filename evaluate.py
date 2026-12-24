"""Default evaluation is tuning only. The official final split is an explicit later step."""
import argparse,json,subprocess,time
from pathlib import Path
import numpy as np,pandas as pd,joblib
from data_build import ROOT,SEED,TUNE,FINAL
from intel import rows,FEATURES,day
from audit import signals,cosine,tokens
from planner import DEFAULT,candidates,resolve,solve
from language import Language
def alter(g,typ,rng,pool):
    g=g.sort_values(['date','post']).copy()
    if typ=='spike':
        ds=g.date.to_numpy();days=np.unique(ds)
        starts=days[np.searchsorted(ds,days+np.timedelta64(14,'D'))-np.searchsorted(ds,days)>=2]
        if not len(starts):raise ValueError('No eligible spike interval.')
        start=pd.Timestamp(rng.choice(starts));g.loc[g.date.between(start,start+pd.Timedelta(days=13)),'views']*=5
    elif typ=='gap':
        span=(g.date.max()-g.date.min()).days+1;length=max(1,span//3)
        start=g.date.min()+pd.Timedelta(days=int(rng.integers(max(1,span-length+1))))
        g=g[~g.date.between(start,start+pd.Timedelta(days=length-1))]
    else:
        ids=[k for k in pool if k!=g.creator.iat[0] and len(pool[k])>=5]
        sample=rng.choice(ids,min(12,len(ids)),False);ref=tokens(g.title.tail(20))
        other=min(sample,key=lambda k:cosine(ref,tokens(pool[k].title.tail(20))))
        g.loc[g.index[-5:],['title','views']]=pool[other].tail(5)[['title','views']].to_numpy()
    return g
def audit_draws(d,seed):
    pool={k:g.sort_values(['date','post']) for k,g in d.groupby('creator') if len(g)>=40};base={k:signals(g) for k,g in pool.items()}
    rng=np.random.default_rng(seed);out=[]
    for j in range(20):
        ids=rng.choice(sorted(pool),50,False);s={k:base[k] for k in ids}
        planted=dict(zip(ids[:10],['spike']*3+['gap']*3+['swap']*4))
        for k,typ in planted.items():s[k]=signals(alter(pool[k],typ,rng,pool))
        for method,key in [('auditor','risk'),('jump baseline','jump')]:
            flagged=sorted(ids,key=lambda k:(-s[k][key],k))[:10]
            out.append(dict(draw=j,method=method,**{t:sum(planted.get(k)==t for k in flagged) for t in ['spike','gap','swap']}))
    return pd.DataFrame(out)
def earned(p,f,bad=()):
    return int(sum(f.get(r['creator'],np.zeros(0))[:r['posts']].sum() for r in p['selected'] if r['creator'] not in bad))
def experiment(d,start,model,trends,lm,out,seed):
    out.mkdir(exist_ok=True);rng=np.random.default_rng(seed);log=[];brief=lm.brief(DEFAULT)
    for j in range(5):
        t=start+pd.Timedelta(weeks=j);hist=d[d.date<t]
        later=d[(d.date>=t)&(d.date<t+pd.Timedelta(weeks=4))].sort_values(['date','post'])
        f={k:g.views.to_numpy() for k,g in later.groupby('creator')}
        forecast=trends.forecast(hist,t);tab=forecast[forecast.eligible].copy()
        prev=trends.weeks(hist,t,4).sum(0);next4=trends.weeks(d,t+pd.Timedelta(weeks=4),4).sum(0)
        tab['actual']=tab.topic.map(dict(zip(trends.names,(next4+5)/(prev+5))))
        top=set(tab.sort_values(['actual','topic'],ascending=[False,True]).head(max(1,round(.2*len(tab)))).topic)
        r=dict(date=str(t.date()),eligible_topics=len(tab))
        for m in ['forecast','previous']:r[m+'_hits']=len(top&set(tab.sort_values([m,'topic'],ascending=[False,True]).topic.head(10)))
        start_clock=time.perf_counter();tok=lm.tokens
        options=candidates(hist,t,brief,model,trends);conf=resolve(options,lm);p=solve(options,1000000,'full',conf)
        p.update(brief=brief,plan_date=r['date'],seconds=time.perf_counter()-start_clock,resolution_tokens=lm.tokens-tok,api_fee_inr=0)
        (out/f'plan_{j+1}.json').write_text(json.dumps(p,indent=1));r['candidates']=len(options);r['spend']=p['spend'];r['full']=earned(p,f)
        for m in ['followers','baseline','no-intel','no-trend','no-audit']:r[m]=earned(solve(options,1000000,m,resolve(options,lm,m)),f)
        ids=[r['creator'] for r in options];pool={k:g.sort_values(['date','post']) for k,g in hist[hist.creator.isin(ids)].groupby('creator')}
        bad=rng.choice(sorted(ids),round(.2*len(ids)),False);n=len(bad)
        types=['spike']*round(.3*n)+['gap']*round(.3*n);types+=['swap']*(n-len(types))
        noisy=pd.concat([hist[~hist.creator.isin(bad)],*[alter(pool[k],typ,rng,pool) for k,typ in zip(bad,types)]])
        opts=candidates(noisy,t,brief,model,trends,set(ids))
        for m in ['full','no-audit']:r['altered_'+m]=earned(solve(opts,1000000,m,resolve(opts,lm,m)),f,bad)
        log.append(r)
    pd.DataFrame(log).to_csv(out/'five_dates.csv',index=False)
    audit_draws(d[d.date<start+pd.Timedelta(weeks=8)],seed+11).to_csv(out/'audit_trials.csv',index=False)
def interval(g,other):
    a=g.assign(diff=g[other]-g.error).groupby('creator')['diff'].agg(['sum','count']).to_numpy()
    ix=np.random.default_rng(SEED).integers(len(a),size=(1000,len(a)));s=a[ix].sum(1)
    return np.quantile(s[:,0]/s[:,1],[.025,.975]).tolist()
def official(d,model,lm,out):
    unseen=set(json.loads((ROOT/'data/manifest.json').read_text())['unseen'])
    a=rows(d);a=a[a.day>=day(FINAL)].copy();a['low'],a['pred'],a['high']=model.predict(a[FEATURES].to_numpy()).T
    a['unseen']=a.creator.isin(unseen);a['error']=(a.pred-a.target).abs();a['base_error']=a.target.abs()
    pool={k:g.sort_values(['date','post']) for k,g in d.groupby('creator')};records=[];scores=[]
    for flag,g in a.groupby('unseen'):
        for r in g.sample(100,random_state=SEED).itertuples():
            h=pool[r.creator];post=h[h.post==r.post].iloc[0];v=h[h.date<=post.date-pd.Timedelta(days=7)].views.tail(10).astype(int).tolist()
            prompt=json.dumps(dict(date=str(post.date.date()),caption=post.title,previous_ten_views=v))
            system='Estimate log((views+1)/(median of previous ten views+1)). Return a numeric prediction.'
            ans=lm.fields(system,prompt,{'prediction':{'type':'number'}})
            records.append(dict(creator=r.creator,post=r.post,unseen=bool(flag),system=system,prompt=prompt,answer=ans,error=r.error,lm_error=abs(ans['prediction']-r.target),model='Qwen2.5-0.5B-Instruct Q4_K_M'))
        match=pd.DataFrame(records);match=match[match.unseen==bool(flag)]
        scores.append(dict(unseen=bool(flag),mae=g.error.mean(),usual_mae=g.base_error.mean(),coverage=g.target.between(g.low,g.high).mean(),width=(g.high-g.low).mean(),baseline_width=float(np.diff(model.base)[0]),improvement_95=interval(g,'base_error'),llm_mae=match.lm_error.mean(),matched_model_mae=match.error.mean(),llm_improvement_95=interval(match,'lm_error')))
    short=rows(d[d.creator.isin(unseen)],3);short=short[short.day>=day(FINAL)]
    pred=model.predict(short[FEATURES].to_numpy());scores.append(dict(three_history_mae=abs(pred[:,1]-short.target).mean(),three_history_coverage=short.target.between(pred[:,0],pred[:,2]).mean()))
    (out/'scores.json').write_text(json.dumps(scores,indent=2));pd.DataFrame(records).to_json(out/'llm_baseline.jsonl',orient='records',lines=True);a.to_parquet(out/'predictions.parquet',index=False)
def main():
    p=argparse.ArgumentParser();p.add_argument('--submitted-freeze');args=p.parse_args()
    m,tr=joblib.load(ROOT/'results/models.joblib');lm=Language();d=pd.read_parquet(ROOT/'data/development.parquet')
    if args.submitted_freeze:
        head=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip()
        if head!=args.submitted_freeze or subprocess.check_output(['git','status','--porcelain','--untracked-files=no'],cwd=ROOT,text=True).strip():raise ValueError('Use the clean commit already submitted to the organizer.')
        d=pd.concat([d,pd.read_parquet(ROOT/'data/sealed.parquet')]);out=ROOT/'results/final';out.mkdir(exist_ok=True)
        official(d,m,lm,out);experiment(d,FINAL,m,tr,lm,out,SEED+1000)
    else:experiment(d,TUNE,m,tr,lm,ROOT/'results/tuning',SEED)
if __name__=='__main__':main()
