import numpy as np,pandas as pd
from scipy.optimize import milp,Bounds,LinearConstraint
from audit import TOPICS,AVOID,hits,signals
from intel import matrix,dates,day
DEFAULT='Launch awareness for a budget gaming headset for students interested in gaming. Avoid adult and violent content.'
def price(n):return [5000,12000,40000,120000,300000][np.searchsorted([10000,50000,250000,1000000],n,side='right')]
def candidates(history,t,brief,model,trends,roster=None):
    h=history[history.date<t];scores=trends.forecast(h,t);growth=scores[scores.eligible].set_index('topic').forecast
    result=[];xx=[]
    for cid,g in h.groupby('creator'):
        if roster is not None and cid not in roster:continue
        g=g.sort_values(['date','post']);recent=g[g.date>=t-pd.Timedelta(days=28)];titles=g.title.tail(20)
        fraction=hits(titles,TOPICS[brief['topic']]).mean()
        if roster is None and (len(recent)<3 or fraction<.1 or any(hits(titles,AVOID[k]).any() for k in brief['avoid'])):continue
        mature=g[g.date<=t-pd.Timedelta(days=7)];last=mature.tail(10)
        if len(last)<10:continue
        v=last.views.to_numpy();d=dates(last)
        xx.append(matrix(v[None,:],d[:1],d[-1:],np.array([day(t)]))[0])
        freq=np.asarray(trends.v.transform(recent.title).sum(0)).ravel() if len(recent) else np.zeros(len(trends.names))
        words=[(w,int(i)) for w,i in zip(trends.names,freq) if i and w in growth]
        momentum=float(np.average([growth[w] for w,i in words],weights=[i for w,i in words])) if words else 1
        result.append(dict(creator=cid,usual=float(np.median(v)),followers=int(g.followers.iat[0]),price=int(price(g.followers.iat[0])),activity=len(recent),fit=round(fraction,3),topic=max(words,key=lambda x:x[1])[0] if words else 'none',momentum=round(momentum,3),risk=round(signals(mature)['risk'],3)))
    if result:
        for r,p in zip(result,model.predict(xx)):
            for k,x in zip(['low','point','high','base_low','base_high'],[*p,*model.base]):r[k]=max(0,round(np.expm1(np.log1p(r['usual'])+x)))
    return result
def resolve(rows,lm,mode='full'):
    if not rows or mode in ('no-audit','baseline','followers'):return None
    median=np.median([r['risk'] for r in rows])
    conflict=[r for r in rows if r['risk']>=median and ((mode!='no-trend' and r['momentum']>1) or (mode!='no-intel' and r['point']>r['usual']))]
    if not conflict:return None
    r=max(conflict,key=lambda r:(r['usual'] if mode=='no-intel' else r['point'])/r['price'])
    e={k:r[k] for k in ['creator','point','usual','risk','low','high','momentum','topic','fit']}
    for k in (['point','low','high'] if mode=='no-intel' else ['momentum','topic'] if mode=='no-trend' else []):e.pop(k)
    return dict(creator=r['creator'],evidence=e,**lm.conflict(e))
def solve(rows,budget,mode='full',conf=None):
    if type(budget)!=int or budget<1:raise ValueError('Use a positive whole-rupee budget.')
    if len(rows)<4:raise ValueError('Fewer than four creators fit the brief.')
    rows=[dict(r) for r in rows];n=len(rows);cap=[];values=[]
    for r in rows:
        if mode in ('baseline','no-intel'):lo,m,hi=r['base_low'],r['usual'],r['base_high']
        else:lo,m,hi=r['low'],r['point'],r['high']
        val=.65*m+.35*min(lo,m)
        if mode not in ('baseline','no-trend'):val*=np.clip(r['momentum'],.65,1.4)
        if mode not in ('baseline','no-audit'):val/=1+.5*r['risk']
        lim=min(3,35*budget//(100*r['price']));r['decision']='eligible'
        if conf and r['creator']==conf['creator']:
            r['decision']=conf['decision']
            if r['decision']=='hold':lim=0
            if r['decision']=='penalty':val*=.65
        r['range_per_post']=[int(lo),int(m),int(hi)];r['value_per_rupee']=float(val/r['price'])
        cap.append(lim);values.append(val)
    costs=np.array([r['price'] for r in rows]);mega=np.array([r['followers']>=1000000 for r in rows])
    if mode=='followers':
        k=np.zeros(n,dtype=int)
        for _ in range(3):
            for i in sorted(range(n),key=lambda i:(-rows[i]['followers'],rows[i]['creator'])):
                if k[i]>=cap[i] or costs@k+costs[i]>budget:continue
                if k[i]==0 and mega[i] and sum(mega&(k>0))>=2:continue
                k[i]+=1
    else:
        I=np.eye(n);z=np.zeros(n)
        mat=np.vstack([np.r_[costs,z],np.r_[z,np.ones(n)],np.r_[z,mega],np.c_[I,-np.diag(cap)],np.c_[-I,I]])
        con=LinearConstraint(mat,np.r_[-np.inf,4,-np.inf,np.full(2*n,-np.inf)],np.r_[budget,np.inf,2,np.zeros(2*n)])
        sol=milp(np.r_[-np.array(values),z],integrality=np.ones(2*n),bounds=Bounds(np.zeros(2*n),np.r_[cap,np.ones(n)]),constraints=con)
        if not sol.success:raise ValueError('No feasible plan under the budget and diversity limits.')
        k=np.rint(sol.x[:n]).astype(int)
    if sum(k>0)<4:raise ValueError('The baseline cannot back four creators.')
    chosen=[];rejected=[]
    for r,v in zip(rows,k):
        if v:
            r.update(posts=int(v),spend=int(v*r['price']),scenario=[int(v*x) for x in r['range_per_post']]);chosen.append(r)
        else:
            r['reason']='held after agent disagreement' if r['decision']=='hold' else 'exceeds the 35% creator cap' if r['price']*100>35*budget else 'not selected by the risk-adjusted optimizer at this budget'
            rejected.append(r)
    return dict(budget=budget,spend=int(costs@k),selected=sorted(chosen,key=lambda r:-r['spend']),rejected=sorted(rejected,key=lambda r:-r['value_per_rupee']),conflict=conf,approval='Pending review')
