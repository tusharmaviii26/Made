"""Leakage-safe learning, per-post intervals and weekly topic forecasts."""
import numpy as np,pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import Ridge
from data_build import SEED,TUNE
FEATURES=[f'x{i}' for i in range(10)]
def day(date):return np.datetime64(date,'D').astype(int)
def dates(g):return g.date.to_numpy(dtype='datetime64[D]').astype(int)
def matrix(hist,first,last,now):
    a=np.log1p(hist);med=np.median(a,axis=1);k=a.shape[1]
    return np.column_stack([a.mean(1),med,a.std(1),a[:,-3:].mean(1)-med,a[:,-1]-med,np.full(len(a),k),now-last,(last-first)/max(k-1,1),np.sin(2*np.pi*now/7),np.cos(2*np.pi*now/7)])
def rows(data,k=10):
    frames=[]
    for cid,g in data.groupby('creator'):
        g=g.sort_values(['date','post']);d=dates(g);v=g.views.to_numpy();ends=np.searchsorted(d,d-7,side='right')
        i=np.flatnonzero(ends>=10)
        if not len(i):continue
        e=ends[i];hist=np.lib.stride_tricks.sliding_window_view(v,10)[e-10];usual=np.median(hist,axis=1)
        z=pd.DataFrame(matrix(hist[:,-k:],d[e-k],d[e-1],d[i]),columns=FEATURES)
        frames.append(z.assign(creator=cid,post=g.post.to_numpy()[i],day=d[i],usual=usual,target=np.log1p(v[i])-np.log1p(usual)))
    return pd.concat(frames,ignore_index=True)
class Intel:
    def fit(self,r):
        train=r[r.day<=day(TUNE)-7];cut=train.day.max()-55
        early=train[train.day<cut];cal=train[train.day>=cut]
        self.model=HistGradientBoostingRegressor(max_iter=90,learning_rate=.08,max_leaf_nodes=15,l2_regularization=3,random_state=SEED).fit(early[FEATURES].to_numpy(),early.target)
        self.offset=np.quantile(cal.target-self.model.predict(cal[FEATURES].to_numpy()),[.1,.9])
        self.base=np.quantile(train.target,[.1,.9]);return self
    def predict(self,x):
        p=self.model.predict(x);return np.column_stack([p+self.offset[0],p,p+self.offset[1]])
class Trends:
    def fit(self,d):
        self.v=CountVectorizer(stop_words='english',max_features=100,min_df=10,binary=True,token_pattern=r'(?u)\b[a-zA-Z][a-zA-Z]+\b').fit(d.loc[d.date<TUNE,'title'])
        self.names=self.v.get_feature_names_out();assert len(self.names)>=50;return self
    def weeks(self,d,t,n):
        a=d[(d.date<t)&(d.date>=t-pd.Timedelta(weeks=n))]
        if a.empty:return np.zeros((n,len(self.names)))
        x=self.v.transform(a.title);idx=n-1-((t-a.date).dt.days.to_numpy()-1)//7
        return np.stack([np.asarray(x[idx==j].sum(0)).ravel() for j in range(n)])
    @staticmethod
    def features(w):
        return np.log1p(np.column_stack([w[-4:].sum(0),w[-8:-4].sum(0),w[-1],w[-2:].mean(0)]))
    def forecast(self,d,t):
        w=self.weeks(d,t,36);xx=[];yy=[]
        for j in range(8,len(w)-3):
            xx.extend(self.features(w[:j]));yy.extend(np.log((5+w[j:j+4].sum(0))/(5+w[j-4:j].sum(0))))
        m=Ridge(alpha=8).fit(xx,yy)
        return pd.DataFrame({'topic':self.names,'eligible':w[-8:].sum(0)>=10,'forecast':np.exp(m.predict(self.features(w))),'previous':(5+w[-4:].sum(0))/(5+w[-8:-4].sum(0))})
