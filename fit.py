import json,joblib,pandas as pd,numpy as np
from data_build import ROOT,TUNE
from intel import rows,Intel,Trends,FEATURES,day
def run():
    out=ROOT/'results';out.mkdir(exist_ok=True);d=pd.read_parquet(ROOT/'data/development.parquet')
    r=rows(d);m=Intel().fit(r);t=Trends().fit(d);joblib.dump((m,t),out/'models.joblib')
    s=r[r.day>=day(TUNE)].copy();s['low'],s['pred'],s['high']=m.predict(s[FEATURES].to_numpy()).T;s.to_parquet(out/'tuning_predictions.parquet',index=False)
    stats=dict(posts=len(s),creators=s.creator.nunique(),mae=abs(s.pred-s.target).mean(),usual_mae=s.target.abs().mean(),coverage=s.target.between(s.low,s.high).mean(),width=(s.high-s.low).mean(),baseline_width=float(np.diff(m.base)[0]),baseline_coverage=s.target.between(*m.base).mean())
    (out/'intel.json').write_text(json.dumps(stats,indent=2));print(stats)
if __name__=='__main__':run()
