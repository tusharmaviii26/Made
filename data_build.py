"""Reproduce YouNiverse cohort, fixed date split and unseen roster."""
from pathlib import Path
from urllib.request import urlopen
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,shutil,time
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parent
REV='d63357e8aaceeeac5676c46bb5ebdb13dca6bac4'
BASE=f'https://huggingface.co/datasets/matcav/youniverse/resolve/{REV}/'
SEED=27017
TUNE=pd.Timestamp('2019-06-11');FINAL=pd.Timestamp('2019-08-06');END=pd.Timestamp('2019-10-01')
def fetch(key,cache):
    p=cache/key.replace('/','_')
    if not p.exists():
        for attempt in range(3):
            try:
                with urlopen(BASE+key,timeout=90) as src,p.with_suffix('.part').open('wb') as dst:shutil.copyfileobj(src,dst)
                p.with_suffix('.part').replace(p);break
            except OSError:
                if attempt==2:raise
                time.sleep(2)
    return p
def build(cache):
    cache.mkdir(parents=True,exist_ok=True)
    def shard(i):
        p=fetch(f'yt_metadata_en/data-{i:05}-of-00730.parquet',cache)
        a=pd.read_parquet(p,columns=['channel_id','display_id','title','upload_date','view_count','crawl_date'])
        return a[a.crawl_date.str.startswith('2019-10-30') & (a.upload_date>='2017-01-01')].copy()
    cc=pd.read_parquet(fetch('df_channels_en/data-00000-of-00001.parquet',cache))
    followers=pd.to_numeric(cc.set_index('channel').subscribers_cc,errors='coerce').dropna()
    with ThreadPoolExecutor(9) as pool:d=pd.concat(pool.map(shard,range(76)))
    d=d.drop_duplicates('display_id').dropna(subset=['channel_id','title','view_count'])
    d['date']=pd.to_datetime(d.upload_date).dt.normalize()
    d['views']=pd.to_numeric(d.view_count,errors='coerce')
    d=d[(d.views>=0)&(d.date<END)&d.channel_id.isin(followers.index)].copy()
    g=d[d.date<TUNE].groupby('channel_id').date.agg(['size','min','max'])
    ids=g.index[(g['size']>=40)&((g['max']-g['min']).dt.days>=365)]
    d=d[d.channel_id.isin(ids)].copy()
    d['creator']=d.channel_id.map(lambda s:'C'+hashlib.sha256(s.encode()).hexdigest()[:10])
    d['followers']=d.channel_id.map(followers).astype(int)
    d=d.rename(columns={'display_id':'post'})[['creator','post','date','title','views','followers']].sort_values(['date','creator','post'])
    aliases=sorted(d.creator.unique());unseen=sorted(np.random.default_rng(SEED).choice(aliases,round(.1*len(aliases)),False).tolist())
    out=ROOT/'data';out.mkdir(exist_ok=True)
    mask=d.creator.isin(unseen)|(d.date>=FINAL)
    for name,a in [('development',d[~mask]),('sealed',d[mask])]:a.to_parquet(out/f'{name}.parquet',index=False,compression='zstd')
    bands=np.histogram(followers[ids],[0,10000,50000,250000,1000000,np.inf])[0].tolist()
    assert len(ids)>=300 and sum(bool(x) for x in bands)>=3
    manifest=dict(seed=SEED,creators=len(ids),posts=len(d),bands=bands,unseen=unseen,tuning_start=str(TUNE.date()),final_start=str(FINAL.date()),end_exclusive=str(END.date()),snapshot='2019-10-30',source_revision=REV,sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in out.glob('*.parquet')})
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2));print('Cohort:',len(ids),len(d),bands,flush=True)
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--cache',type=Path,default=ROOT/'archive-cache')
    build(parser.parse_args().cache)
