"""Weekly inference with the original fitted models and an append-only catalog window."""
import json
from pathlib import Path
import joblib
import pandas as pd
import numpy as np
from threadpoolctl import threadpool_limits
from train import build_features, calibrated, make_snapshot, FEATURES
from fetch_data import fetch

ROOT=Path(__file__).resolve().parent
CACHE=ROOT/'artifacts/current.json'
BASE=json.loads((ROOT/'artifacts/results.json').read_text())
START=BASE['catalog']['start']
CUTOFF=BASE['catalog']['cutoff_exclusive']

def catalog():
    df=pd.read_csv(ROOT/'data/earthquakes.csv')
    df['time']=pd.to_datetime(df.time,utc=True,format='mixed')
    return df

def events(df):
    return [dict(date=r.time.isoformat(),lat=r.latitude,lon=r.longitude,
                 depth=None if pd.isna(r.depth) else r.depth,mag=r.mag,place=str(r.place))
            for r in df.sort_values('time',ascending=False).itertuples()]

def explain(x,models):
    # Two independent input perturbations, without changing the long-run prior.
    quiet=x.copy()
    quiet[:,4:6]-=x[:,3:4]
    quiet[:,[2,3,6,7,8]]=0
    quiet[:,11]=np.maximum(5,x[:,11])
    neighbors=x.copy()
    neighbors[:,9:11]=0
    return {name:np.round(calibrated(m,c,np.vstack([quiet,neighbors])).reshape(2,-1),7).tolist()
            for name,(m,c) in models.items()}

def generate(df,end,dates):
    bundle=joblib.load(ROOT/'artifacts/models.joblib')
    if bundle['features']!=FEATURES or bundle['cutoff']!=CUTOFF:
        raise ValueError('Model and catalog mismatch')
    weeks,x,y,count=build_features(df,START,end)
    out=[]
    with threadpool_limits(limits=1):
        for t,week in enumerate(weeks):
            if str(week.date()) not in dates:
                continue
            s=make_snapshot(t,weeks,x,y,count,df,bundle['models'],bundle['poisson'])
            s['sensitivity']=explain(x[t],bundle['models'])
            s['actual']=events(df[(df.time>=week)&(df.time<week+pd.Timedelta(days=7))])
            out.append(s)
    return out

def refresh():
    now=pd.Timestamp.now(tz='UTC').floor('s')
    monday=now.normalize()-pd.Timedelta(days=now.weekday())
    if monday<pd.Timestamp(CUTOFF,tz='UTC'):
        raise ValueError('System date precedes snapshot')
    base=catalog()
    chunks=[base]
    cursor=pd.Timestamp(CUTOFF,tz='UTC')
    while cursor<now:
        until=min(cursor+pd.Timedelta(days=365),now)
        rows,_=fetch(cursor.isoformat(),until.isoformat())
        chunks.append(rows)
        cursor=until
    df=pd.concat(chunks,ignore_index=True)
    df['time']=pd.to_datetime(df.time,utc=True,format='mixed')
    df=df[(df.type=='earthquake')&(df.mag>=4)&(df.time<now)&(df.time>=pd.Timestamp(START,tz='UTC'))&
          (df.latitude>=24)&(df.latitude<38)&(df.longitude>=68)&(df.longitude<98)]
    df=df.drop_duplicates('id',keep='first').sort_values('time')
    dates=set(pd.date_range(CUTOFF,str(monday.date()),freq='7D').strftime('%Y-%m-%d'))
    last=json.loads(CACHE.read_text()) if CACHE.exists() else {}
    saved={s['date']:s for s in last.get('weeks',[])}
    weeks=generate(df,str(monday.date()),dates)
    for s in weeks:
        if s['date'] in saved:
            for k in ['probabilities','count_1w','count_4w','count_52w','max_mag_4w','sensitivity','recent_events']:
                s[k]=saved[s['date']][k]
            s['generated']=saved[s['date']]['generated']
        else:
            s['generated']=now.isoformat()
    result=dict(updated=now.isoformat(),weeks=weeks,
                recent=events(df[df.time>=now-pd.Timedelta(days=7)]),rows=len(df))
    temp=CACHE.with_suffix('.tmp')
    temp.write_text(json.dumps(result,allow_nan=False))
    temp.replace(CACHE)
    return result

if __name__=='__main__':
    weeks=generate(catalog(),CUTOFF,{s['date'] for s in BASE['snapshots']})
    for s,b in zip(weeks,BASE['snapshots'],strict=True):
        assert s['date']==b['date']
        for k,p in s['probabilities'].items():
            np.testing.assert_allclose(p,b['probabilities'][k],atol=1e-6)
    (ROOT/'artifacts/context.json').write_text(json.dumps({s['date']:{k:s[k] for k in ('actual','sensitivity')} for s in weeks}))
    print('Verified all saved forecasts')
