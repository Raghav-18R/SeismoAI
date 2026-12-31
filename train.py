"""Build leakage-aware weekly cell features, train, calibrate and evaluate."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parent
LAT_MIN,LAT_MAX,LON_MIN,LON_MAX=24,38,68,98
N_LAT,N_LON=LAT_MAX-LAT_MIN,LON_MAX-LON_MIN
NC=N_LAT*N_LON
TRAIN_END=pd.Timestamp("2018-01-01",tz="UTC")
VAL_END=pd.Timestamp("2022-01-03",tz="UTC")
FEATURES = ["latitude", "longitude", "count_1w", "count_4w", "count_13w", "count_52w",
            "max_mag_4w", "log_energy_4w", "mean_depth_4w", "nearby_count_1w",
            "nearby_count_4w", "weeks_since_event", "historical_weekly_rate"]

def roll_previous(a, n):
    """At index t sum data strictly before t, never the target week."""
    c=np.concatenate([np.zeros_like(a[:1]),np.cumsum(a,axis=0)],axis=0)
    t=np.arange(len(a)+1)
    return c[t]-c[np.maximum(0,t-n)]

def max_previous(a,n):
    out=np.zeros((len(a)+1,a.shape[1]),dtype=np.float64)
    for i in range(1,n+1):
        out[i:]=np.maximum(out[i:],a[:len(a)+1-i])
    return out

def nearby(a):
    g=a.reshape(-1,N_LAT,N_LON)
    p=np.pad(g,((0,0),(1,1),(1,1)))
    result=np.zeros_like(g)
    for dy in range(3):
        for dx in range(3):
            if (dy,dx)!=(1,1):
                result+=p[:,dy:dy+N_LAT,dx:dx+N_LON]
    return result.reshape(-1,NC)

def build_features(df,start,cutoff):
    start=pd.Timestamp(start,tz="UTC")
    cutoff=pd.Timestamp(cutoff,tz="UTC")
    if start.weekday()!=0 or cutoff.weekday()!=0:
        raise ValueError("Start and cutoff must be Monday 00:00 UTC")
    weeks=pd.date_range(start,cutoff,freq="7D")
    time=df.time
    w=((time-start).dt.total_seconds()//604800).astype(int).to_numpy()
    lat=np.floor(df.latitude).astype(int).to_numpy()-LAT_MIN
    lon=np.floor(df.longitude).astype(int).to_numpy()-LON_MIN
    cell=lat*N_LON+lon
    valid=(w>=0)&(w<len(weeks)-1)&(lat>=0)&(lat<N_LAT)&(lon>=0)&(lon<N_LON)
    w,cell=w[valid],cell[valid]
    mag=df.mag.to_numpy()[valid]
    depth=df.depth.fillna(0).to_numpy()[valid]
    shape=(len(weeks)-1,NC)
    count=np.zeros(shape)
    maxmag=np.zeros(shape)
    energy=np.zeros(shape)
    depths=np.zeros(shape)
    np.add.at(count,(w,cell),1)
    np.maximum.at(maxmag,(w,cell),mag)
    np.add.at(energy,(w,cell),10**(1.5*mag+4.8))
    np.add.at(depths,(w,cell),depth)
    c1,c4,c13,c52=[roll_previous(count,n) for n in (1,4,13,52)]
    hist=roll_previous(count,len(weeks))
    elapsed=np.arange(len(weeks))[:,None]
    rate=hist/np.maximum(elapsed,1)
    since=np.full((len(weeks),NC),261.)
    for i in range(1,len(weeks)):
        since[i]=np.where(count[i-1]>0,1,np.minimum(since[i-1]+1,261))
    gridlat=np.repeat(np.arange(LAT_MIN,LAT_MAX)+.5,N_LON)
    gridlon=np.tile(np.arange(LON_MIN,LON_MAX)+.5,N_LAT)
    arr=np.stack([np.broadcast_to(gridlat,(len(weeks),NC)),np.broadcast_to(gridlon,(len(weeks),NC)),
                   c1,c4,c13,c52,max_previous(maxmag,4),np.log10(1+roll_previous(energy,4)),
                   roll_previous(depths,4)/np.maximum(c4,1),nearby(c1),nearby(c4),since,rate],axis=-1)
    return weeks,arr.astype(np.float32),(count>0).astype(np.uint8),count

def metrics(y,p):
    p=np.clip(p,1e-8,1-1e-8)
    return { "brier":float(brier_score_loss(y,p)), "log_loss":float(log_loss(y,p)),
            "pr_auc":float(average_precision_score(y,p)), "roc_auc":float(roc_auc_score(y,p)) }

def logit(p):
    p=np.clip(p,1e-7,1-1e-7)
    return np.log(p/(1-p)).reshape(-1,1)

def calibrated(model,cal,x):
    return cal.predict_proba(logit(model.predict_proba(x)[:,1]))[:,1]

def reliability(y,p):
    edges=np.array([0,.005,.01,.025,.05,.1,.2,.4,.6,1.000001])
    output=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        i=(p>=lo)&(p<hi)
        if i.any():
            output.append(dict(predicted=float(p[i].mean()),observed=float(y[i].mean()),n=int(i.sum())))
    return output

def make_snapshot(t,weeks,features,y,count,df,fitted,poisson):
    f=features[t]
    rows=[]
    for name,(model,calibrator) in fitted.items():
        rows.append((name,calibrated(model,calibrator,f)))
    ps={name:np.round(p,7).tolist() for name,p in rows}
    ps["Poisson baseline"]=np.round(poisson,7).tolist()
    recent=df[(df.time<weeks[t])&(df.time>=weeks[t]-pd.Timedelta(days=28))]
    events=[{"date":d.time.isoformat(),"place":str(d.place),"mag":float(d.mag),
             "depth":None if pd.isna(d.depth) else float(d.depth),"lat":float(d.latitude),"lon":float(d.longitude)}
            for d in recent.sort_values("mag",ascending=False).head(12).itertuples()]
    snapshot={"date":str(weeks[t].date()),"end":str((weeks[t]+pd.Timedelta(days=7)).date()),
              "probabilities":ps,"count_1w":f[:,2].astype(int).tolist(),"count_4w":f[:,3].astype(int).tolist(),
              "count_52w":f[:,5].astype(int).tolist(),"max_mag_4w":f[:,6].round(2).tolist(),
              "observed":None if t==len(weeks)-1 else y[t].tolist(),
              "observed_counts":None if t==len(weeks)-1 else count[t].astype(int).tolist(),
              "recent_events":events}
    return snapshot

def main():
    meta=json.loads((ROOT/"data/catalog_metadata.json").read_text())
    df=pd.read_csv(ROOT/"data/earthquakes.csv")
    df.time=pd.to_datetime(df.time,utc=True,format="mixed")
    weeks,features,y,count=build_features(df,meta["start"],meta["cutoff_exclusive"])
    # Each target week must end at or before partition boundary.
    tr=(weeks[:-1]>=weeks[0]+pd.Timedelta(weeks=52))&(weeks[1:]<=TRAIN_END)
    va=(weeks[:-1]>=TRAIN_END)&(weeks[1:]<=VAL_END)
    te=weeks[:-1]>=VAL_END
    x=features[:-1]
    xtr,ytr=x[tr].reshape(-1,len(FEATURES)),y[tr].ravel()
    xv,yv=x[va].reshape(-1,len(FEATURES)),y[va].ravel()
    xt,yt=x[te].reshape(-1,len(FEATURES)),y[te].ravel()
    print(f"Train {len(ytr):,} / validation {len(yv):,} / test {len(yt):,}; positive test {yt.mean():.3%}",flush=True)
    poisson_rate=(count[tr].sum(axis=0)+0.2)/(tr.sum()+10)
    poisson=1-np.exp(-poisson_rate)
    val_preds={"Poisson baseline":np.tile(poisson,va.sum())}
    test_preds={"Poisson baseline":np.tile(poisson,te.sum())}
    models={
        "Logistic regression":make_pipeline(StandardScaler(),LogisticRegression(max_iter=400)),
        "Gradient boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,
            learning_rate=.09,l2_regularization=2,early_stopping=False,random_state=42)
    }
    fitted={}
    for name,model in models.items():
        print("Training",name,flush=True)
        model.fit(xtr,ytr)
        cal=LogisticRegression(C=100,max_iter=200)
        cal.fit(logit(model.predict_proba(xv)[:,1]),yv)
        pv=calibrated(model,cal,xv)
        pt=calibrated(model,cal,xt)
        val_preds[name],test_preds[name]=pv,pt
        fitted[name]=(model,cal)
    scores={name:{"validation":metrics(yv,val_preds[name]),"test":metrics(yt,p)}
            for name,p in test_preds.items()}
    chosen=min(fitted,key=lambda name:scores[name]["validation"]["brier"])
    champ,cal=fitted[chosen]
    print(json.dumps(scores,indent=2),flush=True)
    art=ROOT/"artifacts";art.mkdir(exist_ok=True)
    joblib.dump({"models":fitted,"selected":chosen,"poisson":poisson,"features":FEATURES,
                 "cutoff":meta["cutoff_exclusive"]},art/"models.joblib",compress=3)
    result={
        "catalog":{k:v for k,v in meta.items() if k!="queries"},
        "selected_model":chosen,
        "metrics":scores,
        "split":{"train":{"start":str(weeks[:-1][tr][0].date()),"end_exclusive":str(TRAIN_END.date()),"samples":len(ytr),"positives":int(ytr.sum())},
                 "validation":{"start":str(TRAIN_END.date()),"end_exclusive":str(VAL_END.date()),"samples":len(yv),"positives":int(yv.sum())},
                 "test":{"start":str(VAL_END.date()),"end_exclusive":str(weeks[-1].date()),"samples":len(yt),"positives":int(yt.sum())}},
        "test_prevalence":float(yt.mean()),
        "reliability":{n:reliability(yt,p) for n,p in test_preds.items()},
        "features":FEATURES, "grid":{"lat_min":LAT_MIN,"lat_max":LAT_MAX,"lon_min":LON_MIN,"lon_max":LON_MAX,"rows":N_LAT,"cols":N_LON},
        "snapshots":[],
        "event_count_by_year":[{"year":int(k),"count":int(v)} for k,v in df.groupby(df.time.dt.year).size().items()]
    }
    # Recent historical weeks, one per quarter, plus current as-of snapshot.
    historical=np.where(te)[0]
    selected=sorted(set(historical[::13].tolist()+historical[-12:].tolist()+[len(weeks)-1]))
    for t in selected:
        snapshot=make_snapshot(t,weeks,features,y,count,df,fitted,poisson)
        result["snapshots"].append(snapshot)
    (art/"results.json").write_text(json.dumps(result,separators=(",",":")))
    (art/"metrics.json").write_text(json.dumps({k:result[k] for k in ["selected_model","metrics","split","test_prevalence"]},indent=2))
    print("Saved model, results and metrics.",flush=True)
if __name__=="__main__": main()
