'''AUC of accident frames against normal frames, by distance to the accident start/end. MOVAD vs our baseline.  PYTHONPATH=. python tools/boundary_bins.py'''
import json,sys,numpy as np,pandas as pd
from scipy.stats import rankdata
meta=json.load(open('data/DoTA/dataset/metadata_val.json')); F={'MOVAD':'outputs/external/movad/v4_2.csv.gz','baseline':'outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz'}
d=None
for n,f in F.items():
    x=pd.read_csv(f)[['video_id','frame_id','anomaly_score']].rename(columns={'anomaly_score':n}); d=x if d is None else d.merge(x)
t=d.frame_id.to_numpy(); s,e=(d.video_id.map(lambda v:meta[v][k]).to_numpy() for k in('anomaly_start','anomaly_end')); y=(t>=s)&(t<e)
def A(p,q,x): r=rankdata(np.r_[x[p],x[q]]); P=p.sum(); return 100*(r[:P].sum()-P*(P+1)/2)/P/q.sum()
B=[('before %.1f-%.1f s'%(b/10,a/10),(t<s-b)&(t>=s-a)) for a,b in((40,30),(30,20),(20,15),(15,10),(10,5),(5,0))]+[('after %.1f-%.1f s'%(a/10,b/10),(t>=e+a)&(t<e+b)) for a,b in((0,5),(5,10),(10,15),(15,20),(20,30),(30,40))]
for n,q in B: print(f'{n:18s} n={q.sum():6d}',{m:round(A(y,q,d[m].to_numpy()),1) for m in F})
for nm,a,b in(('start +0-0.5s',0,5),('start +0.5-1s',5,10),('start +1-2s',10,20),('mid',20,999)):
    p=y&(t-s>=a)&(t-s<b); print(nm,p.sum(),{m:round(A(p,~y,d[m].to_numpy()),1) for m in F})
for nm,a,b in(('last 0-0.5s',0,5),('last 0.5-1s',5,10),('last 1-2s',10,20)):
    p=y&(e-1-t>=a)&(e-1-t<b); print(nm,p.sum(),{m:round(A(p,~y,d[m].to_numpy()),1) for m in F})
rng=np.random.default_rng(0); v=pd.factorize(d.video_id)[0]; idx=[np.flatnonzero(v==i) for i in range(v.max()+1)]
for nm,q in(('0-2 before',(t<s)&(t>=s-20)),('0-2 after',(t>=e)&(t<e+20))):
    D=[]
    for _ in range(300):
        k=np.concatenate([idx[i] for i in rng.integers(0,len(idx),len(idx))]); D.append(A(y[k],q[k],d.MOVAD.to_numpy()[k])-A(y[k],q[k],d.baseline.to_numpy()[k]))
    print(nm,'MOVAD - baseline',round(A(y,q,d.MOVAD.to_numpy())-A(y,q,d.baseline.to_numpy()),1),np.quantile(D,[.025,.975]).round(1))
