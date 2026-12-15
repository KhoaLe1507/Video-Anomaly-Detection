"""Own models on a rebuilt PromptTAD small-object subset (any GT box area < T px inside the accident). The threshold of the published 2-file subset is unknown."""
import json,os,glob,numpy as np,pandas as pd
from sklearn.metrics import roc_auc_score as A
R='outputs/time_vad_scratch/final/predictions/test_encoder_only_full.csv.gz'
B=[p for p in glob.glob('outputs/r2plus1d_scratch/**/test_predictions_best.csv.gz',recursive=True)]
print(B)
an='data/DoTA/dataset/annotations'
for name,f in [('encoder10crop',R)]+[('baseline1view',b) for b in B[:1]]:
    df=pd.read_csv(f); print(name,list(df.columns),len(df))
    M={v:json.load(open(f'{an}/{v}.json')) for v in df.video_id.unique()}
    mn={};ego={}
    for v,d in M.items():
        s,e=d['anomaly_start'],d['anomaly_end']
        fr=[[ (o['bbox'][2]-o['bbox'][0])*(o['bbox'][3]-o['bbox'][1]) for o in l['objects']] for l in d['labels'][s:e]]
        fr=[x for x in fr if x]
        mn[v]=min(min(x) for x in fr) if len(fr)>=2 else np.inf
        ego[v]=d['ego_involve']
    S=df.video_id.map(lambda v:M[v]['anomaly_start']);E=df.video_id.map(lambda v:M[v]['anomaly_end']);n=df.video_id.map(lambda v:M[v]['num_frames'])
    df['y']=((df.frame_id>=S)&(df.frame_id<E)).astype(int)
    df=df[(df.frame_id>=3)&(df.frame_id<=n-2)]
    sc='anomaly_score' if 'anomaly_score' in df else df.columns[-1]
    df['m']=df.video_id.map(mn);df['g']=df.video_id.map(ego)
    print(' all',len(M),round(A(df.y,df[sc]),4),' frames start at',df.frame_id.min())
    for T in (2667,5000,5115,10000):
        k=df[df.m<T];r=df[df.m>=T]
        print('  T',T,'videos',k.video_id.nunique(),'noneego%',round(100*(1-k.groupby('video_id').g.first().mean()),1),'AUC sub',round(A(k.y,k[sc]),4),'rest',round(A(r.y,r[sc]),4))
    for g,k in df.groupby('g'): print('  ego',g,k.video_id.nunique(),round(A(k.y,k[sc]),4))
