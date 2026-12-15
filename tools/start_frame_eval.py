"""AUC versus the first scored frame (GT: start <= t < end)."""
import json,pandas as pd
from sklearn.metrics import roc_auc_score as A
for n,f in [('encoder 10crop','outputs/time_vad_scratch/final/predictions/test_encoder_only_full.csv.gz'),('baseline 1view','outputs/r2plus1d_scratch/predictions/test/test_predictions_best.csv.gz')]:
    d=pd.read_csv(f); M={v:json.load(open(f'data/DoTA/dataset/annotations/{v}.json')) for v in d.video_id.unique()}
    d['s']=d.video_id.map(lambda v:M[v]['anomaly_start']);d['e']=d.video_id.map(lambda v:M[v]['anomaly_end']);d['n']=d.video_id.map(lambda v:M[v]['num_frames'])
    d['y']=(d.frame_id>=d.s)&(d.frame_id<d.e)
    for k in (0,3,7,10,15):
        g=d[(d.frame_id>=k)&(d.frame_id<=d.n-2)]; print(n,k,round(A(g.y,g.anomaly_score),4),'normal frames',int((~g.y).sum()),'acc',int(g.y.sum()))
