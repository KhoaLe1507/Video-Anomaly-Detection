import sys, json, numpy as np, pandas as pd
TV=sys.argv[1]; A=sys.argv[2]
order=[l.strip().split('/')[-1][:-4] for l in open(f'{TV}/data/DOTA/DOTA_val.list')]
gt=np.load(f'{TV}/data/DOTA/test_labels.npy')
cat_acc=[];cat_se=[];lens=[]
for v in order:
    j=json.load(open(f'{A}/{v}.json'))
    n=len(j['labels']); lens.append(n)
    cat_acc.append(np.array([int(l['accident_id']>0) for l in j['labels']]))
    s,e=j['anomaly_start'],j['anomaly_end']
    cat_se.append(np.array([int(s<=t<e) for t in range(n)]))
print('num_frames field sum', sum(lens), 'gt', gt.shape)
for name,c in [('accident_id>0',cat_acc),('start<=t<end',cat_se)]:
    c=np.concatenate(c); print(name, 'mismatch frames', int((c!=gt).sum()), 'pos rate', c.mean())
# per video mismatch for start/end defs
k=0; bad=0
for v,a,b in zip(order,cat_acc,cat_se):
    n=len(a); g=gt[k:k+n]; k+=n
    if not (g==b).all() and not (g==a).all(): bad+=1
print('videos matching neither def:',bad)
j=json.load(open(f'{A}/{order[0]}.json')); print({k:j[k] for k in j if k!='labels'})
