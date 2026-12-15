"""DoTA clips are cut from YouTube compilations. Do train and test clips share sources, frames or repeated footage?
1 source and time overlap from annotations  2 near-duplicate frames (16x16 gray, one middle frame per accident start)"""
import json, os, sys
import numpy as np
from PIL import Image
R = 'outputs/time_vad_scratch/splits/'; AN = 'data/DoTA/dataset/annotations/'
sp = {k: open(f'{R}{k}_videos.txt').read().split() for k in ('train', 'val', 'test')}
M = {v: json.load(open(f'{AN}{v}.json')) for k in sp for v in sp[k]}
src = lambda v: v[:-7]; by = {}
for v in sp['train']: by.setdefault(src(v), []).append((M[v]['video_start'], M[v]['video_end'], v))
gap = []
for v in sp['test']:
    a, b = M[v]['video_start'], M[v]['video_end']
    g = [max(s-b, a-e) for s, e, _ in by.get(src(v), [])]; gap.append(min(g) if g else 10**9)
gap = np.array(gap); print('test clips sharing a source with train', (gap < 10**9).sum(), '/', len(gap))
print('time overlap (gap<=0):', (gap <= 0).sum(), '| gap 1-10 frames:', ((gap > 0) & (gap <= 10)).sum(), '| <=50:', (gap <= 50).sum(), '| median gap', np.median(gap))
def sig(v, off):
    t = min(max(M[v]['anomaly_start']+off, 0), M[v]['num_frames']-1)
    im = Image.open(f'data/DoTA/dota/frames/{v}/images/{t:06d}.jpg'); im.draft('L', (160, 90))
    x = np.asarray(im.convert('L').resize((16, 16), Image.BOX), np.float32).ravel(); x -= x.mean(); return x/(np.linalg.norm(x)+1e-6)
from concurrent.futures import ThreadPoolExecutor
def allsig(vs, offs):
    with ThreadPoolExecutor(8) as ex: return np.stack(list(ex.map(lambda q: sig(*q), [(v, o) for v in vs for o in offs]))).reshape(len(vs), len(offs), -1)
off = list(range(-10, 11, 2)); te = allsig(sp['test'], [0]); best = np.full(len(te), -1.); arg = np.empty(len(te), object)
for i in range(0, len(sp['train']), 300):
    vs = sp['train'][i:i+300]; s = allsig(vs, off); c = np.einsum('td,nod->tno', te[:, 0], s).max(2); j = c.argmax(1); m = c.max(1); u = m > best
    best[u] = m[u]; arg[u] = np.array(vs, object)[j[u]]
for th in (.95, .97, .98, .99, .995): print(f'best correlation with a train clip > {th}: {(best > th).sum()}')
o = np.argsort(-best)
for i in o[:15]: print(round(float(best[i]), 4), sp['test'][i], arg[i], M[sp['test'][i]]['accident_name'], '|', M[arg[i]]['accident_name'])
if len(sys.argv) > 1:
    rows = []
    for i in o[[0, 5, 10, 20, 30, 40, 60, 80]]:
        f = lambda v: Image.open(f"data/DoTA/dota/frames/{v}/images/{M[v]['anomaly_start']:06d}.jpg").resize((320, 180)); r = Image.new('RGB', (640, 180)); r.paste(f(sp['test'][i]), (0, 0)); r.paste(f(arg[i]), (320, 0)); rows.append(r)
    W = Image.new('RGB', (1290, 4*185))
    for n, r in enumerate(rows): W.paste(r, ((n % 2)*650, n//2*185))
    W.save(sys.argv[1])
    json.dump({sp['test'][i]: [arg[i], float(best[i])] for i in o}, open(sys.argv[1]+'.json', 'w'))
