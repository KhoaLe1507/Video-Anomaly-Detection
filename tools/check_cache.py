"""Is a frame cache complete? Every video of index.json must exist with the right shape.  python tools/check_cache.py data/DoTA/cache_256"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.jpeg_cache import open_video

d = sys.argv[1]; ix = json.load(open(os.path.join(d, "index.json"))); bad = []
for v, m in ix["videos"].items():
    try:
        ok = open_video(d, v).shape == (m["num_frames"], ix["size"], ix["size"], 3)
    except Exception:
        ok = False
    if not ok:
        bad.append(v)
print(f"{d}: {len(ix['videos'])} videos, {sum(m['num_frames'] for m in ix['videos'].values())} frames, {len(bad)} missing or damaged {bad[:5]}")
sys.exit(bool(bad))
