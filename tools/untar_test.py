"""python tools/untar_test.py SHARD.tar DEST LIST.txt     unpack only the videos of LIST (and index.json) from one shard of the DoTA cache
python tools/untar_test.py --check CACHE_DIR LIST.txt   every video of LIST is there, complete and readable"""
import json, os, sys, tarfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
want = set(open(sys.argv[3]).read().split())
if sys.argv[1] == "--check":
    from src.jpeg_cache import open_video
    ix, bad = json.load(open(os.path.join(sys.argv[2], "index.json")))["videos"], []
    for v in sorted(want):
        try:
            x = open_video(sys.argv[2], v); ok = len(x) == ix[v]["num_frames"] and x[-1].shape == (256, 256, 3)
        except Exception:
            ok = False
        if not ok:
            bad.append(v)
    print(f"{len(want)} test videos, {len(bad)} missing or damaged {bad[:5]}"); sys.exit(bool(bad))
n = 0
with tarfile.open(sys.argv[1], "r|") as t:
    for m in t:
        b = os.path.basename(m.name)
        if m.isfile() and (b == "index.json" or os.path.splitext(b)[0] in want):
            t.extract(m, sys.argv[2], filter="data"); n += 1
print(os.path.basename(sys.argv[1]), n, "files", flush=True)
