"""python tools/shrink_cache.py SRC DST [size]     256 px cache (.npy or .jpgs) -> .npy cache of 128 px frames (bicubic, as tools/build_cache.py), for runs begun on cache_128.

Not bit-identical to the cache built from the original frames: mean difference about 0.4 of 255 (docs/HANDOFF.md). Run again to continue."""
import os, shutil, sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.jpeg_cache import open_video


def one(a):
    src, dst, v, n = a; p = os.path.join(dst, v + ".npy")
    if not os.path.exists(p):
        x = open_video(src, v); y = np.stack([np.asarray(Image.fromarray(x[i]).resize((n, n), Image.BICUBIC)) for i in range(len(x))])
        with open(p + ".tmp", "wb") as f:
            np.save(f, y)
        os.replace(p + ".tmp", p)
    return np.load(p, mmap_mode="r").shape == (len(open_video(src, v)), n, n, 3)


if __name__ == "__main__":
    src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 128
    os.makedirs(dst, exist_ok=True); vs = sorted({os.path.splitext(f)[0] for f in os.listdir(src) if f.endswith((".jpgs", ".npy"))})
    with ProcessPoolExecutor(os.cpu_count()) as ex:
        ok = list(ex.map(one, [(src, dst, v, n) for v in vs], chunksize=8))
    if os.path.exists(os.path.join(src, "index.json")):
        shutil.copy(os.path.join(src, "index.json"), dst)
    print(f"{dst}: {sum(ok)} of {len(vs)} videos at {n} px"); sys.exit(not vs or not all(ok))
