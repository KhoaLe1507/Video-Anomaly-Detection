#!/usr/bin/env bash
# Runs ON a Colab CPU VM:  python colab/run_in_kernel.py colab/setup_data224.sh data224.log   (releases the VM itself; run again to continue)
# All data of the 224 px runs on Drive VAD/data (docs/DATA.md, section 7): checks the DoTA shards cache_256.*of4.tar, then makes
#   cap_256.tar        the 3,033 filtered CAP-DATA clips (streams 267 GB, nothing kept)
#   dada_256.tar       the 1,023 DADA-2000 test clips (streams 124 GB)
# No token needed. Log: VAD/data/logs/data224.log
set -euo pipefail
cd "$(dirname "$0")/.."
D=/content/drive/MyDrive/VAD/data; mkdir -p $D/logs
trap 'rc=$?; echo "DATA224 rc=$rc"; cp data224.log $D/logs/data224.log || true; cp data/CAP/logs/*_256.log $D/logs/ 2>/dev/null || true' EXIT
left() { df --output=avail --block-size=1G "$1" | tail -1 | tr -d ' '; }
save() { tar -cf "$D/$1.part" -C "$2" "$3" && mv -f "$D/$1.part" "$D/$1"; ls -l "$D/$1"; cp data224.log $D/logs/data224.log || true; }
echo "== DoTA"; ls -l $D/cache_256.*of4.tar || true
cat > dota_check.py <<'E2'
import glob, json, sys, tarfile                                      # headers only: names and sizes, no frame is read
size, index = {}, None
for f in sorted(glob.glob(sys.argv[1] + "/cache_256.*of4.tar")):
    with tarfile.open(f) as t:
        for m in t:
            size[m.name.split("/")[-1]] = m.size
            if m.name.endswith("index.json"):
                index = json.load(t.extractfile(m))["videos"]
assert index, "index.json not found"
bad = [v for v, m in index.items() if size.get(v + ".npy") != m["num_frames"] * 256 * 256 * 3 + 128]
print(f"DoTA 256 px: {len(index)} videos, {len(bad)} missing or cut {bad[:5]}"); sys.exit(bool(bad))
E2
python dota_check.py $D > dota_check.log 2>&1 & DOTA=$!             # many small reads on Drive: beside the downloads
echo "free: Drive $(left /content/drive/MyDrive) GiB, VM $(left /content) GiB, vCPU $(nproc)"
echo "== CAP-DATA"
if [ -f $D/cap_256.tar ]; then echo "already on Drive"; else
  [ "$(left /content)" -ge 50 ] && [ "$(left /content/drive/MyDrive)" -ge 20 ] || { echo "NOT ENOUGH SPACE: 50 GiB on the VM, 20 GiB on Drive"; exit 1; }
  mkdir -p data/CAP/logs; python tools/data_manifest.py restore-cap
  pids=(); for g in 1-10 11 12-42 43 44-62; do
    { python tools/build_cap_cache.py stream --out data/CAP --group $g --size 256 || python tools/build_cap_cache.py stream --out data/CAP --group $g --size 256; } > data/CAP/logs/${g}_256.log 2>&1 & pids+=($!)
  done
  for p in "${pids[@]}"; do wait "$p" || echo "a group failed twice"; done
  tail -qn 1 data/CAP/logs/*_256.log
  python tools/build_cap_cache.py check --out data/CAP --size 256
  save cap_256.tar data/CAP frames_256
fi
echo "== DADA-2000 test"
if [ -f $D/dada_256.tar ]; then echo "already on Drive"; else
  A=data/DADA2000/raw_anno; mkdir -p $A
  [ -f $A/D2K.zip ] || curl -fsSL -o $A/D2K.zip https://huggingface.co/tue-mps/simple-tad/resolve/a119df6fd334c8bdfd18ae6bed31e4b4b60cac74/datasets/D2K.zip
  unzip -oq $A/D2K.zip -d $A
  python tools/build_dada_cache.py --root data/DADA2000 --workers "$(nproc)" --no-jpeg --test-only --size 256
  python tools/check_cache.py data/DADA2000/cache_256
  save dada_256.tar data/DADA2000 cache_256
fi
ok=1; wait $DOTA || ok=0; cat dota_check.log
[ $ok = 1 ] && echo "DATA224 OK" || echo "DATA224: CAP and DADA done; DoTA shards incomplete or damaged: run colab/setup_cache256.sh"
