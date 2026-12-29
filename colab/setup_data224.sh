#!/usr/bin/env bash
# Runs ON a Colab CPU VM:  python colab/run_in_kernel.py colab/setup_data224.sh data224.log   (releases the VM itself), or as a cell of the Colab page; run again to continue
# All data of the 224 px runs on Drive VAD/data (docs/DATA.md, section 7): checks the DoTA shards cache_256.*of4.tar, then makes
#   cap_256.<group>.tar + cap_256.ok   the 3,033 filtered CAP-DATA clips (streams 267 GB, nothing kept). Each of the 5 groups is saved as soon as it is
#                      done, so a lost VM costs only the groups in progress
#   dada_256.tar       the 1,023 DADA-2000 test clips (streams 124 GB)
# No token needed. Log: VAD/data/logs/data224.log
set -euo pipefail
cd "$(dirname "$0")/.."
D=/content/drive/MyDrive/VAD/data; mkdir -p $D/logs
trap 'rc=$?; echo "DATA224 rc=$rc"; cp data224.log $D/logs/data224.log || true; cp data/CAP/logs/*_256.log $D/logs/ 2>/dev/null || true' EXIT
left() { df --output=avail --block-size=1G "$1" | tail -1 | tr -d ' '; }
save() { tar -cf "$D/$1.part" -C "$2" "$3" && mv -f "$D/$1.part" "$D/$1"; ls -l "$D/$1"; cp data224.log $D/logs/data224.log || true; }
echo "== DoTA"; ls -l $D/cache_256.*of4.tar || true
pip install -q pillow==12.3.0                                        # the version that made the 128 px caches: needed for identical pixels
SKIP_DOTA_CACHE=1 bash colab/bootstrap.sh                            # official annotations
python tools/verify_224.py dota $D > dota_check.log 2>&1 & DOTA=$!   # many small reads on Drive: beside the downloads
echo "free: Drive $(left /content/drive/MyDrive) GiB, VM $(left /content) GiB, vCPU $(nproc)"
echo "== CAP-DATA"
group() {                                                            # one CAP group: from Drive if it was finished before, else streamed and saved
  local g=$1 t=$D/cap_256.$1.tar k
  if [ -f "$t" ]; then tar -xf "$t" -C data/CAP && echo "$g: restored from Drive"; return; fi
  for k in 1 2 3; do python tools/build_cap_cache.py stream --out data/CAP --group "$g" --size 256 && break; [ $k = 3 ] && return 1; sleep 20; done
  python - "$g" > "data/CAP/list_$g.txt" <<'E2' || return 1
import glob, json, sys
print(f"done_{sys.argv[1]}_256")
for f in sorted(glob.glob("data/CAP/frames_256/*.json")):
    try:
        g = json.load(open(f))["group"]
    except ValueError:                                               # another group is writing this file now
        continue
    if g == sys.argv[1]:
        print(f[9:]); print(f[9:-5] + ".jpgs")
E2
  tar -cf "$t.part" -C data/CAP -T "data/CAP/list_$g.txt" && mv -f "$t.part" "$t" && echo "$g: saved on Drive, $(wc -l < "data/CAP/list_$g.txt") files"
}
if [ -f $D/cap_256.ok ]; then echo "already on Drive"; else
  [ "$(left /content)" -ge 60 ] && [ "$(left /content/drive/MyDrive)" -ge 30 ] || { echo "NOT ENOUGH SPACE: 60 GiB on the VM, 30 GiB on Drive"; exit 1; }
  mkdir -p data/CAP/logs data/CAP/frames_256; python tools/data_manifest.py restore-cap
  pids=(); for g in 1-10 11 12-42 43 44-62; do group $g > data/CAP/logs/${g}_256.log 2>&1 & pids+=($!); done
  while [ -n "$(jobs -rp | grep -Fx "$(printf '%s\n' "${pids[@]}")" || true)" ]; do
    sleep "${TICK:-120}"; echo "$(date +%H:%M) | clips $(ls data/CAP/frames_256 | grep -c jpgs$ || true)/3033 | $(tail -qn 1 data/CAP/logs/*_256.log | tr '\n' '|')"
  done
  for p in "${pids[@]}"; do wait "$p" || { echo "A CAP GROUP FAILED: run the same cell again, finished groups are kept"; tail -n 3 data/CAP/logs/*_256.log; exit 1; }; done
  python tools/build_cap_cache.py check --out data/CAP --size 256
  date > $D/cap_256.ok; ls -l $D/cap_256.*
fi
echo "== DADA-2000 test"
if [ -f $D/dada_256.tar ]; then echo "already on Drive"; else
  A=data/DADA2000/raw_anno; mkdir -p $A
  [ -f $A/D2K.zip ] || curl -fsSL -o $A/D2K.zip https://huggingface.co/tue-mps/simple-tad/resolve/a119df6fd334c8bdfd18ae6bed31e4b4b60cac74/datasets/D2K.zip
  unzip -oq $A/D2K.zip -d $A
  python tools/build_dada_cache.py --root data/DADA2000 --workers "$(nproc)" --no-jpeg --test-only --size 256
  python tools/check_cache.py data/DADA2000/cache_256
  save dada_256.tar data/DADA2000 cache_256
  python tools/verify_224.py dada || echo "WARNING: DADA check failed"
fi
ok=1; wait $DOTA || ok=0; cat dota_check.log
[ $ok = 1 ] && echo "DATA224 OK" || echo "DATA224: CAP and DADA done; DoTA shards incomplete or damaged: run colab/setup_cache256.sh if shards are missing"
