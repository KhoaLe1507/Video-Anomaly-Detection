#!/usr/bin/env bash
# Runs ON a Colab CPU VM, once:  python colab/run_in_kernel.py colab/setup_dada.sh dada_setup.log   (releases the VM itself)
# Streams DADA-2000 from Hugging Face (124 GB, never stored whole), keeps the 1,962 clips of Simple-TAD's splits and saves to
# Drive VAD/data:  dada_cache_128_test.tar  dada_cache_128_train.tar  dada_frames_256.tar (only if there is room)  dada_raw_anno.tar
# Finished clips go to VAD/data/dada_shards every 100 clips; a new VM restores them and only builds the rest.
# No token and no GPU needed. Later sessions only need colab/infer_dada.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
D=/content/drive/MyDrive/VAD/data; R=data/DADA2000
trap 'rc=$?; [ $rc = 0 ] || { echo "SETUP_DADA FAILED rc=$rc"; mkdir -p $D/logs && cp dada_setup.log $D/logs/dada_setup_failed.log; }' EXIT
[ -d "$D" ] || { echo "Drive not mounted or VAD/data missing"; exit 1; }
command -v pigz >/dev/null || { apt-get -qq update && apt-get -qq install -y pigz >/dev/null; }
if [ ! -f $R/raw_anno/annotation/full_anno.csv ]; then
  mkdir -p $R/raw_anno
  curl -sSfL --retry 5 -o $R/raw_anno/D2K.zip https://huggingface.co/tue-mps/simple-tad/resolve/main/datasets/D2K.zip
  unzip -oq $R/raw_anno/D2K.zip -d $R/raw_anno
fi
df -h /content "$D"
for k in 1 2; do python tools/build_dada_cache.py --root $R --workers "$(nproc)" --shards $D/dada_shards && break; [ $k = 1 ] || exit 1; echo "retry"; sleep 60; done

save() {  # save <name.tar> <tar arguments...>: write, then compare sizes
  local n=$1; shift; echo "saving $n"
  tar -cf "$D/$n.part" "$@" && mv -f "$D/$n.part" "$D/$n"
  tar -tf "$D/$n" | wc -l; ls -l "$D/$n"
}
for s in test train; do
  python - $s > /tmp/$s.txt <<'P'
import json, sys
v = json.load(open("data/DADA2000/cache_128/index.json"))["videos"]
print("\n".join(["cache_128/index.json", "cache_128/build_report.json"] + [f"cache_128/{k}.npy" for k in v if v[k]["subset"] == sys.argv[1]]))
P
  save dada_cache_128_$s.tar -C $R -T /tmp/$s.txt
done
save dada_raw_anno.tar -C $R raw_anno
free=$(df -B1 --output=avail "$D" | tail -1); need=$(du -sb $R/frames_256 | cut -f1)
if [ "$free" -gt $(( need + 20000000000 )) ]; then save dada_frames_256.tar -C $R frames_256
else echo "frames_256 NOT saved: needs $need bytes, Drive has $free"; fi
mkdir -p $D/logs; echo "DADA SETUP DONE"; cp dada_setup.log $D/logs/dada_setup.log
