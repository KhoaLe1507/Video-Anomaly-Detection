"""Run A at 224 px on a VM without Google Drive: data and checkpoints travel through two PRIVATE Hugging Face repos.

  python colab/a224_hf.py push                 on OUR Colab CPU VM with Drive mounted: DoTA (if needed), CAP and the run; run again to continue
  python colab/a224_hf.py pull-run  VAD_DIR    first on the GPU VM: stops if there is no checkpoint to continue
  python colab/a224_hf.py pull-data VAD_DIR    DoTA is unpacked into data/DoTA, the CAP tars go to VAD_DIR/data; every train and val video is checked
  python colab/a224_hf.py push-run  VAD_DIR
  python colab/a224_hf.py loop      VAD_DIR    push-run after every epoch
Environment: HF_DATA, HF_RUN (user/name), RUN_NAME (default dota_cap_224; dota_cap_a3 = run A3, which may start without a checkpoint). Token: /content/.hf_token
A free account holds 100 GB of private files and DoTA + CAP need 104, so two of the four DoTA shards leave out the test videos (training never reads them).
The complete shards stay on Drive. The test set is scored on Drive or on the server, not here.
"""
import glob, json, os, shutil, subprocess, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
TOKEN = open(os.environ.get("HF_TOKEN_FILE", "/content/.hf_token"), encoding="utf-8-sig").read().strip()
DATA, RUN, NAME = os.environ["HF_DATA"], os.environ["HF_RUN"], os.environ.get("RUN_NAME", "dota_cap_224")
DRIVE = os.environ.get("VAD", "/content/drive/MyDrive/VAD")
DOTA = os.path.join(ROOT, "data/DoTA"); GROUPS = ("1-10", "11", "12-42", "43", "44-62")
FULL, SMALL = "cache_256.%dof4.tar", "cache_256.%dof4.trainval.tar"
SHARDS = [SMALL % 0, SMALL % 1, FULL % 2, FULL % 3]
api = HfApi(token=TOKEN)


def say(*a):
    print(time.strftime("[hf %H:%M:%S]"), *a, flush=True)


def sizes():
    return {f.rfilename: f.size for f in api.repo_info(DATA, repo_type="dataset", files_metadata=True).siblings}


def private():
    for r, k in ((DATA, "dataset"), (RUN, "model")):
        if not api.repo_info(r, repo_type=k).private:
            sys.exit(f"{r} is PUBLIC: make it private first")


def upload(p, name):
    t0 = time.time(); api.upload_file(path_or_fileobj=p, path_in_repo=name, repo_id=DATA, repo_type="dataset")
    say(f"uploaded {name}, {os.path.getsize(p) / 1e9:.1f} GB in {time.time() - t0:.0f} s")


def without_test(src, dst):
    test = {l.strip() for l in open(os.path.join(DOTA, "dataset/val_split.txt")) if l.strip()}
    assert len(test) == 1402, len(test)
    ls = lambda p: subprocess.run(["tar", "-tf", p], check=True, capture_output=True, text=True).stdout.split("\n")[:-1]
    names = ls(src); drop = [n for n in names if os.path.splitext(os.path.basename(n))[0] in test]
    assert drop and len(drop) < len(names)
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(drop) + "\n")
    with open(src, "rb") as i, open(dst, "wb") as o:                 # one pass over the Drive file
        subprocess.run(["tar", "--delete", "--no-wildcards", "-T", f.name, "-f", "-"], stdin=i, stdout=o, check=True)
    left = ls(dst); assert left == [n for n in names if n not in set(drop)], "the reduced shard is wrong"
    say(f"{os.path.basename(dst)}: {len(left)} files kept, {len(drop)} test videos left out")


def push():
    from pick_checkpoint import main as pick
    private(); d = os.path.join(DRIVE, "data"); have = sizes()
    need = [FULL % k for k in range(4)] + [f"cap_256.{g}.tar" for g in GROUPS] + ["cap_256.ok"]
    miss = [n for n in need if not os.path.exists(os.path.join(d, n))]
    if miss:
        sys.exit(f"missing on Drive: {miss}")
    if pick(os.path.join(DRIVE, "outputs/oneshot", NAME)) or not os.path.exists(os.path.join(DRIVE, "outputs/oneshot", NAME, "checkpoints/last.pth")):
        sys.exit("no usable checkpoint on Drive")
    push_run(DRIVE)                                                  # small and most important: first
    for k in (0, 1):
        src, old, new = os.path.join(d, FULL % k), FULL % k, SMALL % k
        if new in have:
            say("already there:", new); continue
        tmp = os.path.join(tempfile.gettempdir(), new); without_test(src, tmp)
        if old in have:                                              # the same file is on Drive: give its space back before the upload
            assert have[old] == os.path.getsize(src), f"{old} differs between Drive and Hugging Face"
            api.permanently_delete_lfs_files(DATA, [f for f in api.list_lfs_files(DATA, repo_type="dataset") if f.filename == old], repo_type="dataset")
            say("removed from Hugging Face (kept on Drive):", old)
        upload(tmp, new); os.remove(tmp)
    for n in [FULL % 2, FULL % 3] + [f"cap_256.{g}.tar" for g in GROUPS]:
        p = os.path.join(d, n)
        if have.get(n) == os.path.getsize(p):
            say("already there:", n)
        else:
            upload(p, n)
    now = sizes(); miss = [n for n in SHARDS + [f"cap_256.{g}.tar" for g in GROUPS] if n not in now]
    if miss:
        sys.exit(f"still missing on Hugging Face: {miss}")
    say(f"A224 PUSH OK: {sum(v or 0 for v in now.values()) / 1e9:.1f} GB of data")


def pull_data(vad):
    private(); os.makedirs(os.path.join(vad, "data"), exist_ok=True); os.makedirs(DOTA, exist_ok=True)
    get = lambda n, to: hf_hub_download(DATA, n, repo_type="dataset", local_dir=to, token=TOKEN)

    def shard(n):
        p = get(n, os.path.join(DOTA, "_dl")); subprocess.run(["tar", "-xf", p, "-C", DOTA], check=True); os.remove(p); say("unpacked", n)
    with ThreadPoolExecutor(2) as ex:                                # two at a time: disk space
        list(ex.map(shard, SHARDS))
    for g in GROUPS:
        get(f"cap_256.{g}.tar", os.path.join(vad, "data"))
    from src.jpeg_cache import open_video
    c = os.path.join(DOTA, "cache_256"); ix = json.load(open(os.path.join(c, "index.json"))); bad = []
    want = [l.strip() for l in open(os.path.join(DOTA, "dataset/train_split.txt")) if l.strip()]      # official train = our train + val
    for v in want:
        try:
            ok = open_video(c, v).shape == (ix["videos"][v]["num_frames"], 256, 256, 3)
        except Exception:
            ok = False
        if not ok:
            bad.append(v)
    say(f"DoTA train + val: {len(want)} videos, {len(bad)} missing or damaged {bad[:5]}")
    if bad or len(want) != 3275:
        sys.exit(1)
    open(os.path.join(DOTA, ".cache_256_ready"), "w").close(); open(os.path.join(vad, "data/cap_256.ok"), "w").close()


def push_run(vad):
    run = os.path.join(vad, "outputs/oneshot", NAME)
    if not os.path.exists(os.path.join(run, "checkpoints/last.pth")):
        sys.exit(f"no last.pth in {run}")
    with tempfile.TemporaryDirectory() as t:                         # a copy: the trainer keeps writing
        s = os.path.join(t, "run"); shutil.copytree(run, s, ignore=shutil.ignore_patterns("backup_*", "*.tmp*"))
        api.upload_folder(folder_path=s, path_in_repo=NAME, repo_id=RUN, repo_type="model", commit_message="sync")
    try:
        api.super_squash_history(RUN, repo_type="model")             # old checkpoints would fill the quota
    except Exception as e:
        say("history not squashed:", repr(e)[:200])
    try:
        drop_old()
    except Exception as e:
        say("old checkpoints not removed:", repr(e)[:200])
    say("run saved on Hugging Face")


def drop_old():
    """Overwritten versions of THIS run's last.pth and best.pth keep counting against the 100 GB until deleted for good. Files in use are never touched."""
    use = {f.lfs.sha256 for b in api.list_repo_refs(RUN, repo_type="model").branches for f in api.list_repo_tree(RUN, recursive=True, revision=b.name, repo_type="model") if getattr(f, "lfs", None)}
    old = [f for f in api.list_lfs_files(RUN, repo_type="model") if f.filename in (f"{NAME}/checkpoints/last.pth", f"{NAME}/checkpoints/best.pth") and f.file_oid not in use]
    if use and old:
        api.permanently_delete_lfs_files(RUN, old, rewrite_history=False, repo_type="model"); say(f"{len(old)} overwritten checkpoints removed")


def pull_run(vad):
    private()
    if not api.file_exists(RUN, f"{NAME}/checkpoints/last.pth", repo_type="model"):
        if NAME == "dota_cap_a3" or NAME.startswith(("control_", "ablation_")):
            return say("new run: nothing on Hugging Face yet")
        sys.exit("no checkpoint on Hugging Face: run `push` first")
    t = os.path.join(vad, "_dl"); snapshot_download(RUN, repo_type="model", allow_patterns=f"{NAME}/*", local_dir=t, token=TOKEN)
    shutil.copytree(os.path.join(t, NAME), os.path.join(vad, "outputs/oneshot", NAME), dirs_exist_ok=True); shutil.rmtree(t); say("run restored")


def loop(vad):
    p = os.path.join(vad, "outputs/oneshot", NAME, "checkpoints/last.pth"); seen = os.path.getmtime(p) if os.path.exists(p) else None
    while True:
        time.sleep(60)
        try:
            m = os.path.getmtime(p) if os.path.exists(p) else None
            if m != seen:
                time.sleep(30); push_run(vad); seen = m              # the epoch's line in the log comes just after last.pth
        except (Exception, SystemExit) as e:
            say("not saved, trying again:", repr(e)[:300])


if __name__ == "__main__":
    c, *r = sys.argv[1:]
    {"push": push, "pull-data": pull_data, "pull-run": pull_run, "push-run": push_run, "loop": loop}[c](*r)
