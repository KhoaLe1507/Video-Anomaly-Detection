"""Release THIS Colab VM from inside it (stops compute-unit billing), even when your PC is off.

google.colab.runtime.unassign() only works inside the notebook kernel, so this connects to the
running Colab kernel with jupyter_client and executes it there.
    python colab/stop_self.py            # used by train.sh / setup_data.sh with AUTO_STOP=1
"""
import glob, os, sys, time

from jupyter_client import BlockingKernelClient

files = glob.glob("/root/.local/share/jupyter/runtime/kernel-*.json") + glob.glob("/tmp/kernel-*.json") \
    + glob.glob("/datalab/**/kernel-*.json", recursive=True)
if not files:
    sys.exit("no Colab kernel connection file found; stop from your PC instead: colab stop -s <session>")
cf = max(files, key=os.path.getmtime)
t_hold = time.time()
while os.path.exists("/content/.hold_vm") and time.time() - t_hold < 3 * 3600:  # set by colab/save_raw.sh
    print("[stop_self] /content/.hold_vm present: waiting for it to go away (max 3 h) ...", flush=True)
    time.sleep(60)
kc = BlockingKernelClient(connection_file=cf)
kc.load_connection_file()
kc.start_channels()
if os.path.isdir("/content/drive/MyDrive"):
    # Drive writes are uploaded asynchronously: unassigning right after a big write LOSES the file
    # (this is how a finished 22 GB cache_128.tar never reached Drive). Flush before releasing.
    print("[stop_self] flushing Google Drive uploads (can take a while for big files) ...", flush=True)
    t0 = time.time()
    reply = kc.execute_interactive("from google.colab import drive; drive.flush_and_unmount()",
                                   timeout=4 * 3600)
    status = reply["content"]["status"]
    print(f"[stop_self] drive flush: {status} after {time.time() - t0:.0f}s", flush=True)
    if status != "ok":
        sys.exit("[stop_self] Drive flush FAILED: NOT releasing the VM (data could be lost). "
                 "Check Drive, then stop from your PC: colab stop -s <session>")
print(f"[stop_self] kernel {cf}: releasing this VM in 5 s (Ctrl-C to cancel)", flush=True)
time.sleep(5)
kc.execute("from google.colab import runtime; runtime.unassign()")
time.sleep(30)  # the VM normally disappears before this returns
print("[stop_self] still alive after 30 s: unassign may have failed", flush=True)
