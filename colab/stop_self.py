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
print(f"[stop_self] kernel {cf}: releasing this VM in 5 s (Ctrl-C to cancel)", flush=True)
time.sleep(5)
kc = BlockingKernelClient(connection_file=cf)
kc.load_connection_file()
kc.start_channels()
kc.execute("from google.colab import runtime; runtime.unassign()")
time.sleep(30)  # the VM normally disappears before this returns
print("[stop_self] still alive after 30 s: unassign may have failed", flush=True)
