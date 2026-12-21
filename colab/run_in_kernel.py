"""Run a script as a normal cell of THIS VM's Colab kernel, then flush Drive and release the VM. Returns at once.

    python colab/run_in_kernel.py colab/setup_dada.sh dada_setup.log
The notebook itself is then busy with the job. A job in tmux leaves the kernel idle: such a CPU VM was reclaimed by Colab after
about 1.5 h on 2026-12-16 (cause not confirmed). The VM is kept if the Drive flush fails.
"""
import glob, os, sys, time

from jupyter_client import BlockingKernelClient

script, log = (os.path.abspath(p) for p in sys.argv[1:3])
files = glob.glob("/root/.local/share/jupyter/runtime/kernel-*.json") + glob.glob("/tmp/kernel-*.json") + glob.glob("/datalab/**/kernel-*.json", recursive=True)
assert files and os.path.exists(script), "no Colab kernel, or script not found"
kc = BlockingKernelClient(connection_file=max(files, key=os.path.getmtime)); kc.load_connection_file(); kc.start_channels(); kc.wait_for_ready(60)
kc.execute(f"""
import subprocess
with open({log!r}, "a") as f:
    print("exit code", subprocess.call(["bash", {script!r}], stdout=f, stderr=subprocess.STDOUT))
from google.colab import drive, runtime
drive.flush_and_unmount()
runtime.unassign()
""")
time.sleep(5); print("started in the kernel, log:", log)
