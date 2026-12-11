# Colab A100 workflow (code locally, train on Colab, use it like a VM)

```
VS Code (Windows) --Remote-SSH--> Colab VM (A100)        ProxyCommand: Colab CLI in WSL
code:  local --git push--> GitHub --git pull--> /content/Video-Anomaly-Detection
data:  Kaggle -> VM (first time) -> Drive VAD/data/cache_128.tar -> VM local SSD (later sessions)
runs:  written straight to Drive VAD/outputs/  ->  survive a Colab reset, continue with --resume
```

The VM is ephemeral: only Drive and GitHub survive a session. Commit/push edits made on the VM.

## One-time setup (already done on this PC)
- WSL Ubuntu, user `dev`; Colab CLI (`uv tool install google-colab-cli --with keyrings.alt`, token stored in a file
  in the WSL home because WSL has no keyring); SSH key `~/.ssh/colab_ed25519` (Windows) = `~/.ssh/id_ed25519` (WSL).
- `~/.ssh/config` host `colab` on both Windows and WSL (ProxyCommand `colab ssh --proxy-mode -s vad`).
- Sign in once, in a WSL terminal: `colab sessions` (paste the OAuth code).
- Kaggle token: `kaggle.json` in `C:\Users\<you>\.kaggle\` (or Drive `VAD/secrets/`). Never commit it.

## Cost rules
A session bills **per hour while it exists, busy or idle** (A100 ~9.6 CU/h, 8-vCPU CPU VM ~0.26 CU/h).
- Data preparation needs no GPU: do it on a CPU VM (`GPU=CPU HIGHMEM=1 bash colab/up.sh`).
- `train.sh` and `setup_data.sh` release the VM themselves when done (`colab/stop_self.py`), even if your PC is off.
- Otherwise: `colab stop -s vad`. Check the balance with `colab usage`.

## Every session
```bash
wsl                                   # WSL terminal, then from the repo:
cd "/mnt/d/MyProgress/Kì 7/HM&UD/Code/Video-Anomaly-Detection"
bash colab/up.sh                      # A100 session "vad": Drive, Kaggle token, git pull, bootstrap
ssh colab                             # or VS Code: Remote-SSH -> colab -> open /content/Video-Anomaly-Detection
...
colab stop -s vad                     # stop paying when done
```

## On the VM
```bash
cd /content/Video-Anomaly-Detection
python colab/smoke_test.py                                            # GPU test, no data needed
tmux new -s data 'bash colab/setup_data.sh 2>&1 | tee data_setup.log'  # FIRST TIME ONLY (~1-1.5 h)
python -m src.preflight --mode checks                                 # needs the cache
bash colab/train.sh quick                                            # ~10 min real-data test run
bash colab/train.sh full                                             # full run; auto --resume after a reset
tmux attach -t train                                                 # watch (detach: Ctrl-b d)
```
Always train inside `tmux`: the SSH link can drop (Colab proxy tokens last 1 h); reconnect and `tmux attach`.
Single GPU, so plain `python -m ...` replaces `torchrun --nproc_per_node=2`.
