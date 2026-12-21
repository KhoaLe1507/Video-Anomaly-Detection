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

## A second Google account
`colab/acc.sh` keeps each extra account in its own HOME (`/home/dev/colab_accounts/<name>`): separate token, sessions and
logs, session name `vad-<name>`. The original account (plain `colab`, session `vad`) is not touched.
1. Original account, drive.google.com: share the folder `VAD` with the new account as **Editor**.
2. New account: *Shared with me* -> `VAD` -> Organize -> **Add shortcut** -> My Drive (keep the name `VAD`).
   `/content/drive/MyDrive/VAD` then works unchanged: same cache, same outputs, so training resumes.
3. New account: open colab.research.google.com once (accept the terms) and buy compute units.
4. In WSL, from the repo:
```bash
bash colab/acc.sh acc2 login            # once
bash colab/acc.sh acc2 check            # CPU VM: open the printed link, approve with the NEW account;
bash colab/acc.sh acc2 wait             # it is noticed by itself. Expect CHECK OK; the VM is released
GPU=A100 bash colab/acc.sh acc2 up      # A100: open the link, then `wait` (consent is per VM)
bash colab/acc.sh acc2 ssh --force -s vad-acc2 -- 'cd /content/Video-Anomaly-Detection && MAX_HOURS=5 bash colab/movad_queue.sh start'
bash colab/acc.sh acc2 stop -s vad-acc2 # if it did not release itself
```
- **Never train the same run on both accounts at once**: they write the same checkpoints. Start here only after the old
  VM is gone (`colab sessions`) and its files have reached Drive.
- The queue file lives on the VM, so a new VM starts from the default list. Finished runs are only scored again;
  an interrupted run continues from its last saved epoch.
- `pkill -f colab/up.sh` (in the runbook's `launch.sh`) would also kill this account's start-up. Do not use it then.
- SSH / VS Code host: `colab-acc2`.
