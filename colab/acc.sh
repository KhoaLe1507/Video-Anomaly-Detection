#!/usr/bin/env bash
# Several Google accounts side by side. Run in WSL from the repo. The Colab CLI keeps token, sessions and logs under
# $HOME, so every extra account gets its own HOME; the original account (plain `colab`, session "vad") is never touched.
#   bash colab/acc.sh acc2 setup          # create the isolated HOME (no sign-in)
#   bash colab/acc.sh acc2 login          # sign in once, interactive
#   bash colab/acc.sh acc2 check          # CPU VM: is the shared VAD folder visible, readable and writable? then release it
#   GPU=A100 bash colab/acc.sh acc2 up    # like colab/up.sh, in the background; prints the Drive consent link
#   bash colab/acc.sh acc2 wait           # wait for the result; the approved link is noticed by itself (check and up)
#   bash colab/acc.sh acc2 log            # output of the last check / up
#   bash colab/acc.sh acc2 usage|sessions|stop -s vad-acc2|ssh -s vad-acc2 -- CMD     # any other colab command
set -euo pipefail
ACC=${1:?usage: acc.sh <account name> <command>}; CMD=${2:?command missing}; shift 2
[[ $ACC =~ ^[a-z0-9]+$ ]] || { echo "account name: lowercase letters and digits only"; exit 1; }
SELF=$(readlink -f "$0"); REPO=$(dirname "$(dirname "$SELF")")
REAL=$(getent passwd "$(id -u)" | cut -d: -f6)
export HOME=$REAL/colab_accounts/$ACC SESSION=vad-$ACC BROWSER=true
export PATH="$HOME/.local/bin:$REAL/.local/bin:$PATH"
unset XDG_CONFIG_HOME XDG_DATA_HOME
LOG=$HOME/up.log; PIDF=$HOME/up.pid
clean() { sed 's/\x1b\[[0-9;]*m//g' "$LOG" | grep -v accounts.google.com | grep -v '^\s*$' | tail -n "${1:-25}"; }

# mount_drive <session> <seconds>: the first link stays valid for this VM, so just retry until the consent has landed
mount_drive() {
  local end=$(( $(date +%s) + $2 ))
  while [ "$(date +%s)" -lt $end ]; do
    timeout 240 colab drivemount -s "$1" < <(sleep 15; echo) || true
    colab ssh --force -s "$1" -- 'test -d /content/drive/MyDrive' </dev/null && { echo "DRIVE MOUNTED"; return 0; }
    sleep 5
  done
  echo "Drive NOT mounted within $2 s"; return 1
}

# start <command...>: run detached, then print the consent link
start() {
  if [ -f "$PIDF" ] && kill -0 "$(cat "$PIDF")" 2>/dev/null; then echo "already running (see: log)"; exit 1; fi
  : > "$LOG"
  nohup setsid bash -c 'echo $$ > "$1"; l=$2; shift 2; "$@" > "$l" 2>&1 </dev/null; echo "[acc] finished rc=$?" >> "$l"' \
    _ "$PIDF" "$LOG" "$@" >/dev/null 2>&1 &
  for _ in $(seq 180); do grep -qE "accounts.google.com|DRIVE MOUNTED|\[acc\] finished" "$LOG" && break; sleep 3; done
  clean; echo "LINK (approve with the account $ACC; then: acc.sh $ACC wait):"
  grep -o 'https://accounts.google.com[^ ]*' "$LOG" | head -1 || echo "none yet, see: acc.sh $ACC log"
}

[ "$CMD" = setup ] || [ -d "$HOME/.config/colab-cli" ] || { echo "run first: acc.sh $ACC setup"; exit 1; }
case $CMD in up|check) [ -s "$HOME/.local/share/python_keyring/keyring_pass.cfg" ] || { echo "not signed in: acc.sh $ACC login"; exit 1; } ;; esac
case $CMD in
  setup)
    mkdir -p "$HOME/.config/colab-cli" "$HOME/.config/python_keyring" "$HOME/.local/bin"; chmod 700 "$REAL/colab_accounts" "$HOME"
    cp "$REAL/.config/python_keyring/keyringrc.cfg" "$HOME/.config/python_keyring/"
    ln -sfn "$REAL/.ssh" "$HOME/.ssh"; ln -sfn "$REAL/.local/bin/colab" "$HOME/.local/bin/colab"
    echo "ready: $HOME, session name $SESSION" ;;
  login)   colab sessions && colab usage ;;
  up)      start bash "$SELF" "$ACC" _up ;;
  check)   start bash "$SELF" "$ACC" _check ;;
  wait)
    for _ in $(seq 110); do grep -qE "\[acc\] finished" "$LOG" && break; sleep 5; done   # about 9 min; call again if needed
    clean ;;
  log)     clean 40 ;;
  _check)
    S=$SESSION-check
    trap 'rc=$?; colab stop -s "$S" </dev/null || echo "STOP FAILED: run acc.sh '"$ACC"' stop -s $S"; [ $rc = 0 ] && echo "CHECK OK" || echo "CHECK FAILED"' EXIT
    trap 'exit 130' INT TERM HUP
    colab new -s "$S"
    mount_drive "$S" "${DRIVE_WAIT:-1800}"
    colab ssh --force -s "$S" -- 'set -e; D=/content/drive/MyDrive/VAD
      test -d $D || { echo "MyDrive/VAD not found: share the folder and add the shortcut to My Drive"; exit 1; }
      n=$(stat -Lc %s $D/data/cache_128.tar); echo "cache_128.tar $n bytes"; test "$n" = 23484774400
      head -c 50000000 $D/data/cache_128.tar | wc -c
      t=$D/outputs/.write_test_$$; echo ok > $t; cat $t; rm $t
      echo "outputs:"; ls -la $D/outputs $D/outputs/movad_scratch 2>/dev/null || true
      tail -n 5 $D/outputs/movad_scratch/queue.log 2>/dev/null || true; df -h /content/drive | tail -1' </dev/null ;;
  _up)     # session and Drive here, the rest in up.sh, which reuses both
    colab status -s "$SESSION" >/dev/null 2>&1 && { echo "session $SESSION already exists: stop it first"; exit 1; }
    trap 'rc=$?; [ $rc = 0 ] || { echo "up failed: stopping $SESSION"; colab stop -s "$SESSION" </dev/null; }' EXIT
    trap 'exit 130' INT TERM HUP
    extra=(); [ "${HIGHMEM:-0}" = 1 ] && extra=(--high-mem); [ "${GPU:-A100}" = CPU ] || extra+=(--gpu "${GPU:-A100}")
    ok=0; for i in 1 2 3 4 5; do colab new -s "$SESSION" "${extra[@]}" && { ok=1; break; }; echo "allocation failed, $i/5"; sleep 60; done
    [ $ok = 1 ] || exit 1
    mount_drive "$SESSION" "${DRIVE_WAIT:-600}"
    bash "$REPO/colab/up.sh" ;;
  *)       exec colab "$CMD" "$@" ;;
esac
