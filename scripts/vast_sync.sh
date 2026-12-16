#!/usr/bin/env bash
# Laptop side of a Vast.ai run (see ../VAST_HOWTO.md).
#
#   bash scripts/vast_sync.sh push IP PORT    copy code + data to /workspace/ua-court-pseudonymizer and start the run
#   bash scripts/vast_sync.sh pull IP PORT    every 3 min copy predictions + log to runs/<date>/; when the run has finished,
#                                             copy the models too and print FINAL COPY DONE
#                                             (run in the background: caffeinate -dimsu bash scripts/vast_sync.sh pull IP PORT)
#   bash scripts/vast_sync.sh status IP PORT  last log lines and GPU memory / load
#
# Nothing here destroys the machine: destroy it by hand (Vast console) after FINAL COPY DONE
# and after checking runs/<date>/preds locally.
# STAGES="..." before push runs only some stages of scripts/vast_experiments.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
MODE=$1 IP=$2 PORT=$3
KEY=$HOME/.ssh/vast_key
SSH="ssh -i $KEY -p $PORT -o BatchMode=yes -o ConnectTimeout=20 -o StrictHostKeyChecking=accept-new"
HOST=root@$IP
REMOTE=/workspace/ua-court-pseudonymizer
quiet() { grep -v -e Welcome -e 'Have fun' -e 'AI agents' || true; }   # drop the Vast login banner

case $MODE in
push)
  # code, synthetic data and the evaluator; no venvs, git history, organizers' parquet or old artifacts
  rsync -az -e "$SSH" --exclude='.git/' --exclude='.venv*/' --exclude='__pycache__/' --exclude='artifacts/' \
    --exclude='runs/' --exclude='data/train/' --exclude='baselines/' --exclude='preds/' \
    ./ "$HOST:$REMOTE/"
  # the run, then the .finished mark (also after a crash)
  $SSH "$HOST" "cd $REMOTE && rm -f /workspace/.finished && \
    tmux new -d -s exp 'XLMR_VERSIONS=\"${XLMR_VERSIONS:-v2 v1}\" STAGES=\"${STAGES:-xlmr external gliner_ft opf_ft}\" bash scripts/vast_experiments.sh 2>&1 | tee exp.log; touch /workspace/.finished' && \
    tmux ls" 2>&1 | quiet
  ;;
pull)
  DEST=runs/$(date +%Y%m%d-%H%M)
  mkdir -p "$DEST"
  echo "copying to $DEST"
  ERR=$DEST/rsync_errors.log
  sync_small() {  # predictions, logs, json, the official test file: small, copied every 3 min
    rsync -az --partial --timeout=120 -e "$SSH" --include='preds/***' --include='exp.log' --include='data/' --include='data/test/***' \
      --include='baselines/' --include='baselines/*/' --include='baselines/*/*.json' \
      --exclude='*' "$HOST:$REMOTE/" "$DEST/" 2>>"$ERR" || { echo "$(date) rsync (small) failed, see $ERR"; return 1; }
  }
  sync_models() {  # selected / fine-tuned models (GBs): only once, after the run, never blocking the small copy
    rsync -az --partial --timeout=300 -e "$SSH" --include='baselines/' --include='baselines/*/' \
      --include='baselines/*/selected/***' --include='baselines/*/final/***' --include='baselines/opf_ft/***' \
      --exclude='*' "$HOST:$REMOTE/" "$DEST/" 2>>"$ERR" || { echo "$(date) rsync (models) failed, see $ERR"; return 1; }
  }
  sync_once() { sync_small; }
  while true; do
    sync_once || true
    if $SSH "$HOST" 'test -f /workspace/.finished' 2>/dev/null; then
      for i in $(seq 60); do sync_small && break; sleep 30; done   # retry up to 30 min until the predictions are here
      for i in 1 2 3 4 5; do sync_models && break; sleep 30; done
      if grep -q "ALL DONE" "$DEST/exp.log" 2>/dev/null; then
        echo "$(date) FINAL COPY DONE: $DEST (check it, then destroy the machine by hand)"
      else
        echo "$(date) RUN CRASHED (no ALL DONE): see $DEST/exp.log; the machine is still running"
      fi
      break
    fi
    sleep 180
  done
  ;;
status)
  $SSH "$HOST" "tr '\r' '\n' < $REMOTE/exp.log | grep -E '^===|it\]|Traceback|Error|DONE|F1|score' | tail -8; \
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader" 2>&1 | quiet
  ;;
*) echo "usage: $0 push|pull|status IP PORT"; exit 1 ;;
esac
