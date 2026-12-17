#!/usr/bin/env bash
# All experiments of round 2 on one rented GPU (Vast.ai, image vastai/pytorch).
#
#   xlmr      XLM-R trained on synthetic v2 and v1, predictions on every internal split
#   xlmr_v3   XLM-R trained on v3 = v2 train + hard name shapes (scripts/build_train_hard.py)
#   external  existing models zero-shot: OpenAI Privacy Filter, knowledgator GLiNER-PII (base, large, stream), pii-ua
#   gliner_ft knowledgator/gliner-pii-base-v1.0 fine-tuned on our v2 train
#   opf_ft    openai/privacy-filter fine-tuned on our v2 train (needs a >= 48 GB GPU)
#
# Official test: only RAW predictions are written (no scoring). Scoring happens once, locally, with --final,
# after every choice below is fixed. Label mappings / thresholds of external models are chosen on dev only.
#
# Code and data come from the laptop by rsync (scripts/vast_sync.sh push), results go back the same way
# (scripts/vast_sync.sh pull): nothing needs GitHub or Hugging Face write access. With HF_TOKEN set, every stage is
# also uploaded to the HF artifacts repo. On the machine:
#   cd /workspace/ua-court-pseudonymizer
#   tmux new -d -s exp "bash scripts/vast_experiments.sh 2>&1 | tee exp.log; touch /workspace/.finished"
#
# STAGES="external gliner_ft" to run a subset (setup always runs).
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -f /venv/main/bin/activate ]; then source /venv/main/bin/activate; fi   # python + CUDA torch of the image

REPO=${HF_REPO:-ua-court-pseudonymizer/ua-court-pseudonymizer-artifacts}
STAGES=${STAGES:-"xlmr external gliner_ft opf_ft"}
SPLITS="dev test_a test_b test_c"
EXT=.venv-ext/bin/python
has() { [[ " $STAGES " == *" $1 "* ]]; }
upload() { if [ -n "${UPLOAD_HF:-}" ] && [ -n "${HF_TOKEN:-}" ]; then hf upload "$REPO" "$1" "$2" --repo-type dataset --commit-message "$3" || echo "upload failed: $1"; fi; }   # opt-in: Vast images may carry a foreign HF_TOKEN
stamp() { echo "=== $(date '+%F %T') $*"; }

# every stage runs in its own process: a failing stage is reported and the next one still runs
if [ -z "${VAST_CHILD:-}" ]; then
  VAST_CHILD=1 ALL_STAGES="$STAGES" STAGES=none bash "$0"   # setup only; if it fails, nothing else runs
  for st in $STAGES; do
    VAST_CHILD=1 SKIP_SETUP=1 STAGES=$st bash "$0" || stamp "FAILED: stage $st (traceback above), going on"
  done
  stamp "ALL DONE"
  exit 0
fi

# ------------------------------------------------------------------ setup
if [ -z "${SKIP_SETUP:-}" ]; then
stamp setup
nvidia-smi --query-gpu=name,memory.total --format=csv
pip install -q -r requirements.txt gdown   # hf CLI comes with huggingface_hub (needed only with HF_TOKEN)
python -c "import torch; assert torch.cuda.is_available(), 'CUDA not available'; print('torch', torch.__version__, torch.cuda.get_device_name(0))"
# second environment: own transformers 5.x / gliner / opf; the image's CUDA torch is reached through a .pth file
# (a venv made from /venv/main with --system-site-packages would see the base interpreter, not /venv/main)
needs_ext=no
for st in external gliner_ft opf_ft; do [[ " ${ALL_STAGES:-$STAGES} " == *" $st "* ]] && needs_ext=yes; done
if [ "$needs_ext" = yes ]; then
if [ ! -x "$EXT" ]; then
  python -m venv .venv-ext
  main_site=$(python -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  ext_site=$($EXT -c "import sysconfig; print(sysconfig.get_paths()['purelib'])")
  echo "$main_site" > "$ext_site/_venv_main.pth"   # appended after the venv's own site-packages: its packages win
fi
$EXT -m pip install -q -r requirements-external.txt
$EXT -c "import torch, transformers; assert torch.cuda.is_available(); print('ext: torch', torch.__version__, 'transformers', transformers.__version__)"
fi

for f in data/synthetic/{train,dev,test_a,test_b,test_c}.jsonl data/synthetic_v1/train.jsonl data/evaluate.py; do
  test -f "$f" || { echo "missing $f: run scripts/vast_sync.sh push from the laptop"; exit 1; }
done
# official test (public challenge folder of the organizers), raw predictions only
if [ ! -f data/test/court_cases.jsonl ]; then
  gdown --folder "https://drive.google.com/drive/folders/1T7Ub_6xuS5zwP5LioX745dnfQ5JrGkEg" -O data/_organizers
  mkdir -p data/test && cp "$(find data/_organizers -name court_cases.jsonl | head -1)" data/test/
fi
python scripts/verify_synthetic_data.py
fi

# ------------------------------------------------------------------ XLM-R (ours)
train_xlmr() {  # version: v1 / v2 / v3 (v3 = v2 train + hard name shapes, scripts/build_train_hard.py)
  local v=$1 data=data/synthetic_$1 out=baselines/ner_xlm_roberta_$1
  [ "$v" = v2 ] && data=data/synthetic
  stamp "XLM-R: train on $v"
  if [ -f "$out/selected/model.safetensors" ] && [ -f "$out/training_log.json" ]; then
    echo "$out/selected exists (finished training of an earlier run): skipping training"
  else
  python scripts/ner_baseline.py train --data-dir "$data" --output-dir "$out" \
    --seed 42 --epochs 3 --batch-size 8 --gradient-accumulation 2 --learning-rate 2e-5 \
    --weight-decay 0.01 --max-length 256 --stride 128 --log-every 500
  fi
  for ev in v2 v1; do
    evdata=data/synthetic; [ "$ev" = v1 ] && evdata=data/synthetic_v1
    [ "$v" = v3 ] && [ "$ev" = v1 ] && continue   # v3 is compared on the v2 tests and test_c only
    for split in $SPLITS; do
      [ -f "$evdata/$split.jsonl" ] || continue
      python scripts/ner_baseline.py infer --split "$split" --data-dir "$evdata" --checkpoint "$out/selected" \
        --output "preds/train_$v/eval_$ev/$split.jsonl" --raw-output "preds/train_$v/eval_$ev/$split.raw.jsonl"
    done
  done
  # official: raw model spans + hybrid output, NOT scored here
  python scripts/ner_baseline.py infer --split official --checkpoint "$out/selected" \
    --output "preds/train_$v/official/official.jsonl" --raw-output "preds/train_$v/official/official.raw.jsonl"
  rm -rf "$out"/epoch-*
  upload "$out" "models/ner_xlm_roberta_$v" "XLM-R trained on synthetic $v"
  upload "preds/train_$v" "preds/train_$v" "Predictions of the $v-trained XLM-R"
}
if has xlmr; then for v in ${XLMR_VERSIONS:-v2 v1}; do train_xlmr "$v"; done; fi   # XLMR_VERSIONS="v1": skip v2
if has xlmr_v3; then
  test -f data/synthetic_v3/train.jsonl || { echo "missing data/synthetic_v3: run scripts/build_train_hard.py and push"; exit 1; }
  train_xlmr v3
fi

# ------------------------------------------------------------------ external models: predict, select on dev, apply
run_external() {  # name system model
  local name=$1 sys=$2 model=$3 dir=preds/ext/$1
  stamp "external: $name ($sys $model)"
  for split in $SPLITS; do
    $EXT scripts/external_models.py predict --system "$sys" ${model:+--model "$model"} \
      --truth "data/synthetic/$split.jsonl" --out "$dir/$split.raw.jsonl"
  done
  $EXT scripts/external_models.py predict --system "$sys" ${model:+--model "$model"} \
    --truth data/test/court_cases.jsonl --out "$dir/official.raw.jsonl"
  $EXT scripts/external_models.py select --system "$sys" --truth data/synthetic/dev.jsonl \
    --raw "$dir/dev.raw.jsonl" --config-out "$dir/config.json"
  for split in $SPLITS; do
    $EXT scripts/external_models.py apply --config "$dir/config.json" --truth "data/synthetic/$split.jsonl" \
      --raw "$dir/$split.raw.jsonl" --out "$dir/$split.jsonl"
    $EXT scripts/external_models.py apply --config "$dir/config.json" --truth "data/synthetic/$split.jsonl" \
      --raw "$dir/$split.raw.jsonl" --out "$dir/$split.hybrid.jsonl" --hybrid
  done
  upload "$dir" "$dir" "External baseline $name"
}

if has external; then
  run_external opf_zeroshot opf ""
  run_external gliner_pii_base gliner knowledgator/gliner-pii-base-v1.0
  run_external gliner_pii_large gliner knowledgator/gliner-pii-large-v1.0
  run_external gliner_stream_pii gliner knowledgator/gliner-stream-pii-v1.0
  run_external pii_ua pii-ua illia-dagil/pii-ua
fi

# ------------------------------------------------------------------ fine-tuned external architectures
if has gliner_ft; then
  stamp "fine-tune GLiNER-PII base on v2"
  $EXT scripts/gliner_finetune.py --base knowledgator/gliner-pii-base-v1.0 --data-dir data/synthetic \
    --output-dir baselines/gliner_pii_base_ft --max-steps 6000 --batch-size 8
  run_external gliner_pii_base_ft gliner baselines/gliner_pii_base_ft/final
  upload baselines/gliner_pii_base_ft/final models/gliner_pii_base_ft "GLiNER-PII base fine-tuned on synthetic v2"
fi

if has opf_ft; then
  stamp "fine-tune OpenAI Privacy Filter on v2"
  $EXT scripts/opf_data.py --data-dir data/synthetic --out-dir data/opf
  .venv-ext/bin/opf train data/opf/train.jsonl --validation-dataset data/opf/dev.jsonl \
    --label-space-json data/opf/label_space.json --output-dir baselines/opf_ft --device cuda \
    --n-ctx 2048 --epochs 2 --batch-size 4 --grad-accum-steps 4 --learning-rate 2e-5 --overwrite-output
  run_external opf_ft opf baselines/opf_ft
  upload baselines/opf_ft models/opf_ft "OpenAI Privacy Filter fine-tuned on synthetic v2"
fi

stamp "stage $STAGES done"
