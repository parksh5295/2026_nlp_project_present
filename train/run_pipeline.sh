#!/usr/bin/env bash
# 수집 → tfidf → group-CV → encoder → doctor
# 사전: pip install -r requirements.txt
#       KMMLU-Pro는 브라우저에서 라이선스 수락 필요
# 사용: bash train/run_pipeline.sh
# 옵션: PER_SOURCE=400 SEED=0 EPOCHS=3 bash train/run_pipeline.sh
#       FORCE_HF_LOGIN=1 이면 토큰을 다시 물어봄
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

PER_SOURCE="${PER_SOURCE:-400}"
SEED="${SEED:-0}"
EPOCHS="${EPOCHS:-3}"
POOL="${POOL:-data/pool.jsonl}"
TRAIN_POOL="${TRAIN_POOL:-data/train_pool.jsonl}"
FROZEN="${FROZEN:-data/frozen_eval.jsonl}"
# HAE-RAE config별 독립 --per-source. casual / aihub_concept 은 기본 off
# (aihub_concept=고교 text_qa → 29/30 CSAT과 형식 누수).
# saningong(산인공 OpenAPI)은 DATAGO_KEY 필요 — 없으면 해당 출처만 스킵
# kice_2027 은 devset holdout (pool 금지). geomjeonggosi=AMBIGUOUS → 기본 off.
# 라벨 경계: docs/LABEL_BOUNDARY.md
# train = train_pool only. frozen_eval 은 절대 train에 넣지 말 것.
# NONCSAT 다양성: kmmlu/redux/gongmuwon 각 150 (전량 금지).
SOURCES="${SOURCES:-kice_2021,kice_2022,kice_2025,kice_2026,mopyeong_2026_09,saningong,cpa,kmmlu,kmmlu_redux,gongmuwon}"
DEFAULT_CAPS="--cap kmmlu=150 --cap kmmlu_redux=150 --cap gongmuwon=150"
CAPS="${CAPS:-$DEFAULT_CAPS}"
TRAIN_DATA=("$TRAIN_POOL")
EVAL_DATA=("$FROZEN")

step() { echo; echo "======== $* ========"; }

hf_whoami() {
  if command -v hf >/dev/null 2>&1; then
    hf auth whoami 2>/dev/null | head -1 || true
  elif command -v huggingface-cli >/dev/null 2>&1; then
    # stderr에 deprecation warning이 섞이므로 stdout만
    huggingface-cli whoami 2>/dev/null | head -1 || true
  fi
}

prompt_hf_token() {
  echo
  echo "[hf] gated 데이터셋(kmmlu_pro)용 Hugging Face 토큰이 필요합니다."
  echo "     1) 브라우저에서 라이선스 수락 (필수):"
  echo "        https://huggingface.co/datasets/LGAI-EXAONE/KMMLU-Pro"
  echo "     2) 아래에 Access Token 붙여넣기"
  echo
  read -r -s -p "[hf] Access Token: " token
  echo
  if [[ -z "$token" ]]; then
    echo "[hf] 토큰이 비어 있습니다. 중단합니다." >&2
    exit 1
  fi
  export HF_TOKEN="$token"
  if command -v hf >/dev/null 2>&1; then
    hf auth login --token "$token" || true
  elif command -v huggingface-cli >/dev/null 2>&1; then
    huggingface-cli login --token "$token" || true
  fi
  echo "[hf] token exported for this run"
}

ensure_hf_login() {
  if [[ "${SKIP_HF_LOGIN:-0}" == "1" ]]; then
    return 0
  fi

  # 캐시에 토큰이 있으면 자식 프로세스(env)에도 명시적으로 넘긴다.
  if [[ -z "${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}" ]]; then
    cached="$(python - <<'PY' 2>/dev/null || true
try:
    from huggingface_hub import get_token
    print(get_token() or "")
except Exception:
    print("")
PY
)"
    if [[ -n "$cached" ]]; then
      export HF_TOKEN="$cached"
      echo "[hf] using cached token (${HF_TOKEN:0:8}…)"
    fi
  else
    export HF_TOKEN="${HF_TOKEN:-$HUGGING_FACE_HUB_TOKEN}"
    echo "[hf] HF_TOKEN already set (${HF_TOKEN:0:8}…)"
  fi

  if [[ "${FORCE_HF_LOGIN:-0}" == "1" || -z "${HF_TOKEN:-}" ]]; then
    prompt_hf_token
  else
    who="$(hf_whoami)"
    if [[ -n "$who" && "$who" != *"Warning"* ]]; then
      echo "[hf] logged in as: $who"
    else
      echo "[hf] token present; whoami unclear — continuing"
    fi
  fi
}

ensure_hf_login

step "1/5 build_dataset → $POOL (sources=$SOURCES)"
# shellcheck disable=SC2086
python train/build_dataset.py --out "$POOL" --per-source "$PER_SOURCE" \
  --seed "$SEED" --sources "$SOURCES" --max-label-ratio "${MAX_LABEL_RATIO:-1.2}" $CAPS

step "1b/6 item-level image crops (not page PNGs)"
python train/build_pool_images.py --replace-images --csat 200 --noncsat 200 --seed "$SEED"

step "1c/6 frozen_eval + train_pool (doc_group split, SHA256)"
python train/make_frozen_eval.py --pool "$POOL" --seed "$SEED"
python eval/layout_probe.py --data "$FROZEN" --mode both || true

step "2/6 tfidf-only (train_pool only — no frozen leak)"
python train/train_encoder.py --tfidf-only --data "${TRAIN_DATA[@]}"

step "3/6 group-cv / LOSO on train_pool (fold=doc_group)"
python train/train_encoder.py --group-cv --data "${TRAIN_DATA[@]}"
python train/train_encoder.py --loso --data "${TRAIN_DATA[@]}"

step "4/6 encoder fine-tune (epochs=$EPOCHS)"
python train/train_encoder.py --data "${TRAIN_DATA[@]}" --epochs "$EPOCHS"

step "5/6 doctor / compare on frozen_eval"
python eval/doctor.py
echo "(eval) python eval/compare.py --devset ${EVAL_DATA[0]}"

echo
echo "done."
