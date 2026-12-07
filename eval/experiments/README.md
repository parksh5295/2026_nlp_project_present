# eval/experiments

보고서에서 안 돌렸던 실험 다시 돌릴 때 쓰는 스크립트.

| 실험 | 스크립트 |
|------|----------|
| 시드·온도·환경 기록 | `write_run_manifest.py` |
| 장애 내성 (판정) | `run_fault_tolerance_judge.py` → `judge_llm.py` |
| 확장 평가셋 ~574 | `run_expanded_pool.py` → cache → fit |
| 공개 VLM 추출 | `run_open_vlm_extract.py` |
| **데이터 충분성 (§5.5 / §9.4)** | 상위 `eval/year_*.py` (아래) |

## Verification of data sufficiency (`eval/year_*.py`)

학습 연도 선별 가정: 같은 체제 연도는 이 시스템이 읽는 피처에서 거의 같고, 늘려도 이득이 없다.

| 스크립트 | 비용 | 필요 캐시 | 기대 |
|----------|------|-----------|------|
| `eval/year_probe.py` | ✅ 0원 | `data/pool.jsonl` (+이미지면 파일) | 조판/skeleton으로 연도 이진 분류 ≈ 우연 (채널 진단용; 주실험 아님) |
| `eval/year_probe_fields.py` | ✅ 0원 | `extracts_frozen_v14.jsonl` + `frozen_eval.jsonl` | 양성 CSAT vs CPA → AUC≈1; 연도 쌍 → 우연 초과 없음 (`StratifiedGroupKFold`+OOF AUC) |
| `eval/year_transfer_ablation.py` | ✅ 0원 (캐시 있을 때) | `extracts_train_T3V6.jsonl` + frozen v14 | CSAT 2022 / 2026 / 둘 다 → frozen **0.983** 동점 |

```bash
# A' 추출 필드 프로브 (권장)
python eval/year_probe_fields.py --modality all --n-perm 1000 --n-seeds 5

# B 연도 전이 (2022 / 2026 / both)
python eval/year_transfer_ablation.py \
  --train-items data/train_sample_300.jsonl \
  --train-cache .factchat_cache/extracts_train_T3V6.jsonl \
  --eval-items data/frozen_eval.jsonl \
  --eval-cache .factchat_cache/extracts_frozen_v14.jsonl \
  --csat-years 2022 --out-dir /tmp/year_ablation/2022
# --csat-years 2026 및 2022,2026 반복

# 조판 연도 프로브 (보조; 체제 변화는 조판에 안 찍힘)
python eval/year_probe.py --data data/pool.jsonl --years 2025,2026 --mode both --balance
```

**2021-only 행 (교차 체제):** train 캐시에 kice_2021이 없으면 💰 `cache_extracts`로 `data/train_ablation_2021.jsonl`을 채운 뒤 같은 ablation을 `--csat-years 2021`로 실행. 측정값 예: frozen **0.977** (2022의 0.983 대비 −2/300, 오답 집합 이동).

```bash
python eval/experiments/write_run_manifest.py --tag smoke --seed 0 --temperature 0
export FACTCHAT_TEMPERATURE=0   # FactChat 호출 온도 고정할 때
```

장애 내성:

```bash
python eval/experiments/run_fault_tolerance_judge.py --level all \
  --cache .factchat_cache/extracts_frozen_v14.jsonl
python eval/judge_llm.py --responses .factchat_cache/fault_B_responses.jsonl \
  --out .factchat_cache/fault_B_judge.jsonl
```

확장 풀:

```bash
python eval/experiments/run_expanded_pool.py
# recipe의 next_paid_steps 대로 cache_extracts → fit_eval
# 574 미달이면 holdout 동기화 또는 --extra
```

공개 VLM:

```bash
export OPENAI_BASE_URL=…
export OPENAI_API_KEY=…
python eval/experiments/run_open_vlm_extract.py --model <vlm-id> --limit 5
```
