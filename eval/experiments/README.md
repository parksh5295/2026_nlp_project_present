# eval/experiments

보고서에서 안 돌렸던 실험 다시 돌릴 때 쓰는 스크립트.

| 실험 | 스크립트 |
|------|----------|
| 시드·온도·환경 기록 | `write_run_manifest.py` |
| 장애 내성 (판정) | `run_fault_tolerance_judge.py` → `judge_llm.py` |
| 확장 평가셋 ~574 | `run_expanded_pool.py` → cache → fit |
| 공개 VLM 추출 | `run_open_vlm_extract.py` |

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
