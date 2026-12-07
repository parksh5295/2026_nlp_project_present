# v18 보고서 실험 재현성

기준: `2026_NLP_Project_Report_v18.pdf`  
이 레포는 공개 재현용 스냅샷 (부모 트리와 별도 git).

| 기호 | 의미 |
|------|------|
| ✅ | 캐시/pred로 수치 재확인 (0원) |
| 💰 | API/모델 비용 있는 재실행 |
| 📦 | holdout 등 로컬 데이터 추가 필요 |
| 🔧 | 당시 미측정 → `eval/experiments/` 로 다시 돌림 |

---

## 1. 헤드라인 / 게이트·판정

| 항목 | 보고서 | 재현 | 방법 |
|------|--------|------|------|
| 제안 게이트 v13 `0.960` | 표 18 | ✅ | `models/stacker_T3.pred.csv` / T3V6 캐시 재적합 |
| 제안 판정 v13 `0.950` | 표 17 | 💰 | 응답 + `eval/judge_llm.py` |
| 제안 게이트 v14 `0.983` | 표 20 | ✅ | `run_proposed_frozen.py` + v14 캐시 |
| 제안 판정 v14 `0.973` | 표 20 | 💰 | judge |
| 기준선 v0 `0.557` | 표 17 | 💰 | `run_baseline_frozen.py` + judge |
| holdout v6 | 표 14 | 📦💰 | holdout 이미지 동기화 후 동일 파이프라인 |

## 2. Ablation / 운영점

| 항목 | 재현 | 방법 |
|------|------|------|
| 제거 실험 표 24 | ✅/💰 | `fit_eval_stacker_cached.py` + 분석 스크립트 |
| AUC/임계값 표 26–27 | ✅ | `verify_report_numbers.py --pred models/stacker_v14.pred.csv` |
| M2 uncertain-refuse 제거 | 💰 | `run_baseline_variant.py` + judge |

## 3. 당시 미측정 → 재실행

| 항목 | 상태 | 경로 |
|------|------|------|
| 시드 / temperature | 🔧 | `write_run_manifest.py`, `FACTCHAT_TEMPERATURE` |
| 장애 내성 판정 | 🔧 | `run_fault_tolerance_judge.py` → `judge_llm.py` |
| 확장 풀 ~574 | 🔧📦 | `run_expanded_pool.py` → cache → fit |
| 공개 VLM 추출 | 🔧💰 | `run_open_vlm_extract.py` |

커맨드: `eval/experiments/README.md`.

## 3b. 데이터 충분성 / 연도 선별 (§5.5 · §9.4)

가정: 같은 교육과정·형식 하의 연도는 내용만 다르고, 이 시스템이 읽는 피처에서는 거의 같다 → pool에 넣는 연도 선택이 그 가정에 의존했다.

| 실험 | 재현 | 스크립트 | 비고 |
|------|------|----------|------|
| 조판 연도 프로브 (채널 진단) | ✅ | `eval/year_probe.py` | CSAT/NONCSAT 조판 프로브와 같은 피처, 표적만 연도. 교차·동일 체제 모두 ≈우연 → **조판은 체제 채널이 아님** |
| 추출 필드 연도 프로브 | ✅ | `eval/year_probe_fields.py` | kNN 피처 제외, `StratifiedGroupKFold`+OOF **AUC**, 라벨 셔플 귀무. 양성(CSAT vs CPA) AUC≈1; 연도 쌍은 우연 초과 분리 없음. **폴드 mean accuracy(16%대)는 쓰지 말 것** |
| 연도 전이 ablation | ✅ | `eval/year_transfer_ablation.py` | train CSAT를 2022 / 2026 / 둘 다로 필터 → frozen 게이트 **0.983 동점** (예측 298/300 일치). **주장의 직접 증거** |
| 2021-only 전이 | 💰→✅ | 위 + `extracts_train_T3V6_plus_2021` | pool kice_2021 추출 후. 예: frozen **0.977** (−2/300), 오답 집합 이동 |

```bash
# 추출 필드 프로브 (권장, 0원)
python eval/year_probe_fields.py --modality all --n-perm 1000 --n-seeds 5

# 연도 전이 (0원; T3V6 train 캐시 필요)
python eval/year_transfer_ablation.py \
  --train-items data/train_sample_300.jsonl \
  --train-cache .factchat_cache/extracts_train_T3V6.jsonl \
  --eval-items data/frozen_eval.jsonl \
  --eval-cache .factchat_cache/extracts_frozen_v14.jsonl \
  --csat-years 2022 \
  --out-dir /tmp/year_ablation/2022
```

해석 요약: **같은 분포(같은 체제 연도)를 늘리는 것은 무효**(B). 성능이 움직인 확장은 **빈 영역을 메운 경우**(예: 선지 없는 CSAT 변형, §7.13)에 한정. 평가셋 574 확장은 신뢰구간 폭 문제라 별축.

## 4. 비용

| 항목 | 재현 |
|------|------|
| 캐시 잔존 하한 | ✅ `verify_report_numbers.py` |
| 누적 호출 합 | 보고서 내역 검산 |
