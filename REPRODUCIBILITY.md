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

## 4. 비용

| 항목 | 재현 |
|------|------|
| 캐시 잔존 하한 | ✅ `verify_report_numbers.py` |
| 누적 호출 합 | 보고서 내역 검산 |
