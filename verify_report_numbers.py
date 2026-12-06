#!/usr/bin/env python3
"""보고서 미검증 수치 확인 (v2).

v1 대비: 동률 집계 라벨 수정, items 조인으로 이미지 AUC/AP 산출, AP 추가.

  # v13(T3V6) pred
  python verify_report_numbers.py --pred models/stacker_T3.pred.csv \\
      --items data/frozen_eval.jsonl

  # v14 pred 를 새로 만들어 쓰려면 (T3 학습 설정과 동일 train, eval만 v14 캐시)
  python eval/fit_eval_stacker_cached.py \\
      --train-items data/train_sample_fit_v9.jsonl \\
      --train-cache .factchat_cache/extracts_train_T3V6.jsonl \\
      --eval-items  data/frozen_eval.jsonl \\
      --eval-cache  .factchat_cache/extracts_frozen_v14.jsonl \\
      --out models/stacker_v14.joblib --out-pred models/stacker_v14.pred.csv
  python verify_report_numbers.py --pred models/stacker_v14.pred.csv \\
      --items data/frozen_eval.jsonl
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import Counter
from pathlib import Path

USD_PROMPT, USD_COMPLETION = 0.15, 0.60  # csatgate/backends.py 기본 단가
BAR = "=" * 64


def load_items(path: Path) -> dict[str, dict]:
    if not path or not path.is_file():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[str(r["id"])] = r
    return out


def check_pred(pred: Path, items_path: Path) -> None:
    print(f"\n{BAR}\n[A] 운영점 수치  ({pred})\n{BAR}")
    if not pred.is_file():
        print("  없음 → eval/fit_eval_stacker_cached.py --out-pred 로 생성")
        return
    rows = list(csv.DictReader(pred.open(encoding="utf-8")))
    items = load_items(items_path)
    ps = [float(r["p_csat"]) for r in rows]
    ys = [1 if r["gold"] == "CSAT" else 0 for r in rows]
    modes = Counter(r.get("mode", "?") for r in rows)
    cnt = Counter(round(p, 6) for p in ps)

    gate = sum(v for k, v in modes.items() if k.startswith("gate"))
    tied_rows = sum(v for v in cnt.values() if v > 1)
    singles = sum(1 for v in cnt.values() if v == 1)

    print(f"  n = {len(rows)}   mode 분포 = {dict(modes)}")
    print(f"  >>> 게이트 강제   = {gate}/{len(rows)} = {gate/len(rows):.1%}      (\\gateForcedN)")
    print(f"  >>> 고유 p_csat   = {len(cnt)}                        (\\uniqueP)")
    print(f"      동률 참여 행  = {tied_rows}  (서로 다른 값 {len(cnt)-singles}개에 몰림)")
    print(f"      단독값 행     = {singles}")
    print(f"      최빈 p = {cnt.most_common(8)}")
    print("      ↑ 최빈값들이 stacker.py 의 게이트 상수(0.92/0.12/0.10/0.08/0.05)와")
    print("        일치하고 그 합이 게이트 경로 건수에 맞아야 한다.")

    try:
        from sklearn.metrics import roc_auc_score, average_precision_score
    except ImportError:
        print("  sklearn 없음 → AUC/AP 생략")
        return

    def band(sel, label):
        yy = [ys[i] for i in sel]
        pp = [ps[i] for i in sel]
        if len(set(yy)) < 2:
            print(f"  {label:6s}: 한 클래스뿐 → 정의 불가")
            return
        c = Counter(round(x, 6) for x in pp)
        print(
            f"  >>> {label:6s} n={len(pp):4d}  AUC={roc_auc_score(yy, pp):.4f}  "
            f"AP={average_precision_score(yy, pp):.4f}  "
            f"동률참여={sum(v for v in c.values() if v > 1)}"
        )

    band(range(len(rows)), "전체")
    if not items:
        print("  items 미지정 → 텍스트/이미지 분리 불가 (--items 로 조인)")
        return
    miss = [r["id"] for r in rows if r["id"] not in items]
    if miss:
        print(f"  경고: items 에 없는 id {len(miss)}건 (예: {miss[:3]})")
    for label, want in (("텍스트", False), ("이미지", True)):
        sel = [
            i for i, r in enumerate(rows)
            if (items.get(r["id"], {}).get("type") == "image") is want
        ]
        if sel:
            band(sel, label)


def check_cost(cache_dir: Path) -> None:
    print(f"\n{BAR}\n[B] 호출 수와 비용  ({cache_dir}/*.jsonl)\n{BAR}")
    files = sorted(glob.glob(str(cache_dir / "*.jsonl")))
    if not files:
        print("  캐시 없음")
        return
    gP = gC = gN = gU = 0
    for f in files:
        rows = [json.loads(l) for l in open(f, encoding="utf-8") if l.strip()]
        have = [
            r for r in rows
            if isinstance(r.get("usage"), dict) and r["usage"].get("prompt_tokens")
        ]
        P = sum(r["usage"]["prompt_tokens"] for r in have)
        C = sum(r["usage"]["completion_tokens"] for r in have)
        print(
            f"  {Path(f).name:38s} {len(rows):5d}행  유료 {len(have):5d}  "
            f"≈ ${(P * USD_PROMPT + C * USD_COMPLETION) / 1e6:.4f}"
        )
        gN += len(rows)
        gU += len(have)
        gP += P
        gC += C
    usd = (gP * USD_PROMPT + gC * USD_COMPLETION) / 1e6
    print(f"  {'─' * 60}")
    print(f"  >>> 캐시에 남은 유료 호출 {gU:,}회   prompt {gP:,}  completion {gC:,}")
    print(f"  >>> 그 호출들의 비용 ≈ ${usd:.4f}")
    print("  이것은 '살아남은 호출'의 비용이다. 프롬프트 수정으로 덮어쓴 호출은")
    print("  캐시에 없으므로, 누적 호출 수와 누적 비용은 둘 다 이 값보다 크다.")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=Path("models/stacker.pred.csv"))
    ap.add_argument("--items", type=Path, default=Path("data/frozen_eval.jsonl"))
    ap.add_argument("--cache", type=Path, default=Path(".factchat_cache"))
    a = ap.parse_args()
    check_pred(a.pred, a.items)
    check_cost(a.cache)
