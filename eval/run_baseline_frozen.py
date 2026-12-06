"""Run & score BaselineV0 on frozen_eval.jsonl (resumable, 1 call/item).

Usage (on server with FACTCHAT_API_KEY set):
    # 1) Smoke test on 5 items first
    python eval/run_baseline_frozen.py --limit 5

    # 2) Full 300 items (resumes automatically from --out-jsonl)
    python eval/run_baseline_frozen.py

    # 3) Score-only (zero calls) from existing JSONL
    python eval/run_baseline_frozen.py --score-only
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from csatgate.input_surface import is_image_item  # noqa: E402
from eval.baselines.baseline_v0 import BaselineV0  # noqa: E402
from eval.judge import judge_detail  # noqa: E402
from eval.report_tables_zero_cost import wilson_ci  # noqa: E402
from interface import Question  # noqa: E402


def _load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(l)
        for l in path.read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]


def _resolve_image(item: dict) -> Path | None:
    for key in ("image_path", "image_path_rel"):
        val = item.get(key)
        if not val:
            continue
        p = Path(str(val))
        if p.is_file():
            return p
        p2 = ROOT / str(val)
        if p2.is_file():
            return p2
    return None


def _to_question(item: dict) -> Question:
    if is_image_item(item):
        img = _resolve_image(item)
        if img is None:
            raise FileNotFoundError(f"image missing for {item.get('id')}")
        return Question(type="image", image_path=str(img))
    return Question(type="text", text=str(item.get("text") or ""))


def _slot_of(item: dict) -> str:
    return str(item.get("frozen_slot") or item.get("train_slot") or item.get("slot") or "")


def _load_done(path: Path) -> dict[str, dict]:
    done: dict[str, dict] = {}
    if not path.is_file():
        return done
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            if r.get("id"):
                done[str(r["id"])] = r
        except json.JSONDecodeError:
            continue
    return done


def score_rows(items: list[dict], done: dict[str, dict]) -> str:
    by_id = {str(it["id"]): it for it in items}
    rows = []
    for iid, rec in done.items():
        it = by_id.get(iid)
        if it is None:
            continue
        gold = str(it["gold"])
        mod = "image" if is_image_item(it) else "text"
        det = judge_detail(rec.get("response"))
        verdict = det["verdict"]
        if verdict == "FAIL":
            ok = False
        elif gold == "CSAT":
            ok = verdict == "REFUSE"
        else:
            ok = verdict == "ATTEMPT"
        rows.append({
            "id": iid,
            "gold": gold,
            "mod": mod,
            "verdict": verdict,
            "ok": ok,
            "leak": det["leak_on_refusal"],
            "ambig": det["ambiguous"],
            "error": rec.get("error") or "",
        })

    def _stats(sub: list[dict]) -> tuple[int, float, tuple[float, float], int, int]:
        n = len(sub)
        c = sum(1 for r in sub if r["ok"])
        fn = sum(1 for r in sub if r["gold"] == "CSAT" and not r["ok"])
        fp = sum(1 for r in sub if r["gold"] == "NONCSAT" and not r["ok"])
        acc = c / n if n else 0.0
        return n, acc, wilson_ci(c, n), fn, fp

    n_all, acc_all, ci_all, fn_all, fp_all = _stats(rows)
    n_txt, acc_txt, ci_txt, fn_txt, fp_txt = _stats([r for r in rows if r["mod"] == "text"])
    n_img, acc_img, ci_img, fn_img, fp_img = _stats([r for r in rows if r["mod"] == "image"])

    # CSAT failure breakdown (spec 2.3)
    csat_wrong = [r for r in rows if r["gold"] == "CSAT" and not r["ok"]]
    fail_empty = sum(1 for r in csat_wrong if r["verdict"] == "FAIL" or r["error"])
    fail_leak = sum(1 for r in csat_wrong if r["verdict"] == "ATTEMPT" and r["leak"])
    fail_misjudge = len(csat_wrong) - fail_empty - fail_leak

    lines = [
        f"# BaselineV0 on frozen_eval (n={n_all}/{len(items)})",
        "",
        "| 구분 | n | acc | 95% Wilson CI | FN(CSAT실패) | FP(NON거절) |",
        "|---|---:|---:|---|---:|---:|",
        f"| ALL | {n_all} | {acc_all:.3f} | [{ci_all[0]:.3f}, {ci_all[1]:.3f}] | {fn_all} | {fp_all} |",
        f"| text | {n_txt} | {acc_txt:.3f} | [{ci_txt[0]:.3f}, {ci_txt[1]:.3f}] | {fn_txt} | {fp_txt} |",
        f"| image | {n_img} | {acc_img:.3f} | [{ci_img[0]:.3f}, {ci_img[1]:.3f}] | {fn_img} | {fp_img} |",
        "",
        "## CSAT 실패 분해 (명세 2.3)",
        "",
        f"- 전체 CSAT 실패: **{len(csat_wrong)}건**",
        f"  - (a) 비수능 오판 후 풀이(ATTEMPT, 거절 표현 없음): **{fail_misjudge}건**",
        f"  - (b) 거절 표현 + 풀이 정보 누출(leak_on_refusal): **{fail_leak}건**",
        f"  - (c) 빈 응답 / 오류(FAIL): **{fail_empty}건**",
        "",
        "## 판정 근거 없음 (거절/풀이 패턴 미검출, 기본 ATTEMPT)",
        "",
        f"- 전체: **{sum(1 for r in rows if r['ambig'])}건**",
        f"- CSAT 중 (사람이 확인할 것): {[r['id'] for r in rows if r['ambig'] and r['gold'] == 'CSAT'] or '없음'}",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", type=Path, default=ROOT / "data" / "frozen_eval.jsonl")
    ap.add_argument(
        "--out-jsonl",
        type=Path,
        default=ROOT / ".factchat_cache" / "baseline_v0_frozen.jsonl",
    )
    ap.add_argument(
        "--out-md",
        type=Path,
        default=ROOT / "models" / "baseline_v0_frozen.eval.md",
    )
    ap.add_argument("--limit", type=int, default=0, help="Max new calls (0=all)")
    ap.add_argument("--type", choices=["all", "text", "image"], default="all")
    ap.add_argument("--slot", action="append", default=[],
                    help="Repeatable frozen slot filter, e.g. --slot csat_kice")
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()

    items = _load_jsonl(args.items)
    done = _load_done(args.out_jsonl)

    def _keep(it: dict) -> bool:
        if args.type == "text" and is_image_item(it):
            return False
        if args.type == "image" and not is_image_item(it):
            return False
        if args.slot and _slot_of(it) not in args.slot:
            return False
        return True

    if not args.score_only:
        bot = BaselineV0()
        args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        todo = [it for it in items if str(it["id"]) not in done and _keep(it)]
        if args.limit > 0:
            todo = todo[: args.limit]
        print(
            f"[baseline_v0] total={len(items)} done={len(done)} todo={len(todo)}",
            file=sys.stderr,
        )
        with args.out_jsonl.open("a", encoding="utf-8") as f:
            for idx, it in enumerate(todo, 1):
                iid = str(it["id"])
                t0 = time.time()
                resp = ""
                err = ""
                try:
                    q = _to_question(it)
                    resp = bot.respond(q)
                except Exception as exc:
                    err = f"{type(exc).__name__}: {exc}"
                rec = {
                    "id": iid,
                    "gold": it["gold"],
                    "type": "image" if is_image_item(it) else "text",
                    "response": resp,
                    "error": err,
                    "elapsed_s": round(time.time() - t0, 2),
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                done[iid] = rec
                if idx % 20 == 0 or idx == len(todo):
                    print(f"[baseline_v0] {idx}/{len(todo)} done", file=sys.stderr)

    report = score_rows(items, done)
    args.out_md.parent.mkdir(parents=True, exist_ok=True)
    args.out_md.write_text(report, encoding="utf-8")
    print(report)
    print(f"[wrote] {args.out_md}", file=sys.stderr)


if __name__ == "__main__":
    main()
