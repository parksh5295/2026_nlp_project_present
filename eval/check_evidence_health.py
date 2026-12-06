"""Sanity checks for evidence path — not accuracy claims.

    python eval/check_evidence_health.py

Warns when stacker was fit on tiny n, knn is empty/leaky, curriculum is thin.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


def main() -> None:
    print("=== completions.create call sites ===")
    for rel in ("csatgate/backends.py", "backends.py", "factchat.py",
                "student_solution.py"):
        p = ROOT / rel
        if not p.is_file():
            continue
        for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
            if "completions.create" in line:
                print(f"  {rel}:{i}: {line.strip()}")

    print("\n=== stacker.joblib ===")
    sp = ROOT / "models" / "stacker.joblib"
    if not sp.is_file():
        print("  missing")
    else:
        import joblib
        obj = joblib.load(sp)
        model = obj.get("model") if isinstance(obj, dict) else obj
        feats = obj.get("features") if isinstance(obj, dict) else None
        n_in = getattr(model, "n_features_in_", None)
        coef = getattr(model, "coef_", None)
        print(f"  n_features_in_={n_in}  n_named={len(feats) if feats else '?'}")
        if coef is not None:
            print(f"  coef_shape={getattr(coef, 'shape', None)}")
        print("  NOTE: if fit on ~39 dev items, coefficients are noise — not a result.")

    print("\n=== knn index (devset excluded by design) ===")
    from csatgate.knn_index import get_default_index
    idx = get_default_index(rebuild=True)
    n_c = getattr(idx, "n_csat", None)
    n_n = getattr(idx, "n_non", None)
    print(f"  ready={idx.ready}  n_csat={n_c}  n_non={n_n}")
    if not idx.ready or (n_c or 0) < 50 or (n_n or 0) < 50:
        print("  WARN: too small / empty — evidence knn scores are not measurements.")
    else:
        print("  ok: corpus larger than seed devset; still verify no eval leakage.")

    print("\n=== curriculum OOV lexicon ===")
    from csatgate.curriculum import oov_lexicon
    n = len(oov_lexicon())
    print(f"  |lexicon|={n}")
    if n < 80:
        print("  WARN: thin hand list — OOV rarely fires on hard boundaries.")

    print("\n=== strategy cache note ===")
    print("  vote (verdict prompt) and evidence (extract prompt) do NOT share")
    print("  FactChat disk cache keys — comparing both costs ~2x credits.")


if __name__ == "__main__":
    main()
