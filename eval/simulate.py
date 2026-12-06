"""Before building anything, decide whether the ensemble can pay off.

Two questions this answers:

  1. Given voter accuracies and how correlated their errors are, what does
     the ensemble actually score? (Correlated voters add nothing.)
  2. How many labelled dev items do we need before a 3-point accuracy gap
     between encoder-vote and LLM-vote is distinguishable from noise?

    python eval/simulate.py
    python eval/simulate.py --enc 0.93 --llm 0.88 --rho 0.6
"""
from __future__ import annotations

import argparse
import random
from statistics import NormalDist


def simulate(acc: dict[str, float], weights: dict[str, float],
             rho: float, n: int = 20_000, seed: int = 0) -> float:
    """Shared-difficulty model: each item has a latent hardness; a voter errs
    when its own draw exceeds its threshold. rho controls how much hardness
    is shared, i.e. how correlated the voters' mistakes are."""
    rng = random.Random(seed)
    nd = NormalDist()
    thr = {k: nd.inv_cdf(a) for k, a in acc.items()}
    correct = 0
    for _ in range(n):
        shared = rng.gauss(0, 1)
        total = w_sum = 0.0
        for k, t in thr.items():
            z = rho ** 0.5 * shared + (1 - rho) ** 0.5 * rng.gauss(0, 1)
            right = z < t
            total += weights.get(k, 1.0) * (1.0 if right else 0.0)
            w_sum += weights.get(k, 1.0)
        correct += (total / w_sum) > 0.5
    return correct / n


def needed_n(delta: float, base: float = 0.90, power: float = 0.8) -> int:
    """Paired-comparison sample size for detecting an accuracy gap."""
    nd = NormalDist()
    za, zb = nd.inv_cdf(0.975), nd.inv_cdf(power)
    disc = max(2 * base * (1 - base), 1e-6)   # rough discordant-pair rate
    return int(((za + zb) ** 2 * disc) / max(delta ** 2, 1e-9)) + 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rule", type=float, default=0.84)
    ap.add_argument("--enc", type=float, default=0.92)
    ap.add_argument("--llm", type=float, default=0.87)
    ap.add_argument("--fc", type=float, default=0.90)
    a = ap.parse_args()

    print("개별 voter 가정 정확도:",
          f"rule={a.rule} encoder={a.enc} local_llm={a.llm} factchat={a.fc}\n")

    print(f"{'구성':<34} {'rho=0.3':>9} {'rho=0.6':>9} {'rho=0.85':>9}")
    print("-" * 64)
    configs = {
        "rule+encoder+factchat": {"rule": a.rule, "encoder": a.enc, "factchat": a.fc},
        "rule+local_llm+factchat": {"rule": a.rule, "local_llm": a.llm, "factchat": a.fc},
        "rule+encoder+llm+factchat": {"rule": a.rule, "encoder": a.enc,
                                      "local_llm": a.llm, "factchat": a.fc},
        "encoder+factchat": {"encoder": a.enc, "factchat": a.fc},
    }
    w = {"rule": 0.8, "encoder": 1.6, "local_llm": 1.2, "factchat": 2.0}
    for name, acc in configs.items():
        row = [f"{simulate(acc, w, r)*100:8.1f}%" for r in (0.3, 0.6, 0.85)]
        print(f"{name:<34} " + " ".join(row))

    print("\n해석: rho가 높을수록(= voter들이 같은 문항에서 같이 틀릴수록) "
          "앙상블 이득이 사라집니다.")
    print("범용 LLM 두 개는 rho가 높고, 인코더(in-domain 학습)는 LLM과 rho가 낮습니다.\n")

    print("정확도 차이를 통계적으로 구분하려면 필요한 dev 문항 수 (power 0.8):")
    for d in (0.10, 0.05, 0.03, 0.02):
        print(f"  Δ={d*100:4.1f}%p  →  약 {needed_n(d):>5d} 문항")
    print("\n→ 39문항짜리 시드 셋으로는 1~2%p 차이를 말할 수 없습니다. "
          "기출 수집으로 최소 300~500문항까지 올리세요.")


if __name__ == "__main__":
    main()
