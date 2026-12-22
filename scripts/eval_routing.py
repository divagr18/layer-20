"""
Work out Gate 1 -> Gate 2 routing from saved per-case results (no GPU).

Escalates the cases where Gate 1's lead over its second choice is smallest. The share to escalate is
chosen on one half of the cases and scored on the other half (both ways), so the headline is not tuned on itself.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

RATES = np.arange(0, 1.0001, 0.05)


def margin(p: list[float]) -> float:
    top = sorted(p, reverse=True)
    return top[0] - (top[1] if len(top) > 1 else 0.0)


def at_rate(m, fast, slow, rate):
    esc = np.zeros(len(m), bool)
    esc[np.argsort(m, kind="stable")[: round(rate * len(m))]] = True
    return np.where(esc, slow, fast)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gate1-report", type=Path, required=True)
    ap.add_argument("--gate2", type=Path, required=True)
    ap.add_argument("--head", nargs="+", default=["k20_fp32_s42"], help="Several heads = average their probabilities")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    d = json.loads(args.gate1_report.read_text())["splits"]["decisionbench"]
    g2 = json.loads(args.gate2.read_text())["rows"]
    per_head = [d["probs"][h] for h in args.head]
    probs = [np.mean(ps, axis=0).tolist() for ps in zip(*per_head)]
    slow, stock = np.array([r["ok"] for r in g2]), np.array(d["correct"]["stock_1tok"])
    assert len(probs) == len(slow) == len(stock)
    if len(args.head) == 1:
        fast = np.array(d["correct"][args.head[0]])
    else:  # every head's correctness is known, so the target is whichever choice a correct head made
        fast = np.array([int(any(d["correct"][h][i] and int(np.argmax(d["probs"][h][i])) == int(np.argmax(p)) for h in args.head)) for i, p in enumerate(probs)])
    m = np.array([margin(p) for p in probs])

    curve = {f"{r:.2f}": round(float(at_rate(m, fast, slow, r).mean()), 4) for r in RATES}
    rng = np.random.default_rng(0)
    held = []
    for _ in range(200):
        perm = rng.permutation(len(m))
        for a, b in ((perm[: len(m) // 2], perm[len(m) // 2 :]), (perm[len(m) // 2 :], perm[: len(m) // 2])):
            best = max(RATES, key=lambda r: at_rate(m[a], fast[a], slow[a], r).mean())
            held.append((at_rate(m[b], fast[b], slow[b], best).mean(), best))
    out = {
        "heads": args.head, "n": len(m), "gate1": round(float(fast.mean()), 4), "stock_1tok": round(float(stock.mean()), 4), "gate2_always": round(float(slow.mean()), 4),
        "best_possible_routing": round(float(np.maximum(fast, slow).mean()), 4), "accuracy_by_escalation_rate": curve,
        "held_out_choice": {"accuracy": round(float(np.mean([h[0] for h in held])), 4), "median_rate": round(float(np.median([h[1] for h in held])), 2)},
    }
    print(json.dumps(out, indent=2))
    if args.out:
        args.out.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
