"""
Generate ~160 EASY (routine, non-trap) examples in the two strictly held-out OOD
domains (`aerospace_maritime_dispatch` and `legal_contract_arbitration`) so we
can evaluate the 2x2 Disentanglement Matrix:
  - Easy ID  vs  Hard ID
  - Easy OOD vs  Hard OOD
Directly addresses Criticism #5 ("OOD escalation could simply be distribution-shift detection").

Usage:
  python -u scripts/generate_easy_ood.py --calls 20 --out data/processed/val_ood_easy.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.packing import (
    OOD_DOMAINS,
    PROVIDER_CONFIG,
    build_b2_generate_solve_prompt,
    call_chat_completion,
    deduplicate_records,
    load_env,
    parse_b2_items,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--calls", type=int, default=20, help="20 calls x 8 items = ~160 easy OOD items")
    parser.add_argument("--provider", default="modelscope")
    parser.add_argument("--model", default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "processed" / "val_ood_easy.jsonl")
    args = parser.parse_args()

    env = load_env(ROOT / ".env")
    cfg = PROVIDER_CONFIG[args.provider]
    api_key = env[cfg["env_key"]]
    model = args.model or cfg["default_model"]
    domains = list(OOD_DOMAINS.keys())

    def worker(idx: int) -> list[dict]:
        rng = random.Random(777 + idx * 19)
        dom = domains[idx % len(domains)]
        seeds = rng.sample(OOD_DOMAINS[dom], k=4)
        sys_p, usr_p = build_b2_generate_solve_prompt(
            dom, seeds, n_items=8, include_illegal_count=0, include_compare_wording_count=1,
        )
        # Explicitly request straightforward routine (non-trap) cases
        usr_p += "\nIMPORTANT: Make all 8 cases straightforward, unambiguous ROUTINE operational decisions (NOT deceptive traps)."
        res = call_chat_completion(
            api_key, model, sys_p, usr_p,
            provider=args.provider, max_tokens=8192, temperature=0.7, enable_thinking=False,
        )
        items = parse_b2_items(res["content"])
        rows = []
        for it in items:
            if not it["valid"]:
                continue
            rows.append({
                "sample_id": f"ood_easy_{dom}_{idx:03d}_{it['id']}",
                "bucket": "ood_easy",
                "domain": dom,
                "state": it["state"],
                "options": it["options"],
                "legal_mask": it["legal_mask"],
                "target_idx": it["target_idx"],
                "is_normal_llm": False,
                "is_trap": False,
                "trace": it["rationale"],
                "source": f"{args.provider}:{model}",
            })
        print(f"  [Easy OOD batch {idx}] domain={dom} valid={len(rows)}/8")
        return rows

    all_rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(worker, i) for i in range(args.calls)]
        for f in as_completed(futs):
            try:
                all_rows.extend(f.result())
            except Exception as e:
                print(f"  [Easy OOD FAILED] {e}")

    all_rows, dropped = deduplicate_records(all_rows, text_key="state", max_jaccard=0.85)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in all_rows) + "\n", encoding="utf-8")
    print(f"Saved {len(all_rows)} Easy OOD items (dropped {dropped} dups) -> {args.out}")


if __name__ == "__main__":
    main()
