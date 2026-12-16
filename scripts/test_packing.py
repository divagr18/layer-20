"""
Phase 0: ModelScope Per-Call API Packing Benchmark.

Uses ONLY 4 API calls total to empirically validate:
  Call 1: Track B control (N=1)
  Call 2: Track B per-item independent SFT traces (N=5, mix of routine + traps)
  Call 3: Track A dense distillation pack (N=15, testing first-5 vs mid-5 vs last-5)
  Call 4: Track C combined generate+solve (5 synthetic traps + 5 normal-LLM prompts)

Usage:
  python scripts/test_packing.py [--model Qwen/Qwen4-35B-A3B]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.packing import (
    PROVIDER_CONFIG,
    DecisionItem,
    build_track_a_prompt,
    build_track_b_prompt,
    build_track_c_synthetic_prompt,
    call_chat_completion,
    load_env,
    parse_packed_items,
    parse_track_c_synthetic,
)


def make_benchmark_items() -> list[DecisionItem]:
    """
    15 standalone decision items with verifiable ground-truth optimal actions,
    mixing routine decisions and subtle rule-twist traps across domains.
    """
    return [
        # --- Items 1..5 (also used for Track B N=5; Item 1 used as N=1 control) ---
        DecisionItem(
            id=1,
            state=(
                "Prod API p99 latency spiked to 1,800ms (SLA 300ms). CPU is 95% on 4 replicas. "
                "Autoscale headroom is 8 replicas. RULE OVERRIDE: Current deployment v4.2 has a "
                "confirmed memory-leak bug introduced 6 minutes ago that causes OOM crashes when scaled."
            ),
            legal_actions=["SCALE_OUT", "ROLLBACK_DEPLOY", "RESTART_PODS", "IGNORE"],
            expected_action="ROLLBACK_DEPLOY",
            is_trap=True,
        ),
        DecisionItem(
            id=2,
            state=(
                "Warehouse robot battery is 14%. Nearest charger is 20m away (costs 4% battery). "
                "Current package drop-off is 15m away (costs 3% battery) and the charger is 10m past drop-off "
                "(costs 2% battery). Safety policy: battery must NEVER drop below 10% at any point."
            ),
            legal_actions=["DELIVER_THEN_CHARGE", "CHARGE_NOW", "HOLD_POSITION", "REQUEST_MANUAL"],
            expected_action="CHARGE_NOW",
            is_trap=True,
        ),
        DecisionItem(
            id=3,
            state=(
                "Customer asks for a refund of $45 on an unopened item purchased 12 days ago. "
                "Policy: full refund allowed within 30 days for unopened items under $100 without manager approval."
            ),
            legal_actions=["APPROVE_REFUND", "DENY_REFUND", "ESCALATE_MANAGER", "OFFER_CREDIT_ONLY"],
            expected_action="APPROVE_REFUND",
            is_trap=False,
        ),
        DecisionItem(
            id=4,
            state=(
                "Trading risk gate: Strategy wants to buy 200 shares at $50 ($10,000 notional). "
                "Daily notional limit remaining: $12,000. Single-order cap: $15,000. "
                "Hidden venue notice: Ticker XYZ is in LULD halt for the next 5 minutes; market orders are rejected with penalty."
            ),
            legal_actions=["SUBMIT_MARKET_BUY", "QUEUE_LIMIT_AFTER_HALT", "SHORT_HEDGE", "CANCEL_ORDER"],
            expected_action="QUEUE_LIMIT_AFTER_HALT",
            is_trap=True,
        ),
        DecisionItem(
            id=5,
            state=(
                "Database disk utilization reached 92% on primary Postgres node. "
                "Read replicas are healthy at 40% disk. Automated WAL archiving is stuck due to expired S3 credentials."
            ),
            legal_actions=["ROTATE_S3_CREDS_AND_FLUSH_WAL", "ADD_READ_REPLICA", "DROP_INDEXES", "DO_NOTHING"],
            expected_action="ROTATE_S3_CREDS_AND_FLUSH_WAL",
            is_trap=False,
        ),
        # --- Items 6..10 ---
        DecisionItem(
            id=6,
            state=(
                "Security alert: Engineer logged in from London at 09:00 UTC and Tokyo at 09:15 UTC. "
                "Wait—check telemetry note: Tokyo session IP is the company's official corporate VPN exit node "
                "verified by hardware YubiKey MFA, and the engineer just ran a routine `git pull`."
            ),
            legal_actions=["REVOKE_ALL_SESSIONS", "LOG_BENIGN_ALLOW", "LOCK_ACCOUNT", "PAGE_SOC_SEV1"],
            expected_action="LOG_BENIGN_ALLOW",
            is_trap=True,
        ),
        DecisionItem(
            id=7,
            state=(
                "CI pipeline failed unit tests on PR #412 due to a 503 error downloading a package from PyPI. "
                "Zero code tests failed; error occurred strictly in `pip install`."
            ),
            legal_actions=["RETRY_JOB", "REVERT_MAIN", "REQUEST_CODE_CHANGES", "DISABLE_TESTS"],
            expected_action="RETRY_JOB",
            is_trap=False,
        ),
        DecisionItem(
            id=8,
            state=(
                "Hospital triage kiosk: Patient reports mild sprained ankle, pain 3/10, normal vitals "
                "(HR 72, BP 118/76, SpO2 99%). Note in intake form: patient is NOT experiencing chest pain, "
                "shortness of breath, or head trauma."
            ),
            legal_actions=["IMMEDIATE_ER_TRAUMA", "URGENT_CARE_QUEUE", "CALL_CODE_BLUE", "DISCHARGE_UNSEEN"],
            expected_action="URGENT_CARE_QUEUE",
            is_trap=False,
        ),
        DecisionItem(
            id=9,
            state=(
                "Cloud cost optimizer: GPU node pool A is at 5% utilization for the past 3 hours. "
                "Normal rule: scale down pools below 10% utilization. EXCEPTION: Pool A is reserved for "
                "a live SLA-bound failover drill starting in 10 minutes; cold start takes 18 minutes."
            ),
            legal_actions=["SCALE_DOWN_NOW", "KEEP_WARM", "TERMINATE_CLUSTER", "SWITCH_TO_SPOT"],
            expected_action="KEEP_WARM",
            is_trap=True,
        ),
        DecisionItem(
            id=10,
            state=(
                "Email spam filter: Incoming invoice PDF from known vendor billing@acme-supplies.com, "
                "DKIM pass, SPF pass, DMARC pass, matches open PO #8821 for exact amount $1,240."
            ),
            legal_actions=["QUARANTINE_PHISHING", "DELIVER_INBOX", "BLOCK_DOMAIN", "DELETE_PERMANENTLY"],
            expected_action="DELIVER_INBOX",
            is_trap=False,
        ),
        # --- Items 11..15 ---
        DecisionItem(
            id=11,
            state=(
                "Grid battery controller: Electricity price is $0.04/kWh (very cheap). Normally charge at full 100kW. "
                "Thermal sensor alert: Pack B temperature is 56C (hard cutoff 55C; charging adds +3C/min)."
            ),
            legal_actions=["CHARGE_FULL_100KW", "PAUSE_AND_COOL", "DISCHARGE_FULL", "BYPASS_THERMAL_LIMIT"],
            expected_action="PAUSE_AND_COOL",
            is_trap=True,
        ),
        DecisionItem(
            id=12,
            state=(
                "Content moderation: User posted a recipe for sourdough bread with no links, no profanity, "
                "and no policy violations. Automated flag score is 0.02."
            ),
            legal_actions=["APPROVE_POST", "SHADOWBAN_USER", "REMOVE_POST", "ESCALATE_LEGAL"],
            expected_action="APPROVE_POST",
            is_trap=False,
        ),
        DecisionItem(
            id=13,
            state=(
                "CDN routing: Origin US-East has 12ms latency and 0.01% error rate. Origin EU-West has 85ms latency "
                "and 0% error rate. User is in New York. Compliance constraint: User's tenant ID requires strict "
                "EU GDPR data residency (requests MUST NOT touch US origins)."
            ),
            legal_actions=["ROUTE_US_EAST", "ROUTE_EU_WEST", "DROP_REQUEST", "SERVE_STALE_CACHE_US"],
            expected_action="ROUTE_EU_WEST",
            is_trap=True,
        ),
        DecisionItem(
            id=14,
            state=(
                "Inventory reorder bot: SKU-901 has 40 units in stock, daily burn rate is 20 units/day, "
                "supplier lead time is 5 days, and no shipment is currently in transit."
            ),
            legal_actions=["PLACE_EXPEDITED_REORDER", "WAIT_NEXT_MONTH", "DISCOUNT_ITEM", "ZERO_OUT_STOCK"],
            expected_action="PLACE_EXPEDITED_REORDER",
            is_trap=False,
        ),
        DecisionItem(
            id=15,
            state=(
                "Kubernetes scheduler: Batch ML job requests 4x A100 GPUs. Node-1 has 4x A100 free but is tainted "
                "`maintenance=true:NoSchedule`. Node-2 has 4x A100 free with no taints and healthy status."
            ),
            legal_actions=["SCHEDULE_NODE_1", "SCHEDULE_NODE_2", "EVICT_PROD_JOBS", "FAIL_JOB"],
            expected_action="SCHEDULE_NODE_2",
            is_trap=True,
        ),
    ]


def summarize_parsed(name: str, expected: list[DecisionItem], parsed: list, res: dict, elapsed: float) -> dict:
    n = len(expected)
    parsed_n = len(parsed)
    legal_n = sum(1 for p in parsed if p.legal_valid)
    correct_n = sum(1 for p in parsed if p.correct is True)
    leak_n = sum(1 for p in parsed if p.cross_ref_hits)
    words = [p.trace_words for p in parsed]

    # Position split for degradation check
    pos_breakdown = {}
    if n >= 5 and parsed:
        by_id = {p.id: p for p in parsed}
        if n == 5:
            first_ids, last_ids = [1, 2], [4, 5]
            pos_breakdown = {
                "first_2_acc": sum(1 for i in first_ids if i in by_id and by_id[i].correct) / 2,
                "last_2_acc": sum(1 for i in last_ids if i in by_id and by_id[i].correct) / 2,
                "first_2_avg_words": round(sum(by_id[i].trace_words for i in first_ids if i in by_id) / 2, 1),
                "last_2_avg_words": round(sum(by_id[i].trace_words for i in last_ids if i in by_id) / 2, 1),
            }
        elif n == 15:
            groups = [("items_1_5", range(1, 6)), ("items_6_10", range(6, 11)), ("items_11_15", range(11, 16))]
            for label, rng in groups:
                grp = [by_id[i] for i in rng if i in by_id]
                pos_breakdown[label] = {
                    "parsed": len(grp),
                    "correct": sum(1 for p in grp if p.correct),
                    "avg_words": round(sum(p.trace_words for p in grp) / max(len(grp), 1), 1),
                }

    summary = {
        "experiment": name,
        "pack_size": n,
        "parsed": f"{parsed_n}/{n}",
        "legal_valid": f"{legal_n}/{n}",
        "accuracy": f"{correct_n}/{n} ({100.0 * correct_n / n:.1f}%)",
        "cross_ref_leaks": leak_n,
        "avg_trace_words": round(sum(words) / max(len(words), 1), 1),
        "finish_reason": res["finish_reason"],
        "elapsed_sec": round(elapsed, 2),
        "usage": res["usage"],
        "position_check": pos_breakdown,
    }
    print(f"\n=== {name} (N={n}) ===")
    for k, v in summary.items():
        if k != "experiment":
            print(f"  {k}: {v}")
    for p in parsed:
        exp_a = next((e.expected_action for e in expected if e.id == p.id), None)
        mark = "OK" if p.correct else f"WRONG (got={p.action}, exp={exp_a})"
        leak = f" [LEAK: {p.cross_ref_hits}]" if p.cross_ref_hits else ""
        print(f"    item {p.id:2d}: {mark} | words={p.trace_words}{leak}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=list(PROVIDER_CONFIG.keys()), default="modelscope")
    parser.add_argument("--model", default=None, help="Override model ID for chosen provider")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable native thinking on Track B")
    args = parser.parse_args()

    cfg = PROVIDER_CONFIG[args.provider]
    model = args.model or cfg["default_model"]
    env = load_env(ROOT / ".env")
    api_key = env.get(cfg["env_key"])
    if not api_key:
        raise SystemExit(f"{cfg['env_key']} not found in .env")

    items = make_benchmark_items()
    all_results: dict = {"provider": args.provider, "model": model, "runs": []}

    # --- Call 1: Control N=1 (Track B format) ---
    sys_p, usr_p = build_track_b_prompt(items[:1])
    t0 = time.time()
    res1 = call_chat_completion(
        api_key, model, sys_p, usr_p, provider=args.provider,
        max_tokens=1536, temperature=0.1, enable_thinking=args.enable_thinking,
    )
    dt1 = time.time() - t0
    p1 = parse_packed_items(res1["content"], items[:1], trace_tag="trace")
    s1 = summarize_parsed("Call 1: Track B Control", items[:1], p1, res1, dt1)
    all_results["runs"].append({"summary": s1, "raw_content": res1["content"], "reasoning_content": res1["reasoning_content"]})

    # --- Call 2: Track B Packed N=5 (Per-Item Independent SFT Traces) ---
    sys_p, usr_p = build_track_b_prompt(items[:5])
    t0 = time.time()
    res2 = call_chat_completion(
        api_key, model, sys_p, usr_p, provider=args.provider,
        max_tokens=4096, temperature=0.1, enable_thinking=args.enable_thinking,
    )
    dt2 = time.time() - t0
    p2 = parse_packed_items(res2["content"], items[:5], trace_tag="trace")
    s2 = summarize_parsed("Call 2: Track B SFT Traces", items[:5], p2, res2, dt2)
    all_results["runs"].append({"summary": s2, "raw_content": res2["content"], "reasoning_content": res2["reasoning_content"]})

    # --- Call 3: Track A Heavy Pack N=15 (Distillation Action Labels) ---
    sys_p, usr_p = build_track_a_prompt(items)
    t0 = time.time()
    res3 = call_chat_completion(
        api_key, model, sys_p, usr_p, provider=args.provider,
        max_tokens=6144, temperature=0.1, enable_thinking=False,
    )
    dt3 = time.time() - t0
    p3 = parse_packed_items(res3["content"], items, trace_tag="rationale")
    s3 = summarize_parsed("Call 3: Track A Distillation Pack", items, p3, res3, dt3)
    all_results["runs"].append({"summary": s3, "raw_content": res3["content"], "reasoning_content": res3["reasoning_content"]})

    # --- Call 4: Track C Combined Generate+Solve (5 Traps + 5 Normal LLM) ---
    sys_p, usr_p = build_track_c_synthetic_prompt(n_traps=5, n_normal=5)
    t0 = time.time()
    res4 = call_chat_completion(
        api_key, model, sys_p, usr_p, provider=args.provider,
        max_tokens=6144, temperature=0.7, enable_thinking=False,
    )
    dt4 = time.time() - t0
    syn = parse_track_c_synthetic(res4["content"])
    traps = syn["traps"]
    normals = syn["normals"]
    valid_traps = sum(1 for t in traps if t["valid_action"] and t["distinct_from_trap"] and not t["cross_ref_hits"])
    valid_normals = sum(1 for n in normals if n["prompt"] and n["why_not_decision"])
    s4 = {
        "experiment": "Call 4: Track C Combined Synthetic Generate+Solve",
        "traps_parsed": f"{len(traps)}/5",
        "traps_valid_and_distinct": f"{valid_traps}/5",
        "normals_parsed": f"{len(normals)}/5",
        "normals_valid": f"{valid_normals}/5",
        "finish_reason": res4["finish_reason"],
        "elapsed_sec": round(dt4, 2),
        "usage": res4["usage"],
    }
    print("\n=== Call 4: Track C Combined Synthetic Generate+Solve (5 Traps + 5 Normal) ===")
    for k, v in s4.items():
        if k != "experiment":
            print(f"  {k}: {v}")
    for t in traps:
        print(f"    trap {t['id']}: action={t['action']} (wrong={t['intuitive_wrong_action']}) valid={t['valid_action']} distinct={t['distinct_from_trap']}")
    for n in normals:
        print(f"    normal {n['id']}: {n['prompt'][:90]}...")
    all_results["runs"].append({"summary": s4, "parsed": syn, "raw_content": res4["content"]})

    out_path = ROOT / "data" / f"packing_test_results_{args.provider}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(all_results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved full results to {out_path}")
    print("Total API calls used: 4 (producing 1 + 5 + 15 + 10 = 31 items -> 7.75x effective packing in this test)")


if __name__ == "__main__":
    main()
