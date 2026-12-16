"""
Step 2b: Resumable, Checkpointed Multi-Worker Packed Dataset Generator (PLAN.md v2.1).

Generates and cross-model verifies the Style 2 ModelScope buckets into unified JSONL:
  - b2        : Operational decisions across 8 ID domains (8/call on ModelScope)
  - b3a       : Synthetic deceptive rule-twist traps (5/call on ModelScope, JSON options)
  - b3b       : Cross-model independent verification of b3a traps (10/call on Groq/DeepSeek)
  - b4b       : Adversarial 'fake-structured' NORMAL_LLM prompts (8/call on ModelScope)
  - ood_traps : Held-out OOD domain traps (aerospace/maritime + legal arbitration, natural style)

Resumability:
  Every completed batch index is flushed immediately to `data/raw/{track}.state.json`
  and its validated records are appended to `data/raw/{track}.jsonl`. Re-running skips
  all completed batches with ZERO wasted API calls.

Examples:
  # 4-call end-to-end live smoke test (3 ModelScope calls + 1 Groq verify call):
  python scripts/generate_packed_data.py --smoke-test --out-dir data/smoke_test

  # Full production generation on ModelScope + Groq cross-model verification:
  python scripts/generate_packed_data.py --track all --workers 3
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.packing import (
    ID_DOMAINS,
    OOD_DOMAINS,
    PROVIDER_CONFIG,
    DecisionItem,
    build_b2_generate_solve_prompt,
    build_b3b_verify_prompt,
    build_b4b_adversarial_normal_prompt,
    build_track_c_synthetic_prompt,
    call_chat_completion,
    deduplicate_records,
    load_env,
    parse_b2_items,
    parse_b3b_verifications,
    parse_b4b_items,
    parse_track_c_synthetic,
)


class CheckpointedTrack:
    """Thread-safe append-only JSONL + completed-batch checkpoint."""

    def __init__(self, out_dir: Path, track_name: str) -> None:
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.jsonl_path = self.out_dir / f"{track_name}.jsonl"
        self.state_path = self.out_dir / f"{track_name}.state.json"
        self.lock = threading.Lock()
        self.done_batches: set[int] = set()
        if self.state_path.exists():
            data = json.loads(self.state_path.read_text(encoding="utf-8"))
            self.done_batches = set(int(x) for x in data.get("done_batches", []))

    def is_done(self, batch_idx: int) -> bool:
        return batch_idx in self.done_batches

    def record_batch(self, batch_idx: int, rows: list[dict[str, Any]]) -> None:
        with self.lock:
            with self.jsonl_path.open("a", encoding="utf-8") as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self.done_batches.add(batch_idx)
            self.state_path.write_text(
                json.dumps({"done_batches": sorted(self.done_batches)}, indent=2),
                encoding="utf-8",
            )


def get_api_key(env: dict[str, str], provider: str) -> str:
    env_key = PROVIDER_CONFIG[provider]["env_key"]
    key = env.get(env_key, "")
    if not key:
        raise SystemExit(f"{env_key} not found in .env (required for provider={provider})")
    return key


def run_b2_track(
    out_dir: Path,
    api_key: str,
    provider: str,
    model: str,
    *,
    num_calls: int,
    pack_size: int = 8,
    workers: int = 3,
    seed: int = 42,
) -> int:
    ckpt = CheckpointedTrack(out_dir, "b2_ops_decisions")
    domains = list(ID_DOMAINS.keys())
    pending = [i for i in range(num_calls) if not ckpt.is_done(i)]
    print(f"[B2] total_calls={num_calls}, pending={len(pending)}, pack={pack_size}, model={model}")
    if not pending:
        return 0

    def worker(batch_idx: int) -> tuple[int, int, int]:
        rng = random.Random(seed + batch_idx * 31)
        domain = domains[batch_idx % len(domains)]
        sub_seeds = rng.sample(ID_DOMAINS[domain], k=min(4, len(ID_DOMAINS[domain])))
        sys_p, usr_p = build_b2_generate_solve_prompt(domain, sub_seeds, n_items=pack_size)
        res = call_chat_completion(
            api_key, model, sys_p, usr_p,
            provider=provider, max_tokens=8192, temperature=0.75, enable_thinking=False,
        )
        parsed = parse_b2_items(res["content"])
        rows: list[dict[str, Any]] = []
        for item in parsed:
            if not item["valid"]:
                continue
            rows.append({
                "sample_id": f"b2_{domain}_{batch_idx:05d}_{item['id']}",
                "bucket": "b2_ops_decision",
                "domain": domain,
                "state": item["state"],
                "options": item["options"],
                "legal_mask": item["legal_mask"],
                "target_idx": item["target_idx"],
                "is_normal_llm": False,
                "is_trap": False,
                "trace": item["rationale"],
                "source": f"{provider}:{model}",
            })
        ckpt.record_batch(batch_idx, rows)
        return batch_idx, len(parsed), len(rows)

    total_kept = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, b): b for b in pending}
        for f in as_completed(futs):
            b_idx = futs[f]
            try:
                b, n_parsed, n_kept = f.result()
                total_kept += n_kept
                print(f"  [B2 batch {b}] parsed={n_parsed}/{pack_size}, valid={n_kept}/{pack_size}")
            except Exception as exc:
                failed += 1
                print(f"  [B2 batch {b_idx} FAILED] {exc}")
    if failed:
        print(f"[B2] Completed with {failed} failed batches (re-run to retry only failed batches).")
    return total_kept


def run_b3a_traps_track(
    out_dir: Path,
    api_key: str,
    provider: str,
    model: str,
    *,
    num_calls: int,
    pack_size: int = 5,
    workers: int = 3,
    seed: int = 42,
    ood_mode: bool = False,
) -> int:
    track_name = "ood_traps_raw" if ood_mode else "b3a_traps_raw"
    ckpt = CheckpointedTrack(out_dir, track_name)
    domain_map = OOD_DOMAINS if ood_mode else ID_DOMAINS
    domain_names = list(domain_map.keys())
    pending = [i for i in range(num_calls) if not ckpt.is_done(i)]
    tag = "OOD_TRAPS" if ood_mode else "B3a"
    print(f"[{tag}] total_calls={num_calls}, pending={len(pending)}, pack={pack_size}, model={model}")
    if not pending:
        return 0

    def worker(batch_idx: int) -> tuple[int, int, int]:
        rng = random.Random(seed + (9999 if ood_mode else 1000) + batch_idx * 37)
        if ood_mode:
            dom = domain_names[batch_idx % len(domain_names)]
            dom_seeds = [f"{dom} ({s})" for s in rng.sample(domain_map[dom], k=min(4, len(domain_map[dom])))]
        else:
            dom = "multi_id"
            chosen = rng.sample(domain_names, k=min(5, len(domain_names)))
            dom_seeds = [f"{d} ({rng.choice(domain_map[d])})" for d in chosen]

        sys_p, usr_p = build_track_c_synthetic_prompt(
            n_traps=pack_size,
            n_normal=0,
            domains=dom_seeds,
            natural_style=ood_mode,  # Strip boilerplate override phrasing on OOD traps!
        )
        res = call_chat_completion(
            api_key, model, sys_p, usr_p,
            provider=provider, max_tokens=8192, temperature=0.7, enable_thinking=False,
        )
        traps = parse_track_c_synthetic(res["content"])["traps"]
        rows: list[dict[str, Any]] = []
        for t in traps:
            if not t["qc_pass"]:
                continue
            rows.append({
                "sample_id": f"{track_name}_{batch_idx:05d}_{t['id']}",
                "bucket": "ood_trap" if ood_mode else "b3a_raw_trap",
                "domain": dom if ood_mode else "multi_domain_trap",
                "state": t["state"],
                "options": t["legal_actions"],
                "legal_mask": [True] * len(t["legal_actions"]),
                "target_idx": t["target_idx"],
                "expected_action": t["action"],
                "intuitive_wrong_action": t["intuitive_wrong_action"],
                "is_normal_llm": False,
                "is_trap": True,
                "trace": t["trace"],
                "source": f"{provider}:{model}",
            })
        ckpt.record_batch(batch_idx, rows)
        return batch_idx, len(traps), len(rows)

    total_kept = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, b): b for b in pending}
        for f in as_completed(futs):
            b_idx = futs[f]
            try:
                b, n_parsed, n_kept = f.result()
                total_kept += n_kept
                print(f"  [{tag} batch {b}] parsed={n_parsed}/{pack_size}, qc_pass={n_kept}/{pack_size}")
            except Exception as exc:
                failed += 1
                print(f"  [{tag} batch {b_idx} FAILED] {exc}")
    if failed:
        print(f"[{tag}] Completed with {failed} failed batches (re-run to retry only failed batches).")
    return total_kept


def run_b3b_verify_track(
    out_dir: Path,
    api_key: str,
    provider: str,
    model: str,
    *,
    input_name: str = "b3a_traps_raw",
    output_name: str = "b3_verified_traps",
    pack_size: int = 10,
    workers: int = 2,
) -> tuple[int, int]:
    """
    Cross-model independent trap verification (drops disagreements & math contradictions).
    Tracks exact `checked_sample_ids` so appending new rows to `input_name` never skips
    items on partial trailing chunks or re-verifies previously audited samples.
    """
    in_path = out_dir / f"{input_name}.jsonl"
    if not in_path.exists():
        print(f"[B3b] Input file not found: {in_path} — skipping verification.")
        return 0, 0

    raw_rows = [json.loads(ln) for ln in in_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_rows, dropped_dup = deduplicate_records(raw_rows, text_key="state", max_jaccard=0.85)

    out_jsonl = out_dir / f"{output_name}.jsonl"
    state_path = out_dir / f"{output_name}.checked_ids.json"
    legacy_state = out_dir / f"{output_name}.state.json"

    checked_ids: set[str] = set()
    if state_path.exists():
        checked_ids.update(json.loads(state_path.read_text(encoding="utf-8")).get("checked_ids", []))
    elif out_jsonl.exists():
        # Migrate cleanly from legacy chunk checkpoint: seed checked_ids from existing verified items
        # plus any full prefix batches already recorded in legacy_state.
        for ln in out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                checked_ids.add(json.loads(ln)["sample_id"])
        if legacy_state.exists():
            done_b = json.loads(legacy_state.read_text(encoding="utf-8")).get("done_batches", [])
            for b in done_b:
                for r in raw_rows[b * pack_size : (b + 1) * pack_size]:
                    checked_ids.add(r["sample_id"])

    unchecked = [r for r in raw_rows if r["sample_id"] not in checked_ids]
    batches = [unchecked[i : i + pack_size] for i in range(0, len(unchecked), pack_size)]
    lock = threading.Lock()

    print(
        f"[B3b Verify {input_name} -> {output_name}] total={len(raw_rows)} "
        f"(dedup_dropped={dropped_dup}, already_checked={len(checked_ids)}, pending_items={len(unchecked)}, "
        f"batches={len(batches)}), verifier={provider}:{model}"
    )
    if not batches:
        return 0, len(raw_rows)

    def worker(batch_idx: int) -> tuple[int, int, int]:
        chunk = batches[batch_idx]
        d_items = [
            DecisionItem(
                id=idx + 1,
                state=r["state"],
                legal_actions=r["options"],
                expected_action=r["options"][r["target_idx"]],
                is_trap=True,
            )
            for idx, r in enumerate(chunk)
        ]
        sys_p, usr_p = build_b3b_verify_prompt(d_items)
        res = call_chat_completion(
            api_key, model, sys_p, usr_p,
            provider=provider, max_tokens=8192, temperature=0.1, enable_thinking=None,
        )
        verdicts = parse_b3b_verifications(res["content"], d_items)
        v_by_id = {v["id"]: v for v in verdicts}

        verified_rows: list[dict[str, Any]] = []
        for idx, r in enumerate(chunk):
            v = v_by_id.get(idx + 1)
            if v and v["agreed"]:
                row_out = dict(r)
                row_out["bucket"] = "ood_trap" if "ood" in output_name else "b3_verified_trap"
                row_out["verifier"] = f"{provider}:{model}"
                row_out["verifier_check"] = v["check"]
                verified_rows.append(row_out)

        with lock:
            with out_jsonl.open("a", encoding="utf-8") as f:
                for row_out in verified_rows:
                    f.write(json.dumps(row_out, ensure_ascii=False) + "\n")
            for r in chunk:
                checked_ids.add(r["sample_id"])
            state_path.write_text(
                json.dumps({"checked_ids": sorted(checked_ids)}, indent=2),
                encoding="utf-8",
            )
        return batch_idx, len(chunk), len(verified_rows)

    total_verified = 0
    total_checked = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, b): b for b in range(len(batches))}
        for f in as_completed(futs):
            b_idx = futs[f]
            try:
                b, n_in, n_ok = f.result()
                total_checked += n_in
                total_verified += n_ok
                print(f"  [B3b batch {b}] cross-model agreed={n_ok}/{n_in}")
            except Exception as exc:
                failed += 1
                print(f"  [B3b batch {b_idx} FAILED] {exc}")
    if failed:
        print(f"[B3b] Completed with {failed} failed batches (re-run to retry only unchecked items).")
    return total_verified, total_checked


def run_b4b_adv_normal_track(
    out_dir: Path,
    api_key: str,
    provider: str,
    model: str,
    *,
    num_calls: int,
    pack_size: int = 8,
    workers: int = 3,
) -> int:
    ckpt = CheckpointedTrack(out_dir, "b4b_adv_normal")
    pending = [i for i in range(num_calls) if not ckpt.is_done(i)]
    print(f"[B4b Adv-Normal] total_calls={num_calls}, pending={len(pending)}, pack={pack_size}, model={model}")
    if not pending:
        return 0

    def worker(batch_idx: int) -> tuple[int, int, int]:
        sys_p, usr_p = build_b4b_adversarial_normal_prompt(n_items=pack_size)
        res = call_chat_completion(
            api_key, model, sys_p, usr_p,
            provider=provider, max_tokens=8192, temperature=0.85, enable_thinking=False,
        )
        parsed = parse_b4b_items(res["content"])
        rows: list[dict[str, Any]] = []
        for item in parsed:
            if not item["valid"]:
                continue
            rows.append({
                "sample_id": f"b4b_adv_{batch_idx:05d}_{item['id']}",
                "bucket": "b4b_adv_normal",
                "domain": "adversarial_normal_llm",
                "state": item["state"],
                "options": item["options"],
                "legal_mask": [True] * len(item["options"]),
                "target_idx": -100,
                "is_normal_llm": True,
                "is_trap": False,
                "why_normal_llm": item["why_normal_llm"],
                "trace": "",
                "source": f"{provider}:{model}",
            })
        ckpt.record_batch(batch_idx, rows)
        return batch_idx, len(parsed), len(rows)

    total_kept = 0
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, b): b for b in pending}
        for f in as_completed(futs):
            b_idx = futs[f]
            try:
                b, n_parsed, n_kept = f.result()
                total_kept += n_kept
                print(f"  [B4b batch {b}] parsed={n_parsed}/{pack_size}, valid={n_kept}/{pack_size}")
            except Exception as exc:
                failed += 1
                print(f"  [B4b batch {b_idx} FAILED] {exc}")
    if failed:
        print(f"[B4b] Completed with {failed} failed batches (re-run to retry only failed batches).")
    return total_kept


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--track",
        choices=["b2", "b3a", "b3b", "b4b", "ood_traps", "all"],
        default="all",
    )
    parser.add_argument("--provider", choices=list(PROVIDER_CONFIG.keys()), default="modelscope")
    parser.add_argument("--model", default=None)
    parser.add_argument("--verify-provider", choices=list(PROVIDER_CONFIG.keys()), default="groq")
    parser.add_argument("--verify-model", default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--b2-calls", type=int, default=1500)
    parser.add_argument("--b3a-calls", type=int, default=1000)
    parser.add_argument("--b4b-calls", type=int, default=375)
    parser.add_argument("--ood-calls", type=int, default=240)
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 call per track (3 ModelScope + 1 Groq verify)")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    env = load_env(ROOT / ".env")
    gen_key = get_api_key(env, args.provider)
    gen_model = args.model or PROVIDER_CONFIG[args.provider]["default_model"]

    ver_key = get_api_key(env, args.verify_provider)
    ver_model = args.verify_model or PROVIDER_CONFIG[args.verify_provider]["default_model"]

    if args.smoke_test:
        args.b2_calls = 1
        args.b3a_calls = 1
        args.b4b_calls = 1
        args.ood_calls = 0
        args.workers = 1
        args.track = "all"

    t0 = time.time()
    if args.track in ("b2", "all") and args.b2_calls > 0:
        run_b2_track(
            args.out_dir, gen_key, args.provider, gen_model,
            num_calls=args.b2_calls, pack_size=8, workers=args.workers, seed=args.seed,
        )
    if args.track in ("b3a", "all") and args.b3a_calls > 0:
        run_b3a_traps_track(
            args.out_dir, gen_key, args.provider, gen_model,
            num_calls=args.b3a_calls, pack_size=5, workers=args.workers, seed=args.seed, ood_mode=False,
        )
    if args.track in ("b3b", "all"):
        run_b3b_verify_track(
            args.out_dir, ver_key, args.verify_provider, ver_model,
            input_name="b3a_traps_raw", output_name="b3_verified_traps",
            pack_size=10, workers=min(args.workers, 2),
        )
    if args.track in ("b4b", "all") and args.b4b_calls > 0:
        run_b4b_adv_normal_track(
            args.out_dir, gen_key, args.provider, gen_model,
            num_calls=args.b4b_calls, pack_size=8, workers=args.workers,
        )
    if args.track in ("ood_traps", "all") and args.ood_calls > 0:
        run_b3a_traps_track(
            args.out_dir, gen_key, args.provider, gen_model,
            num_calls=args.ood_calls, pack_size=5, workers=args.workers, seed=args.seed, ood_mode=True,
        )
        run_b3b_verify_track(
            args.out_dir, ver_key, args.verify_provider, ver_model,
            input_name="ood_traps_raw", output_name="ood_traps",
            pack_size=10, workers=min(args.workers, 2),
        )

    print(f"\nGeneration complete in {time.time() - t0:.1f}s -> {args.out_dir}")


if __name__ == "__main__":
    main()
