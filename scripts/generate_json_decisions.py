"""
Bucket B5: long, structured decision data (JSON records + written policy + typed options).

  1. generate : one call writes a policy plus `--pack` contrasting cases that share it.
                Neighbouring cases differ in a few facts, so the answer has to come from the record.
  2. solve    : two independent solvers answer each case blind (never shown the proposed answer),
                each with its own option order. A case is kept only if both match the author.
  3. finalize : dedup, reject anything overlapping evaluation data, shuffle options, split by
                policy group, and write a QC report plus a readable review file.

Every step is resumable: re-running skips completed batches and retries failed ones.

  python scripts/generate_json_decisions.py --target 500
  python scripts/generate_json_decisions.py --step finalize
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from scripts.generate_packed_data import CheckpointedTrack, get_api_key
from src.packing import (
    PROVIDER_CONFIG,
    _shingles,
    call_chat_completion,
    deduplicate_records,
    detect_contradictions,
    detect_cross_refs,
    extract_tag,
    load_env,
    strip_global_think,
)

# Written from general knowledge of these fields, not from any benchmark's tasks.
DOMAINS: dict[str, list[str]] = {
    "finance_ops": ["expense claim against travel policy", "invoice matching exceptions", "card dispute reason", "loan covenant status", "payment hold or release", "revenue recognition timing"],
    "commerce": ["return eligibility", "catalogue attribute conflict", "promotion stacking", "fulfilment source selection", "seller listing violation", "price-match request"],
    "customer_support": ["ticket queue assignment", "refund or replacement", "escalation level", "account recovery path", "service credit eligibility", "duplicate ticket handling"],
    "legal_contracts": ["clause deviation level", "renewal notice validity", "assignment consent", "data-processing term gap", "signature authority", "governing document precedence"],
    "software_engineering": ["alert severity", "change approval requirement", "log-based failure cause", "dependency upgrade risk", "rollback or fix forward", "code owner selection"],
    "agent_control": ["tool to call next", "ask, act or stop", "whether a tool result satisfies the goal", "permission for a requested action", "which memory record is current", "retry or hand off"],
    "data_quality": ["record match or not", "schema mapping", "conflicting source precedence", "anomaly or expected change", "column semantic type", "unit mismatch"],
    "documents": ["document type", "whether evidence supports a claim", "latest valid version", "missing required section", "field extraction choice", "retention class"],
    "trust_safety": ["content policy action", "appeal outcome", "account risk tier", "age-gating requirement", "report priority", "impersonation finding"],
    "people_ops": ["leave eligibility", "interview stage outcome", "policy exception approval", "onboarding blocker", "training requirement", "shift swap approval"],
}
# Never used for training: measures transfer to fields the head has not seen.
HELD_OUT_DOMAINS: dict[str, list[str]] = {
    "insurance_claims": ["coverage determination", "claim documentation gap", "deductible application", "subrogation referral"],
    "energy_utilities": ["outage crew dispatch", "meter reading exception", "tariff assignment", "maintenance deferral"],
}
# Added for the 10k run so topics do not repeat; the first PILOT_BATCHES batches keep their original plan.
PILOT_BATCHES = 192
MORE_DOMAINS: dict[str, list[str]] = {
    "logistics": ["carrier selection", "customs hold reason", "delivery exception handling", "damaged freight liability", "storage zone assignment", "route re-plan or wait", "cold-chain breach outcome", "container release"],
    "procurement": ["supplier approval", "three-quote rule exception", "purchase order change", "contract renewal route", "supplier risk rating", "sole-source justification", "goods receipt mismatch"],
    "healthcare_admin": ["appointment slot type", "referral completeness", "prior authorisation route", "billing code conflict", "records release request", "bed assignment priority", "supply reorder"],
    "property_management": ["maintenance responsibility", "deposit deduction", "lease renewal terms", "inspection follow-up", "tenant application status", "service charge query", "contractor assignment"],
    "education_admin": ["admission document status", "extension request", "credit transfer", "fee waiver", "timetable clash resolution", "assessment moderation route", "attendance intervention"],
    "travel_hospitality": ["rebooking option", "compensation entitlement", "room allocation", "cancellation fee", "loyalty tier adjustment", "group booking exception", "overbooking resolution"],
    "telecom": ["fault diagnosis route", "plan migration", "number porting status", "credit limit action", "site visit priority", "roaming charge dispute", "contract exit fee"],
    "security_ops": ["incident classification", "access request approval", "vulnerability patch window", "alert triage", "credential rotation need", "vendor access review", "data exposure response"],
    "manufacturing": ["batch release", "nonconformance disposition", "line stoppage cause", "calibration status", "engineering change route", "rework or scrap", "supplier lot acceptance"],
    "public_services": ["permit application outcome", "benefit eligibility", "inspection priority", "records request exemption", "grant scoring band", "fee category", "complaint routing"],
    "research_ops": ["ethics review route", "sample validity", "dataset access tier", "reviewer conflict", "experiment rerun need", "authorship eligibility", "equipment booking priority"],
    "media_publishing": ["rights clearance", "correction or retraction", "publication slot", "contributor payment", "image licence fit", "embargo status", "style exception"],
    "finance_ops": ["credit note approval", "tax treatment of a line item", "intercompany mismatch", "refund to original method", "vendor bank detail change", "accrual or prepayment"],
    "commerce": ["back-order handling", "gift card dispute", "listing category", "bundle eligibility", "warranty path", "delivery promise"],
    "customer_support": ["bug report or usage question", "goodwill credit size", "contact channel", "outage communication", "subscription pause", "identity check result"],
    "legal_contracts": ["liability cap applicability", "termination ground", "confidentiality exception", "notice period calculation", "amendment validity", "indemnity trigger"],
    "software_engineering": ["test failure ownership", "feature flag rollout step", "incident commander action", "cache or database fault", "release blocker", "retry policy", "schema migration safety"],
    "agent_control": ["which sub-task comes next", "whether to trust a tool output", "budget exceeded action", "which file to edit", "stop condition met", "conflicting user instructions", "parallel or sequential calls"],
    "data_quality": ["late-arriving data", "duplicate customer merge", "outlier treatment", "null handling", "reference data version", "pipeline rerun scope"],
    "documents": ["signature completeness", "redaction need", "translation version", "attachment relevance", "form routing", "expiry status"],
    "trust_safety": ["seller verification", "coordinated behaviour finding", "refund abuse signal", "minor safety escalation route", "advert approval", "account linkage"],
    "people_ops": ["overtime eligibility", "relocation support band", "expense advance", "probation outcome", "contractor or employee process", "grievance route"],
}
SETTINGS = [
    "a regional hospital group", "a mid-size online retailer", "a city council", "a logistics firm with depots in several countries", "a university", "a software company selling to banks",
    "a family-run hotel chain", "a national charity", "an airline", "a food manufacturer", "a housing association", "a payments start-up", "a mobile network", "a museum", "a construction contractor",
    "a pharmaceutical lab", "a video games studio", "a car rental company", "a public library network", "an agricultural cooperative", "a news publisher", "a recruitment agency", "a rail operator",
    "a fashion marketplace", "a cloud hosting provider", "a credit union", "a veterinary clinic group", "a sports events organiser", "a shipping port", "an online tutoring platform", "a furniture maker",
    "a water company's supplier", "a film distributor", "an accountancy practice", "a security services company", "a research institute", "a grocery delivery service", "a translation bureau", "a robotics company", "a theatre",
]
LENGTHS = {"short": (150, 300), "medium": (350, 700), "long": (800, 1300)}
SKILLS = [
    "a precedence rule between two applicable policies",
    "a date or deadline calculation",
    "a numeric threshold that needs one or two arithmetic steps",
    "an exception that overrides the default rule",
    "conflicting records where one source is authoritative",
    "a missing or stale field that changes the outcome",
    "a straightforward lookup with several irrelevant fields",
    "a judgement about free-text notes against written criteria",
]
LAYOUTS = ("json", "json", "yaml_like", "sections")


def plan_batch(idx: int, seed: int) -> dict[str, Any]:
    """Deterministic diversity plan. One batch in eight uses a held-out domain."""
    rng = random.Random(seed * 1_000_003 + idx)
    if idx >= PILOT_BATCHES:
        held_out = idx % 40 == 7
        pool = HELD_OUT_DOMAINS if held_out else {d: DOMAINS.get(d, []) + MORE_DOMAINS.get(d, []) for d in DOMAINS | MORE_DOMAINS}
        domain = rng.choice(sorted(pool))
        return {
            "batch": idx, "domain": domain, "held_out": held_out, "topic": rng.choice(pool[domain]), "setting": rng.choice(SETTINGS),
            "length": rng.choices(list(LENGTHS), weights=[3, 4, 3])[0], "n_options": rng.choice([2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9]),
            "skills": rng.sample(SKILLS, 2), "layout": rng.choice(LAYOUTS),
        }
    held_out = idx % 8 == 7
    pool = HELD_OUT_DOMAINS if held_out else DOMAINS
    domain = sorted(pool)[(idx // 8 if held_out else idx - idx // 8) % len(pool)]
    return {
        "batch": idx,
        "domain": domain,
        "held_out": held_out,
        "topic": rng.choice(pool[domain]),
        "length": rng.choices(list(LENGTHS), weights=[3, 4, 3])[0],
        "n_options": rng.choice([2, 2, 3, 3, 4, 4, 5, 6, 7, 8, 9]),
        "skills": rng.sample(SKILLS, 2),
        "layout": rng.choice(LAYOUTS),
    }


def build_generate_prompt(plan: dict[str, Any], pack: int) -> tuple[str, str]:
    lo, hi = LENGTHS[plan["length"]]
    setting = f" Setting: {plan['setting']}." if plan.get("setting") else ""
    system = (
        "You write realistic decision cases for testing software that must pick one option from a list. "
        "Be exact: every case must have one correct option that follows from the policy and the record alone. "
        "Output only the requested XML blocks."
    )
    user = f"""Field: {plan['domain'].replace('_', ' ')}. Decision: {plan['topic']}.{setting}

Write ONE shared policy and option list, then {pack} cases that use them.

Policy: the written rules someone would follow for this decision, including {plan['skills'][0]} and {plan['skills'][1]}. State any tie-break. A reader must never need outside knowledge.
Options: a JSON object with exactly {plan['n_options']} entries, mapping a short snake_case key to a one-sentence meaning. Keep the meanings similar in length and tone. Do not hint at which is usually right.
Cases: each `<record>` is one valid JSON object of about {lo}-{hi} words, looking like a real export from a business system: nested objects, lists, IDs, timestamps, notes, and fields that do not matter. Use realistic names and values.

Rules:
- Cases 1 and 2 must be nearly identical, with one or two changed facts that change the correct option.
- Across the cases, use as many different correct options as possible.
- Never state or hint at the answer in the record (no "recommended_action" or similar field, no note giving the conclusion).
- Work out dates and arithmetic explicitly in `<reasoning>`, using only facts in the policy and record.
- Each case stands alone; never mention another case.

Format:
<instructions>One or two sentences telling the decider what to choose.</instructions>
<policy>Full policy text.</policy>
<options>{{"key_one": "Meaning.", "key_two": "Meaning."}}</options>
<case id="1">
<record>{{...}}</record>
<reasoning>3-6 sentences.</reasoning>
<answer>key_one</answer>
</case>"""
    return system, user


def _json(text: str) -> Any:
    clean = text.strip()
    if clean.startswith("```"):
        clean = clean.strip("`").removeprefix("json").strip()
    try:
        return json.loads(clean)
    except json.JSONDecodeError:
        return None


def parse_generated(content: str, plan: dict[str, Any], source: str) -> tuple[list[dict[str, Any]], Counter]:
    """Parse one generated pack. Returns valid rows and a count of why the others were dropped."""
    import re

    _, body = strip_global_think(content)
    dropped: Counter = Counter()
    # The author sometimes drafts a pack and then rewrites it in the same reply. Only the final version counts.
    restart = body.lower().rfind("<instructions")
    if restart > 0 and "<case" in body[restart:]:
        body = body[restart:]
    head = body.split("<case", 1)[0]
    instructions, policy = extract_tag(head, "instructions"), extract_tag(head, "policy")
    options = _json(extract_tag(head, "options"))
    if not instructions or not policy or not isinstance(options, dict) or not 2 <= len(options) <= 16:
        dropped["bad_header"] += 1
        return [], dropped
    options = {str(k).strip(): str(v).strip() for k, v in options.items()}

    rows = []
    found = re.finditer(r'<case\s+id=["\']?(\d+)["\']?\s*>(.*?)</case>', body, flags=re.DOTALL | re.IGNORECASE)
    for m in {m.group(1): m for m in found}.values():
        record = _json(extract_tag(m.group(2), "record"))
        answer, why = extract_tag(m.group(2), "answer"), extract_tag(m.group(2), "reasoning")
        if not isinstance(record, dict):
            dropped["bad_record_json"] += 1
        elif answer not in options:
            dropped["answer_not_an_option"] += 1
        elif not why or detect_cross_refs(why) or detect_contradictions(why):
            dropped["bad_reasoning"] += 1
        else:
            rows.append({
                "sample_id": f"b5_{plan['batch']:05d}_{m.group(1)}",
                "group": plan["batch"], "domain": plan["domain"], "held_out": plan["held_out"],
                "plan": plan, "instructions": instructions, "policy": policy, "record": record,
                "options": options, "answer": answer, "trace": why, "source": source,
            })
    return rows, dropped


def _yaml_like(value: Any, indent: int = 0) -> str:
    pad = "  " * indent
    if isinstance(value, dict):
        return "\n".join(
            f"{pad}{k}:\n{_yaml_like(v, indent + 1)}" if isinstance(v, (dict, list)) and v else f"{pad}{k}: {json.dumps(v, ensure_ascii=False)}"
            for k, v in value.items()
        )
    if isinstance(value, list):
        return "\n".join(
            f"{pad}-\n{_yaml_like(v, indent + 1)}" if isinstance(v, (dict, list)) and v else f"{pad}- {json.dumps(v, ensure_ascii=False)}"
            for v in value
        )
    return pad + json.dumps(value, ensure_ascii=False)


def render_state(row: dict[str, Any]) -> str:
    """Vary the layout so the head learns the content, not one wrapper."""
    layout, rec = row["plan"]["layout"], row["record"]
    if layout == "json":
        return f"Instructions: {row['instructions']}\n\nState:\n" + json.dumps({"policy": row["policy"], "record": rec}, ensure_ascii=False)
    if layout == "yaml_like":
        return f"{row['instructions']}\n\nPolicy:\n{row['policy']}\n\nRecord:\n{_yaml_like(rec)}"
    return f"## Task\n{row['instructions']}\n\n## Policy\n{row['policy']}\n\n## Record\n" + json.dumps(rec, ensure_ascii=False, indent=1)


def build_solve_prompt(rows: list[dict[str, Any]], solver: int, seed: int) -> tuple[str, str]:
    system = (
        "You are a careful reviewer. Solve each case from scratch using only its own policy and record. "
        "If the policy and record do not determine exactly one option, answer INVALID."
    )
    parts = [
        f"Solve these {len(rows)} independent cases. Check every date, number and exception.",
        "For each, output exactly:",
        '<solve id="N"><check>Brief working.</check><answer>option_key or INVALID</answer></solve>',
        "",
    ]
    for i, r in enumerate(rows, 1):
        keys = list(r["options"])
        random.Random(f"{seed}-{solver}-{r['sample_id']}").shuffle(keys)
        opts = "\n".join(f"- {k}: {r['options'][k]}" for k in keys)
        parts.append(f"[CASE {i}]\n{render_state(r)}\n\nOptions:\n{opts}\n")
    return system, "\n".join(parts)


def parse_solutions(content: str, rows: list[dict[str, Any]]) -> dict[str, str]:
    import re

    _, body = strip_global_think(content)
    out = {}
    for m in re.finditer(r'<solve\s+id=["\']?(\d+)["\']?\s*>(.*?)</solve>', body, flags=re.DOTALL | re.IGNORECASE):
        i = int(m.group(1)) - 1
        if 0 <= i < len(rows):
            out[rows[i]["sample_id"]] = extract_tag(m.group(2), "answer")
    return out


def _run(pending: list[int], worker: Callable[[int], str], workers: int, tag: str) -> int:
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(worker, b): b for b in pending}
        for n, f in enumerate(as_completed(futs), 1):
            try:
                msg = f.result()
            except Exception as exc:
                failed += 1
                msg = f"FAILED {type(exc).__name__}: {str(exc)[:160]}"
            print(f"  [{tag} {n}/{len(pending)}] batch {futs[f]}: {msg}", flush=True)
    return failed


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def step_generate(out_dir: Path, call: Callable, n_batches: int, pack: int, workers: int, seed: int) -> int:
    ckpt = CheckpointedTrack(out_dir, "b5_raw")
    pending = [i for i in range(n_batches) if not ckpt.is_done(i)]

    def worker(i: int) -> str:
        plan = plan_batch(i, seed)
        content, source = call("author", *build_generate_prompt(plan, pack))
        rows, dropped = parse_generated(content, plan, source)
        if not rows:
            raise ValueError(f"no valid cases {dict(dropped)}")  # stays pending, so a re-run retries it
        ckpt.record_batch(i, rows)
        return f"{len(rows)}/{pack} valid {dict(dropped) or ''}"

    return _run(pending, worker, workers, "generate")


def step_solve(out_dir: Path, call: Callable, solver: int, pack: int, workers: int, seed: int, agreed_only: bool = False) -> int:
    rows = read_jsonl(out_dir / "b5_raw.jsonl")
    if agreed_only:  # a case the first solver rejected can never be kept, so do not pay for a second opinion
        s1 = {r["sample_id"]: r["answer"] for r in read_jsonl(out_dir / "b5_solver1.jsonl")}
        rows = [r for r in rows if s1.get(r["sample_id"]) == r["answer"]]
    path = out_dir / f"b5_solver{solver}.jsonl"
    seen = {r["sample_id"] for r in read_jsonl(path)}
    todo = [r for r in rows if r["sample_id"] not in seen]
    # Never put cases sharing a policy in one call: the solver could compare them.
    todo.sort(key=lambda r: (int(r["sample_id"].rsplit("_", 1)[1]), r["group"]))
    batches: list[list[dict[str, Any]]] = []
    for r in todo:
        if batches and len(batches[-1]) < pack and all(x["group"] != r["group"] for x in batches[-1]):
            batches[-1].append(r)
        else:
            batches.append([r])

    import threading

    lock = threading.Lock()

    def worker(b: int) -> str:
        chunk = batches[b]
        content, source = call(f"solver{solver}", *build_solve_prompt(chunk, solver, seed))
        got = parse_solutions(content, chunk)
        if not got:
            raise ValueError("no parsable answers")
        with lock, path.open("a", encoding="utf-8") as f:
            for sid, ans in got.items():
                f.write(json.dumps({"sample_id": sid, "answer": ans, "source": source}) + "\n")
        return f"{len(got)}/{len(chunk)} answered"

    return _run(list(range(len(batches))), worker, workers, f"solver{solver}")


def eval_shingles() -> set[str]:
    """8-word shingles from every evaluation set, used only to reject overlapping rows."""
    texts = [json.dumps(c["state"], ensure_ascii=False) for c in read_jsonl(ROOT / "data" / "decisionbench_v4" / "cases.jsonl")]
    for s in ("val_id", "val_ood_traps", "val_ood_easy"):
        texts += [r["state"] for r in read_jsonl(ROOT / "data" / "processed" / f"{s}.jsonl")]
    out: set[str] = set()
    for t in texts:
        out |= _shingles(t, k=8)
    return out


def finalize(out_dir: Path, seed: int, banned: set[str]) -> dict[str, Any]:
    raw = read_jsonl(out_dir / "b5_raw.jsonl")
    s1 = {r["sample_id"]: r["answer"] for r in read_jsonl(out_dir / "b5_solver1.jsonl")}
    s2 = {r["sample_id"]: r["answer"] for r in read_jsonl(out_dir / "b5_solver2.jsonl")}
    outcome: Counter = Counter()
    kept, rejected = [], []
    for r in raw:
        a, b = s1.get(r["sample_id"]), s2.get(r["sample_id"])
        if a is not None and a != r["answer"] and b is None:
            b = a  # rejected by the first solver; the second was never asked
        if a is None or b is None:
            outcome["not_solved_yet"] += 1
            continue
        state = render_state(r)
        verdict = "kept" if a == b == r["answer"] else ("invalid" if "INVALID" in (a, b) else "disagree")
        if verdict == "kept" and len(_shingles(state, k=8) & banned) > 3:
            verdict = "overlaps_eval"
        outcome[verdict] += 1
        if verdict != "kept":
            rejected.append({"sample_id": r["sample_id"], "why": verdict, "author": r["answer"], "solver1": a, "solver2": b})
            continue
        keys = list(r["options"])
        random.Random(f"{seed}-final-{r['sample_id']}").shuffle(keys)
        kept.append({
            "sample_id": r["sample_id"], "bucket": "b5_json_decision", "domain": r["domain"], "group": r["group"],
            "state": state, "options": [f"{k}: {r['options'][k]}" for k in keys], "legal_mask": [True] * len(keys),
            "target_idx": keys.index(r["answer"]), "is_normal_llm": False, "is_trap": False, "trace": r["trace"],
            "source": r["source"], "split": "dev_ood" if r["held_out"] else ("dev" if r["group"] % (10 if r["group"] < PILOT_BATCHES else 50) == 0 else "train"),
        })
    # Contrast pairs are near-identical on purpose, so only drop duplicates ACROSS policy groups.
    firsts, dup = deduplicate_records([{"group": g, "state": next(k["state"] for k in kept if k["group"] == g)} for g in sorted({k["group"] for k in kept})])
    ok_groups = {f["group"] for f in firsts}
    kept = [k for k in kept if k["group"] in ok_groups]

    for split in ("train", "dev", "dev_ood"):
        with (out_dir / f"b5_{split}.jsonl").open("w", encoding="utf-8") as f:
            f.writelines(json.dumps(k, ensure_ascii=False) + "\n" for k in kept if k["split"] == split)
    with (out_dir / "b5_rejected.jsonl").open("w", encoding="utf-8") as f:
        f.writelines(json.dumps(x) + "\n" for x in rejected)

    # Shortcut check: always picking the longest option should score near chance.
    chance = statistics.mean(1 / len(k["options"]) for k in kept) if kept else 0.0
    longest = statistics.mean(max(range(len(k["options"])), key=lambda i: len(k["options"][i])) == k["target_idx"] for k in kept) if kept else 0.0
    words = sorted(len(k["state"].split()) for k in kept)
    solved = sum(v for k, v in outcome.items() if k != "not_solved_yet")
    report = {
        "raw_cases": len(raw), "outcome": dict(outcome), "keep_rate": round(outcome["kept"] / max(solved, 1), 3),
        "solver_agreement": round(statistics.mean(s1[i] == s2[i] for i in s1.keys() & s2.keys()), 3) if s1.keys() & s2.keys() else None,
        "duplicate_groups_dropped": dup, "final": len(kept), "splits": dict(Counter(k["split"] for k in kept)),
        "domains": dict(Counter(k["domain"] for k in kept)), "n_options": dict(sorted(Counter(len(k["options"]) for k in kept).items())),
        "answer_position": dict(sorted(Counter(k["target_idx"] for k in kept).items())),
        "state_words_p10_p50_p90": [words[int(len(words) * q)] for q in (0.1, 0.5, 0.9)] if words else [],
        "shortcut_longest_option_acc": round(longest, 3), "chance_acc": round(chance, 3),
    }
    (out_dir / "b5_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    sample = random.Random(seed).sample(kept, min(25, len(kept)))
    with (out_dir / "b5_review.md").open("w", encoding="utf-8") as f:
        for k in sample:
            opts = "\n".join(f"- {'**[ANSWER]** ' if i == k['target_idx'] else ''}{o}" for i, o in enumerate(k["options"]))
            f.write(f"# {k['sample_id']} ({k['domain']})\n\n{k['state']}\n\n{opts}\n\nWhy: {k['trace']}\n\n---\n\n")
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--step", choices=["all", "generate", "solve", "finalize"], default="all")
    ap.add_argument("--target", type=int, default=500, help="Approximate number of kept cases")
    ap.add_argument("--expected-keep", type=float, default=0.65)
    ap.add_argument("--pack", type=int, default=4, help="Cases per generation call")
    ap.add_argument("--solve-pack", type=int, default=3, help="Cases per solver call")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--solver2-workers", type=int, default=None)
    ap.add_argument("--chunk", type=int, default=300, help="Generate and check this many packs at a time")
    ap.add_argument("--provider", choices=list(PROVIDER_CONFIG), default="modelscope")
    ap.add_argument("--model", default=None, help="Author and solver 1")
    ap.add_argument("--solver2-provider", choices=list(PROVIDER_CONFIG), default=None)
    ap.add_argument("--solver2-model", default=None, help="Use a different model family where possible")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "data" / "raw_b5")
    ap.add_argument("--author-thinking", action="store_true", help="About 4x slower; solvers check answers either way")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    failed, banned = 0, eval_shingles()
    if args.step != "finalize":
        env = load_env(ROOT / ".env")
        p2 = args.solver2_provider or args.provider
        model = args.model or PROVIDER_CONFIG[args.provider]["default_model"]
        model2 = args.solver2_model or PROVIDER_CONFIG[p2]["default_model"]
        if (p2, model2) == (args.provider, model):
            print("WARNING: both solvers are the author's own model, so shared mistakes will not be caught.")
        roles = {"author": (args.provider, model), "solver1": (args.provider, model), "solver2": (p2, model2)}
        keys = {p: get_api_key(env, p) for p, _ in roles.values()}

        def call(role: str, system: str, user: str) -> tuple[str, str]:
            provider, name = roles[role]
            res = call_chat_completion(
                keys[provider], name, system, user, provider=provider,
                max_tokens=32768 if provider == "deepseek" else 16384,
                temperature=0.8 if role == "author" else 0.2,
                enable_thinking=args.author_thinking if role == "author" else True,
                timeout=120, stream=True,
            )
            if res["finish_reason"] == "length":
                raise ValueError("response was cut off")
            return res["content"], f"{provider}:{name}"

        n_batches = round(args.target / args.expected_keep / args.pack)
        # Work in chunks so a stopped run always leaves finished, usable data behind
        for upto in [*range(args.chunk, n_batches, args.chunk), n_batches]:
            failed = 0
            if args.step in ("all", "generate"):
                failed += step_generate(args.out_dir, call, upto, args.pack, args.workers, args.seed)
            if args.step in ("all", "solve"):
                failed += step_solve(args.out_dir, call, 1, args.solve_pack, args.workers, args.seed)
                failed += step_solve(args.out_dir, call, 2, args.solve_pack, args.solver2_workers or args.workers, args.seed, agreed_only=True)
            print(f"CHUNK {upto}/{n_batches}", json.dumps({k: v for k, v in finalize(args.out_dir, args.seed, banned).items() if k in ("raw_cases", "outcome", "final", "splits")}), flush=True)
    print(json.dumps(finalize(args.out_dir, args.seed, banned), indent=2))
    if failed:
        print(f"{failed} batches failed; re-run the same command to retry them.")


if __name__ == "__main__":
    main()
