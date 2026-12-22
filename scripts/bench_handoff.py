"""
What does handing a case from Gate 1 to Gate 2 save, and does it change the answer? (DecisionBench, one request at a time)

For each case: Gate 1, then time to Gate 2's first token by (a) encoding the whole prompt again, (b) continuing
from Gate 1. With --answers N, also writes N full answers both ways and compares them.
Run it on an otherwise idle GPU.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.calibrate_voc import parse_action_letter
from scripts.eval_decisionbench import case_to_decision_record
from src.exit_module import FastExitModule
from src.fused_model import inject_upper_lora, set_upper_lora_scale
from src.handoff import continue_from_gate1, gate1_forward, generate_from_gate1
from src.prompt_format import collate_pretokenized_batch, format_slow_options_block, format_state_prefix, pretokenize_sample


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, (time.perf_counter() - t) * 1000


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--head", type=Path, required=True, help="A Gate 1 head trained with --prompt-format chat")
    ap.add_argument("--lora-ckpt", type=Path, required=True)
    ap.add_argument("--cases", type=int, default=300, help="Cases to time, spread evenly over the benchmark")
    ap.add_argument("--answers", type=int, default=100, help="Of those, cases to answer in full both ways")
    ap.add_argument("--max-new-tokens", type=int, default=384)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "handoff.json")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(dev).eval()
    meta = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    inject_upper_lora(model, split_k=int(meta["split_k"]), r=int(meta["rank"]), alpha=float(meta["alpha"]), dropout=0.0)
    assert not model.load_state_dict(meta["lora_state"], strict=False).unexpected_keys
    model.to(dev)
    hm = torch.load(args.head, map_location="cpu", weights_only=False)
    assert hm["k"] == meta["split_k"], "Gate 1 depth and LoRA start must match"
    head = FastExitModule(d_model=hm["d_model"], d_inner=hm["d_inner"]).to(dev, torch.bfloat16).eval()
    head.load_state_dict(hm["state_dict"])

    enc = lambda s: tok.encode(s, add_special_tokens=False)
    cases = [json.loads(l) for l in (ROOT / "data/decisionbench_v4/cases.jsonl").read_text(encoding="utf-8").split("\n") if l.strip()]
    pick = np.unique(np.linspace(0, len(cases) - 1, args.cases).round().astype(int))
    full = set(np.unique(np.linspace(0, len(pick) - 1, args.answers).round().astype(int)).tolist()) if args.answers else set()

    rows = []
    for i, c in enumerate(pick):
        r = case_to_decision_record(cases[c])
        batch = collate_pretokenized_batch([pretokenize_sample(enc, r["state"], r["options"], legal_mask=r["legal_mask"], target_idx=r["target_idx"], prompt_format="chat")], permute_options=False)
        msg = f"{format_state_prefix(r['state'])}\n{format_slow_options_block(r['options'])}"
        ids = enc(tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True))
        t_ids = torch.tensor([ids], device=dev)
        gate1 = lambda: gate1_forward(model, head, batch, hm["k"], dev)
        reps = {"gate1": [], "g2_fresh": [], "g2_handoff": []}
        set_upper_lora_scale(model, 1.0)
        for _ in range(4 if i == 0 else 3):  # median of 3; the very first case also warms up
            (_, g1), ms = timed(gate1)
            reps["gate1"].append(ms)
            (logits, _, reused), ms = timed(lambda: continue_from_gate1(model, ids, g1, lora_scale=1.0))
            reps["g2_handoff"].append(ms)
            fresh, ms = timed(lambda: model(t_ids, use_cache=True, logits_to_keep=1).logits[0, -1])
            reps["g2_fresh"].append(ms)
        row = {"id": r["id"], "prompt_tokens": len(ids), "reused": reused, "same_first_token": int(logits.argmax()) == int(fresh.argmax()), **{k: float(np.median(v[-3:])) for k, v in reps.items()}}
        if i in full:
            _, g1 = gate1()
            (a, _), row["answer_handoff_ms"] = timed(lambda: generate_from_gate1(model, ids, g1, lora_scale=1.0, max_new_tokens=args.max_new_tokens, eos_id=tok.eos_token_id, pad_id=tok.pad_token_id))
            b, row["answer_fresh_ms"] = timed(lambda: model.generate(t_ids, attention_mask=torch.ones_like(t_ids), do_sample=False, max_new_tokens=args.max_new_tokens, pad_token_id=tok.pad_token_id)[0, len(ids) :].tolist())
            pred = [parse_action_letter(tok.decode(x, skip_special_tokens=True), len(r["options"]), r["legal_mask"]) for x in (a, b)]
            row |= {"same_text": a == b, "same_choice": pred[0] == pred[1], "ok_handoff": int(pred[0] == r["target_idx"]), "ok_fresh": int(pred[1] == r["target_idx"]), "new_tokens": len(a)}
        rows.append(row)
        if (i + 1) % 50 == 0:
            print(f"  [{i + 1}/{len(pick)}]", flush=True)

    med = lambda k: round(float(np.median([r[k] for r in rows if k in r])), 2)
    mean = lambda k: round(float(np.mean([r[k] for r in rows if k in r])), 4)
    s = {"gpu": torch.cuda.get_device_name(), "n": len(rows), "tokens_reused": round(sum(r["reused"] for r in rows) / sum(r["prompt_tokens"] for r in rows), 4),
         "median_ms": {k: med(k) for k in ("gate1", "g2_fresh", "g2_handoff")}, "p95_ms": {k: round(float(np.percentile([r[k] for r in rows], 95)), 2) for k in ("gate1", "g2_fresh", "g2_handoff")},
         "same_first_token": mean("same_first_token")}
    if full:
        s |= {"answers": len(full), **{k: mean(k) for k in ("same_text", "same_choice", "ok_handoff", "ok_fresh", "new_tokens")}, "answer_median_ms": {"handoff": med("answer_handoff_ms"), "fresh": med("answer_fresh_ms")}}
    args.out.write_text(json.dumps({**s, "rows": rows}), encoding="utf-8")
    print("HANDOFF_DONE", json.dumps(s), flush=True)


if __name__ == "__main__":
    main()
