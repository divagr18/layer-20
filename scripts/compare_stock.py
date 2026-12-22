"""
The three comparisons that decide what Layer 20 can claim over stock Qwen3-4B. Run on an idle GPU.

  throughput  decisions per second at several batch sizes: Gate 1 (20 layers + head) vs stock one-token answer (36 layers)
  brief       stock Qwen kept short: told to be brief, reasoning without think mode, or thinking cut at a token budget
  confidence  stock one-token probabilities on the calibration split and the test splits, for temperature scaling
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
from src.packed_prefix import encode_packed_batch
from src.prompt_format import collate_pretokenized_batch, format_slow_options_block, format_state_prefix, pretokenize_sample

QUICK = "Respond with ONLY the single winning option letter inside <action>X</action>."
FINISH = "finish with ONLY the single winning option letter inside <action>X</action>."
# name: (instruction, thinking mode on, new-token limit, also cut the reasoning at these budgets)
STYLES = {
    "think_cut": (f"Think it through, then {FINISH}", True, 256, [32, 64, 96, 128, 192, 256]),
    "think_brief": (f"Think very briefly: at most three short sentences inside <think>. Then {FINISH}", True, 512, []),
    "reason_first": (f"First give the deciding reason in one or two short sentences, then {FINISH}", False, 256, []),
}


def read(p: Path) -> list[dict]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").split("\n") if x.strip()]


def benchmark() -> list[dict]:
    return [case_to_decision_record(c) for c in read(ROOT / "data/decisionbench_v4/cases.jsonl")]


def prompt(tok, r, instruction, thinking=True) -> str:
    msg = f"{format_state_prefix(r['state'])}\n{format_slow_options_block(r['options'])}\n{instruction}"
    text = tok.apply_chat_template([{"role": "user", "content": msg}], tokenize=False, add_generation_prompt=True)
    return text if thinking else text + "<think>\n\n</think>\n\n"


def left_pad(seqs, pad, device):
    n = max(map(len, seqs))
    ids = torch.tensor([[pad] * (n - len(s)) + s for s in seqs], device=device)
    mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in seqs], device=device)
    return ids, mask


def last_logits(model, ids, mask):
    # Padded rows need their own positions, otherwise a case's answer depends on its batch-mates
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    h = model.model(input_ids=ids, attention_mask=None if bool(mask.all()) else mask, position_ids=pos, use_cache=False).last_hidden_state[:, -1]
    return model.lm_head(h)


def letter_probs(model, tok, texts, records, device, letters, batch_size=8) -> list[list[float]]:
    ids = [tok.encode(t, add_special_tokens=False) for t in texts]
    out: list = [None] * len(ids)
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    for a in range(0, len(order), batch_size):
        idx = order[a : a + batch_size]
        logits = last_logits(model, *left_pad([ids[i] for i in idx], tok.pad_token_id, device))[:, letters].float()
        for row, i in zip(logits, idx):
            n = len(records[i]["options"])
            legal = torch.tensor(records[i].get("legal_mask") or [True] * n, device=device)
            out[i] = torch.softmax(row[:n].masked_fill(~legal, float("-inf")), -1).cpu().tolist()
    return out


def throughput(model, tok, head, k, args, device, letters):
    recs = benchmark()
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    samples = [pretokenize_sample(enc, r["state"], r["options"], legal_mask=r["legal_mask"], target_idx=r["target_idx"], prompt_format="chat") for r in recs]
    quick = [enc(prompt(tok, r, QUICK) + "<think>\n\n</think>\n<action>") for r in recs]
    order = sorted(range(len(recs)), key=lambda i: len(quick[i]))
    order = order[:: max(len(order) // args.cases, 1)]
    out = {"cases": len(order), "median_prompt_tokens": int(np.median([len(quick[i]) for i in order])), "rows": []}

    def ours(idx):
        b = collate_pretokenized_batch([samples[i] for i in idx], permute_options=False)
        h_s, h_o = encode_packed_batch(model, b, [k], device)[k]
        m = [b[n].to(device) for n in ("state_mask", "opt_tok_mask", "opt_valid_mask", "legal_mask")]
        return head(h_s, m[0], h_o, m[1], m[2], m[3]).action_probs.argmax(-1).tolist()

    def stock(idx):
        logits = last_logits(model, *left_pad([quick[i] for i in idx], tok.pad_token_id, device))[:, letters].float()
        for row, i in zip(logits, idx):
            row[len(recs[i]["options"]) :] = float("-inf")
        return logits.argmax(-1).tolist()

    ours(order[-4:]), stock(order[-4:])
    for bs in args.batch_sizes:
        groups = [order[a : a + bs] for a in range(0, len(order), bs)]
        row = {"batch_size": bs}
        for name, fn in (("gate1", ours), ("stock", stock)):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                times, ok = [], 0
                for rep in range(args.reps):
                    ok = 0
                    torch.cuda.synchronize()
                    t = time.perf_counter()
                    for g in groups:
                        ok += sum(p == recs[i]["target_idx"] for p, i in zip(fn(g), g))
                    torch.cuda.synchronize()
                    times.append(time.perf_counter() - t)
                row[name] = {"per_second": round(len(order) / float(np.median(times)), 1), "accuracy": round(ok / len(order), 4), "peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}
            except torch.OutOfMemoryError:
                row[name] = {"per_second": None, "error": "out of memory"}
        if row["gate1"]["per_second"] and row["stock"]["per_second"]:
            row["speedup"] = round(row["gate1"]["per_second"] / row["stock"]["per_second"], 2)
        out["rows"].append(row)
        print("THROUGHPUT", json.dumps(row), flush=True)
    return out


def brief(model, tok, args, device, letters):
    recs = benchmark()[: args.limit or None]
    out = {}
    for name in args.styles:
        instruction, thinking, cap, budgets = STYLES[name]
        texts = [prompt(tok, r, instruction, thinking) for r in recs]
        ids = [tok.encode(t, add_special_tokens=False) for t in texts]
        order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
        answers: list = [None] * len(ids)
        for a in range(0, len(order), args.batch_size):
            idx = order[a : a + args.batch_size]
            x, m = left_pad([ids[i] for i in idx], tok.pad_token_id, device)
            gen = model.generate(x, attention_mask=m, do_sample=False, max_new_tokens=cap, pad_token_id=tok.pad_token_id)[:, x.shape[1] :].tolist()
            for g, i in zip(gen, idx):
                answers[i] = [t for t in g if t != tok.pad_token_id]
            if (a // args.batch_size) % 20 == 0:
                print(f"  {name} {a + len(idx)}/{len(order)}", flush=True)

        def finish(token_lists):
            """Close the reasoning and take the most likely letter, exactly as the no-thinking baseline is read."""
            closed = []
            for t, g in zip(texts, token_lists):
                body = tok.decode(g, skip_special_tokens=True)
                closed.append(t + (body.split("</think>")[0].rstrip() + "\n</think>\n\n<action>" if thinking else body.split("<action>")[0].rstrip() + "\n<action>"))
            return [int(np.argmax(p)) for p in letter_probs(model, tok, closed, recs, device, letters)]

        def result(pred, lengths, forced):
            return {"accuracy": round(float(np.mean([p == r["target_idx"] for p, r in zip(pred, recs)])), 4), "mean_tokens": round(float(np.mean(lengths)), 1), "forced": forced,
                    "ok": [int(p == r["target_idx"]) for p, r in zip(pred, recs)], "tokens": lengths}

        end = tok.encode("</think>", add_special_tokens=False)[0]
        if budgets:
            for b in budgets:
                cut = [g[: min(b, g.index(end) if end in g else b)] for g in answers]
                out[f"{name}_{b}"] = result(finish(cut), [len(c) for c in cut], len(cut))
        else:
            natural = [parse_action_letter(tok.decode(g, skip_special_tokens=True), len(r["options"]), r["legal_mask"]) for g, r in zip(answers, recs)]
            forced = finish(answers)
            out[name] = result([n if n >= 0 else f for n, f in zip(natural, forced)], [len(g) for g in answers], sum(n < 0 for n in natural))
            out[name]["samples"] = [tok.decode(answers[i])[-300:] for i in order[:3]]
        for key, v in out.items():
            if key.startswith(name):
                print("BRIEF", key, {q: v[q] for q in ("accuracy", "mean_tokens", "forced")}, flush=True)
    return out


def confidence(model, tok, args, device, letters):
    sets = {"cal_voc": read(ROOT / "data/processed/cal_voc.jsonl"), "decisionbench": benchmark()}
    sets |= {n: read(ROOT / f"data/processed/{n}.jsonl") for n in ("val_id", "val_ood_traps")}
    out = {}
    for name, recs in sets.items():
        recs = [r for r in recs if not r.get("is_normal_llm") and r.get("options") and int(r.get("target_idx", -1)) >= 0][: args.limit or None]
        probs = letter_probs(model, tok, [prompt(tok, r, QUICK) + "<think>\n\n</think>\n<action>" for r in recs], recs, device, letters)
        out[name] = {"probs": probs, "target": [int(r["target_idx"]) for r in recs]}
        print("CONFIDENCE", name, len(recs), round(float(np.mean([int(np.argmax(p)) == t for p, t in zip(probs, out[name]["target"])])), 4), flush=True)
    return out


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("test", choices=["throughput", "brief", "confidence"])
    ap.add_argument("--model", default="Qwen/Qwen3-4B")
    ap.add_argument("--head", type=Path, default=None, help="throughput: a Gate 1 head trained with --prompt-format chat")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--cases", type=int, default=256)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--styles", nargs="+", choices=list(STYLES), default=list(STYLES))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "compare_stock")
    args = ap.parse_args()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device("cuda")
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).to(device).eval()
    letters = torch.tensor([tok.encode(chr(65 + i), add_special_tokens=False)[0] for i in range(16)], device=device)
    if args.test == "throughput":
        m = torch.load(args.head, map_location="cpu", weights_only=False)
        head = FastExitModule(d_model=m["d_model"], d_inner=m["d_inner"]).to(device, torch.bfloat16).eval()
        head.load_state_dict(m["state_dict"])
        out = throughput(model, tok, head, m["k"], args, device, letters)
    else:
        out = (brief if args.test == "brief" else confidence)(model, tok, args, device, letters)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"{args.test}.json").write_text(json.dumps(out), encoding="utf-8")
    print(f"{args.test.upper()}_DONE", flush=True)


if __name__ == "__main__":
    main()
