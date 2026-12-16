<p align="center">
  <img src="docs/layer20-banner.svg" alt="Layer 20: a frozen Qwen3-4B that answers easy choices halfway through, and thinks only when it has to." width="100%">
</p>

Layer 20 model: [Hugging Face](https://huggingface.co/divagr1925/Qwen3-4B-Layer20) · [ModelScope](https://www.modelscope.ai/models/Spartan1925/Qwen3-4B-Layer20)  
Other projects: [Qwenputer](https://github.com/divagr18/qwenputer)

**Layer 20 turns a frozen Qwen3-4B into a hybrid decision and normal language model using an 83 MB plugin.** Base weights are never modified. A 54 MB read-only side head attached at layer 20 (out of 36) scores any dynamic list of choices with zero decoding; a 29 MB switchable LoRA on layers 20–35 handles hard `<think>` reasoning; and on normal open-ended prompts the gate switches the upper LoRA off so stock Qwen3-4B runs untouched.

<p align="center">
  <img src="docs/demo.gif" alt="Layer 20 live 3-gate demo on NVIDIA L40S: routine ops exits at layer 20 in 55.9 ms with zero decode tokens, an unseen OOD aviation trap escalates to upper LoRA thinking at 56.4 tok/s, and a fake-structured database comparison switches the LoRA off and streams stock Qwen3-4B at 59.5 tok/s." width="100%">
</p>

## Benchmarks

### Internal evaluation (`val_id`, unseen OOD traps, Easy OOD)

All splits have zero SHA-256 prompt overlap with training. `val_id` (`n = 2,406`) mixes 1,930 untouched public benchmark items (`MMLU-Pro`, `ARC`, `OBQA`, `CSQA`, `BoolQ`, `SciQ`) with 476 operational and trap decisions; `val_ood_traps` (`n = 344`) and `val_ood_easy` (`n = 159`) are held-out aerospace/maritime and legal arbitration domains.

| Method | `val_id` (`n=2,406`) | Public-only (`n=1,930`) | `val_ood_traps` (`n=344`) | `val_ood_easy` (`n=159`) | L40S `B=1` latency |
|---|---|---|---|---|---|
| Stock Qwen3-4B 1-tok (non-thinking) | 69.8 | 69.7 | 67.4 | **74.2** | 46.3 ms |
| Early exit `E_36` (full depth, 0 tok) | 67.8 | — | 67.4 | 72.3 | 103.1 ms |
| **Gate 1 `E_20` (layer 20, 0 tok)** | 70.0 | 69.2 | 69.2 | 70.4 | **55.8–60.6 ms** |
| Gate 2 Always-Slow (`<think>`) | 71.4 | 71.8 | 73.3 | 65.4 | 2,496 ms (CG) |
| **Layer 20 Fusion (25% esc)** | **73.0** | **72.8** | 72.1 | 69.8 | ~670 ms avg |
| **Layer 20 Fusion (40% esc)** | **73.3** | — | **75.6** | 67.3 | ~1,030 ms avg |
| **4-Depth Cascade (`12→20→28→36→<think>`)** | **73.2** | — | **75.6** | **72.3** | — |

On full `val_id`, Layer 20 Fusion beats Always-Slow with paired bootstrap and exact two-sided McNemar significance at both 25% escalation (`+1.66 pts`, 95% CI `[+0.25, +3.03]`, `p = 0.0228`) and 40% escalation (`+1.95 pts`, 95% CI `[+0.79, +3.08]`, `p = 0.00112`), and matches Always-Slow (`71.7%` vs `71.4%`) at 10% escalation. Across 3 independent 6-epoch training seeds (`42`, `123`, `777`), `E_20` reaches **`70.07% ± 0.21%`** accuracy, **`1.0000 ± 0.0000`** Mode Gate AUROC, and **`0.8533 ± 0.0042`** error-detection AUROC.

Normal-prompt fallback is bitwise identical to unmodified stock `Qwen/Qwen3-4B`: `torch.equal == True` (`max_abs_diff = 0.0`) on both monolithic `scale=0.0` and depth-split continuation (`L0..19 → E_20 → L20..35`), adding `+1.39 ms` TTFT on L40S (`43.64` vs `42.25 ms`).

### External zero-shot evaluation: Atlan DecisionBench v4 (`n = 1,071`)

Evaluated completely zero-shot on [atlanai/decision-bench](https://github.com/atlanai/decision-bench) (`bench-v4`, 35 real-world software JSON tasks, 11 categories, `0` invalid rows):

| Model / Path | Accuracy (all 1,071) | Text-only (949) | ECE (10-bin) | Log-Loss | Median latency |
|---|---|---|---|---|---|
| **Gate 1 `E_20` (0 tok)** | 68.0 | 68.0 | **0.055** | **0.827** | **98.0 ms** (A10G) |
| Stock Qwen3-4B 1-tok (non-thinking) | 75.0 | 76.0 | 0.219 | 2.224 | 139.2 ms (A10G) |
| **Margin-routed Fusion (40% esc)** | **76.3** | **76.8** | — | — | — |
| **Gate 2 Always-Slow (`<think>`)** | **78.8** | 78.4 | — | — | — |
| *Leaderboard: Qwen3-32B (8× larger)* | *79.6 (57 invalid)* | — | — | — | *373 ms* |
| *Leaderboard: Kev 4B* | *83.1* | — | — | — | *1,100 ms* |
| *Leaderboard: Amazon Nova Micro* | *66.4 (107 invalid)* | — | — | — | *735 ms* |

On DecisionBench's long JSON states, Layer-20 early exit runs **1.42× faster** than full-depth Stock 1-token (`98.0 ms` vs `139.2 ms`) with **4.0× better calibration** (`ECE 0.055` vs `0.219`). Under this unseen JSON format shift, simple temperature-calibrated **Top-2 probability margin** significantly outperformed the embedding-conditioned `VoCHeadMLP` across all budgets (`76.3%` vs `73.4%` at 40% escalation, `p = 4.7e-5`) — making calibrated margin the recommended zero-shot router.

<p align="center">
  <img src="docs/exit-timings.png" alt="Measured NVIDIA L40S StaticCache CUDA Graph timings: Gate 1 Fast Exit at 56 ms with 0 decode tokens, Gate 2 Slow Decision at 56.4 tok/s (2.50 s @ 138 tok), and Gate 3 Normal LLM at 59.6 tok/s (2.18 s @ 128 tok)." width="100%">
</p>

## Quickstart

```bash
git clone https://github.com/divagr18/layer-20 && cd layer-20
pip install -r requirements.txt
hf download divagr1925/Qwen3-4B-Layer20 --local-dir checkpoints
python scripts/demo.py --showcase --cuda-graphs
```

Single query:

```bash
python scripts/demo.py --cuda-graphs \
  --ask "CI failed on PR #412 with HTTP 503 during pip install. Zero tests failed." \
  --options "Retry the CI job" "Revert last 3 commits" "Request code changes"
```

Run all 27 architectural invariant tests (CPU, ~4s — verifies exact permutation equivariance, illegal-option isolation, NaN safety across `M_legal = 0..16`, and strict `torch.equal` LoRA bypass):

```bash
pytest -v tests/
```

## How Layer 20 works

1. **Shared frozen prefix (layers 0–19, zero LoRAs):** Encodes the `<STATE>` prompt once into `H_20` and `KV_{0..19}`. Each candidate option is encoded in parallel against `KV_{0..19}(state)` at **identical RoPE positions** `[T_s, T_s + L_m)` (`Fix 1A`) so option order cannot bias layer-20 scores (`1.33%` pairwise flip rate across 300 permuted pairs vs `27.33%` on serialized `<think>`).
2. **Read-only exit head at layer 20 (`54 MB`, `28.0M` params):** Pools state context (`StateContextPooler`) and option spans (`OptionSpanPooler`), runs a position-free bidirectional `CrossOptionBlock`, scores options via a temperature-calibrated bilinear pointer head (`T = 0.953`), and outputs both a decoupled `ModeGateMLP` (`p(NORMAL_LLM)`) and a `VoCHeadMLP`.
3. **Switchable upper-only LoRA (layers 20–35, `29 MB`, `14.7M` params):** Every `ScaledLoraLinear` sits strictly in layers 20–35. Gate 2 runs with `scale = 1.0` into `<think>...</think><action>X</action>`; Gate 3 runs with `scale = 0.0`, short-circuiting straight to `self.base(x)` so unmodified `Qwen3-4B` runs untouched.

### Honest caveats & ablations

- **Zero-decoding vs. early exit:** Roughly 95% of the `45×` (CUDA Graph) to `72×` (eager) latency gap against `<think>` comes from skipping autoregressive decoding. Early exit at layer 20 still saves `41%` prefill latency over full-depth `E_36` (`60.6 ms` vs `103.1 ms`) while beating `E_36` by `+2.2 pts` on `val_id` and `+3.8 pts` on DecisionBench (layers 29–36 specialize toward next-token vocab logits).
- **Prefix reuse on escalation:** Escalating to Gate 2 reuses the `<STATE>` prefix (`48.4%` of tokens on `val_id`, `67.1%` on `val_ood_traps`, `59.5%` on `val_ood_easy`) and recomputes the conventionally serialized `<OPTIONS>` block. Normal LLM (Gate 3) reuses `100%`.
- **Disentanglement (difficulty vs. domain shift):** Within the same unseen aerospace/legal domains, Easy OOD escalates `7.2×` less often than Hard ID (`5.7%` vs `41.1%` at `τ = 0.25`) and `1.5×` less often than Hard OOD traps (`28.3%` vs `42.4%` at `τ = 0.10`). Pure Mahalanobis OOD distance underperforms random routing.
- **Latent-space deliberation (null result):** Adding `R ∈ {1, 2, 4}` recurrent continuous-space refinement steps on top of frozen `H_20` (`exit_k20_latent.pt`) gave `~0%` accuracy lift across all splits (`+2.2 ms/step`), confirming hard traps require upper-layer depth and `<think>`.

Full measurements live in [`results/`](results) and [`QWEN_TEAM_BRIEF.md`](QWEN_TEAM_BRIEF.md).

## Model details

| | |
|---|---|
| Base | `Qwen/Qwen3-4B`, all base weights frozen and unchanged |
| Exit layer | Layer 20 of 36 (`55.6%` depth); optional `k = 12, 28, 36` heads included |
| Side exit head (`E_20`) | `28.0M` params (`54 MB` in bf16): `d_inner = 1024`, 4 state queries, position-free cross-option block, bilinear pointer head |
| Upper-stack LoRA | `14.7M` params (`29 MB` in bf16): 112 `ScaledLoraLinear` adapters (`r = 16, α = 32`) on layers 20–35 only |
| Normal LLM fallback | Bitwise `torch.equal` (`max_abs_diff = 0.0`) vs stock `Qwen/Qwen3-4B`; `+1.39 ms` TTFT on L40S |
| Inference acceleration | `StaticCache` dual CUDA Graphs (`scale = 1.0` & `0.0`): `56.4 tok/s` Gate 2 (`3.05×`), `59.6 tok/s` Gate 3 (`2.62×`) on L40S |

## Repository layout

- `src/exit_module.py` — `FastExitModule`, `CrossOptionBlock`, `LatentDeliberationBlock`, `ModeGateMLP`, `VoCHeadMLP`
- `src/fused_model.py` — `ScaledLoraLinear`, upper-stack injection, `DepthSplitFusedEngine`
- `src/cuda_graph_runner.py` — `StaticCache` dual CUDA Graph decoder and Gate 1 runner
- `src/prompt_format.py` — Fix 1A option-order-equivariant tokenization and collation
- `scripts/` — full training (`train_layer_sweep.py`, `train_upper_lora.py`, `calibrate_voc.py`, `train_depth_and_latent.py`), evaluation (`eval_rigorous.py`, `eval_decisionbench.py`, `bench_cuda_graphs.py`), and demo (`demo.py`, `record_demo.py`)
- `tests/` — 27 unit tests covering permutation equivariance, illegal-option isolation, NaN safety, and bitwise `torch.equal` fallback
- `results/` — saved JSON evaluation reports (`rigorous_val_id.json`, `rigorous_ood_and_perm.json`, `decisionbench_v4_report.json`, `cuda_graph_timings_l40s.json`)

## Citing

Author: [Divyansh Agrawal](https://orcid.org/0009-0003-0739-2473) (ORCID: [0009-0003-0739-2473](https://orcid.org/0009-0003-0739-2473)).

For the source code, cite the software entry below. GitHub's "Cite this repository" button reads [CITATION.cff](CITATION.cff).

```bibtex
@software{agrawal2026layer20,
  author  = {Agrawal, Divyansh},
  title   = {{Layer 20}: a depth-split early-exit decision gate inside a frozen language model},
  year    = {2026},
  version = {0.1.0},
  url     = {https://github.com/divagr18/layer-20},
  license = {MIT},
  note    = {Author ORCID: https://orcid.org/0009-0003-0739-2473}
}
```

For the Hugging Face model artifact:

```bibtex
@misc{agrawal2026layer20_model,
  author    = {Agrawal, Divyansh},
  title     = {{Qwen3-4B-Layer20}},
  year      = {2026},
  publisher = {Hugging Face},
  url       = {https://huggingface.co/divagr1925/Qwen3-4B-Layer20},
  license   = {Apache-2.0},
  note      = {Model artifact on frozen Qwen/Qwen3-4B. Author ORCID: https://orcid.org/0009-0003-0739-2473}
}
```

## License

The code is MIT. The model weights are Apache-2.0, trained as a lightweight adapter + exit module attached to frozen [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) (base weights unchanged).
