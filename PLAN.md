# Hardcore Master Plan (v2.1 — Audited & Patched): Style 2 Universal Depth-Split Decision + Normal LLM Fusion

> **Audit Status:** All 5 critical bugs and 5 major bottlenecks caught in the independent adversarial review have been patched into this spec (causal-prefix exact equivariance, decoupled Mode/VoC MLPs, `M_legal <= 1` NaN guards, held-out `cal_voc` split, non-leaky flywheel, cross-model trap verification, per-sample `ScaledLoraLinear`, and pre-tokenized `g6e.xlarge` budgets).

---

## 0. Core Thesis & Verified Invariants

Turn a single frozen dense reasoning LLM (`Qwen/Qwen3-4B` for MVP, `Qwen/Qwen3-8B` for scale-up; $L = 36$ layers) into a **general-purpose, three-mode, two-speed inference engine** driven by one shared prefix forward pass:

1. **`FAST_DECISION` (Exit at layer $k^*$):** Bit-exact permutation-equivariant decision over an arbitrary dynamic list of $M \ge 2$ candidate options with **zero autoregressive decoding**.
2. **`SLOW_DECISION` (Continue $k^* \dots L-1$, Upper LoRA `scale=1.0`):** Reuses `<STATE>` $KV_{0..k^*-1}$ (re-encoding only short option tokens if batched independently), continues into `<think> ... </think>` reasoning, and emits a constrained legal option label.
3. **`NORMAL_LLM` (Continue $k^* \dots L-1$, Upper LoRA `scale=0.0`):** Exact zero-recompute continuation into untouched base LLM generation whenever a prompt is open-ended or outside bounded decision-making.

### Four Hard Invariants (Enforced by Automated Unit Tests)
- **Invariant 1 (Zero Prefix Corruption):** Base layers $0 \dots L-1$ remain **100% frozen**. Zero fast-path adapters exist inside layers $0 \dots k^*-1$.
- **Invariant 2 (Bit-Exact Normal LLM Preservation):** On standard open-ended prompts ($M=0$) with `upper_lora_scale = 0.0`, split continuation from $H_{k^*}$ matches monolithic base `Qwen3` logits within `max_abs_diff < 1e-4` (FP32) / `< 1e-2` (BF16).
- **Invariant 3 (Bit-Exact Option Permutation Equivariance):** Achieved via **Shared `<STATE>` Prefix + Independent Parallel Option Batching** (Section 1). End-to-end $\max_m |\pi_k(\sigma(m) \mid \sigma(s)) - \pi_k(m \mid s)| < 10^{-5}$ in FP32 for arbitrary $M \in [2, 16]$.
- **Invariant 4 (No Keyword/Tag-Cheating Mode Gate):** Mode Gate achieves **≥0.95 AUROC** separating adversarial fake-structured normal prompts (`<STATE><OPTIONS>` asking for open-ended critique/design) from adversarial positive decisions (containing words like `"compare"`, `"trade-offs"`, `"critique"`).

---

## 1. Exact Architecture & Tensor Spec

### Backbone & Split Point
- **MVP:** `Qwen/Qwen3-4B` ($L = 36$, $d = 2560$, `num_attention_heads=32`, `head_dim=128`, QK-Norm, ~8.0 GB BF16).
- **Scale-Up:** `Qwen/Qwen3-8B` ($L = 36$, $d = 4096$, ~16.0 GB BF16).
- **Split Point $k^*$:** Selected empirically from a 4-head parallel sweep over **$k \in \{8, 12, 16, 20\}$** (minimizing normalized validation error + escalation regret; expected $k^* \in \{12, 16\}$).

### Prompt Interface & Exact Causal-Equivariant Prefix Encoding
Structured decision inputs separate the shared state from index-free candidate options (no `id="m"` tokens inside option spans; unstructured prompts without `<OPTIONS>` default cleanly to $M=0 \rightarrow \texttt{NORMAL\_LLM}$—no fragile regex parser):
- **Shared State Prefix (`T_s` tokens):**
  ```text
  <STATE>
  {situation, rules, constraints; if external illegal options exist, list them explicitly}
  </STATE>
  ```
- **Independent Option Spans (`M` texts, no ordinal IDs):**
  Each option $m \in \{0, \dots, M-1\}$ is tokenized as `<OPT>{option_m_text}</OPT>` (length $L_m$).

**Two-Step Prefix Forward Pass (Solves Causal Leakage + RoPE Drift):**
1. **Shared `<STATE>` Prefill:** Run layers $0 \dots k^*-1$ **once** on `<STATE>` ($T_s$ tokens) → cache $(H_{k^*}^{\text{state}} \in \mathbb{R}^{T_s \times d},\; KV_{0..k^*-1}^{\text{state}})$.
2. **Parallel Independent Option Encoding (`FAST_DECISION` path):**
   - If $M > 0$, expand $KV_{0..k^*-1}^{\text{state}}$ as a read-only shared prefix (batch size $M$) and run layers $0 \dots k^*-1$ on the $M$ options **in parallel**, each attending **only to `<STATE>` and itself**, at **identical RoPE positions $[T_s, T_s + L_m)$**!
   - Result: $H_{k^*}^{\text{opt}, m} \in \mathbb{R}^{L_m \times d}$ has **zero causal cross-option leakage, zero RoPE distance drift, and zero slot-index leakage** → **provably exact permutation equivariance!**
   - **On Escalation (`SLOW_DECISION` or fake-structured `NORMAL_LLM` with $M>0$):** Keep $KV_{0..k^*-1}^{\text{state}}$ untouched (zero `<STATE>` recompute!) and run layers $0 \dots k^*-1$ **only on the short concatenated options block** ($\sim 1\text{--}2\text{ ms}$) to populate contiguous causal `DynamicCache` before entering layers $k^* \dots L-1$. On standard `NORMAL_LLM` ($M=0$), zero tokens are recomputed.

### Fast Exit Module $E_k$ (~22M Params, ~44 MB BF16, Bottlenecked at $d_e = 1024$)
Attached **strictly read-only** to $(H_{k^*}^{\text{state}}, \{H_{k^*}^{\text{opt}, m}\})$:

1. **Entry Bottleneck:**
   $$X^{\text{state}} = \text{RMSNorm}(H_{k^*}^{\text{state}}) W_{\text{down}} \in \mathbb{R}^{T_s \times d_e}, \qquad X^{\text{opt}, m} = \text{RMSNorm}(H_{k^*}^{\text{opt}, m}) W_{\text{down}} \in \mathbb{R}^{L_m \times d_e}$$

2. **State-Only Context Pooler (Strictly Option-Order Invariant):**
   - 4 learned queries $Q_{\text{ctx}} \in \mathbb{R}^{4 \times d_e}$ cross-attend **only over $X^{\text{state}}$** (8 heads + `RMSNorm` + 2-layer SwiGLU MLP, hidden $2048$) → mean-pooled $h_{\text{ctx}} \in \mathbb{R}^{d_e}$.

3. **Vectorized Per-Option Span Pooler (Zero Python Loops):**
   - Pad option tokens to `X_opts: [B, M_max, L_max, d_e]` with `opt_tok_mask: Bool[B, M_max, L_max]`.
   - Single batched `einsum` with learned query $q_{\text{opt}} \in \mathbb{R}^{d_e}$ + `masked_fill(-inf)` softmax → $V \in \mathbb{R}^{B \times M_{\max} \times d_e}$.

4. **Legal-Masked Cross-Option Comparison Transformer Block (<0.05 ms):**
   - Stack $C = [h_{\text{ctx}}, v_0, \dots, v_{M-1}] \in \mathbb{R}^{(M+1) \times d_e}$ with learned type embeddings (`TYPE_CTX` vs `TYPE_OPT`, **no positional embeddings**).
   - **Mask illegal options *before* self-attention** via `key_padding_mask = ~is_legal` so illegal options never contaminate $\tilde{h}_{\text{ctx}}$ or $\tilde{v}_{\text{legal}}$.
   - Apply 1 bidirectional Self-Attention + SwiGLU block → $[\tilde{h}_{\text{ctx}}, \tilde{v}_0, \dots, \tilde{v}_{M-1}]$.

5. **Head 1 — Bilinear Pointer Action Scorer:**
   $$z_m = \frac{(W_q \tilde{h}_{\text{ctx}})^\top (W_k \tilde{v}_m)}{\sqrt{512}} + w_u^\top \tilde{v}_m$$
   Apply legal mask ($z_m = -\infty$ for illegal options) + post-Stage-1 temperature $T_{\text{cal}}$ → $\pi_k(m \mid s)$.

6. **Head 2 — Decoupled Mode Gate MLP (Independent Weights, Trained in Stage 1, Frozen Thereafter):**
   - Separate 2-layer MLP (`d_e + 1 → 256 → 1`) taking **`concat([h_ctx, I[M > 0]])` ONLY** (takes `h_ctx` directly from Step 2 — completely decoupled from `u_k`, `d_Mahal`, and Stage-4 option head updates!).
   - Outputs $p_{\text{normal\_llm}}(s) = \sigma(o_{\text{mode}})$.

7. **Head 3 — Decoupled VoC Regressor MLP (Independent Weights, Initialized & Trained ONLY in Stage 3):**
   - Separate 2-layer SwiGLU MLP (`d_e + 8 → 512 → 1`) taking **`concat([stop_grad(h_ctx_tilde), u_k_safe])`**.
   - **NaN-Safe Uncertainty/Geometry Vector $u_k^{\text{safe}} \in \mathbb{R}^8$:**
     - When $M_{\text{legal}} \ge 2$:
       `[p_(1), p_(1)-p_(2), H / log(M_legal), log(M_legal), z_(1)-z_(2), LSE(z), d_Mahal(h_ctx), 1.0]`
     - When $M_{\text{legal}} = 1$:
       `[1.0, 1.0, 0.0, 0.0, 10.0, z_(1), d_Mahal(h_ctx), 1.0]` *(zero `0/0` NaNs!)*
     - When $M_{\text{legal}} = 0$:
       `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, d_Mahal(h_ctx), 0.0]` *(never evaluated by VoC loss)*
   - $d_{\text{Mahal}}(h_{\text{ctx}})$ uses frozen ID-decision mean/covariance $(\mu_{\text{dec}}, \Sigma_{\text{dec}}^{-1})$ fitted **on `cal_voc` after Stage 1**, strictly before Stage 3 begins.

### Exact Runtime Routing & Constrained Slow Decoding
1. Run `<STATE>` prefix through layers $0 \dots k^*-1$ → $(H_{k^*}^{\text{state}}, KV^{\text{state}})$.
2. If $M_{\text{legal}} = 0$: bypass $E_{k^*}$ → set Upper LoRA `scale=0.0` → continue $H_{k^*}^{\text{state}}$ through layers $k^* \dots L-1$ (`NORMAL_LLM`, 0 tokens recomputed).
3. Else encode $M$ options in parallel → run $E_{k^*}$:
   - **If $p_{\text{normal\_llm}}(s) > \tau_{\text{mode}}$:** Set Upper LoRA `scale=0.0`, run short option tokens through `0..k*-1`, continue `k*..L-1` as `NORMAL_LLM`.
   - **Else if $\hat{g}(s) > \tau_{\text{budget}}$ OR ($M_{\text{legal}} \ge 2$ and $\Delta_{12} < \tau_{\text{safety}}$):** Set Upper LoRA `scale=1.0`, run short option tokens through `0..k*-1`, continue `k*..L-1` into `<think> ... </think>\n<action>` followed by a **single-token constrained legal option letter (`A..P`)** (zero multi-token prefix collisions, no undefined `E_L`!).
   - **Else:** Return $\arg\max_{m \in A_{\text{legal}}} \pi_k(m \mid s)$ immediately.

### Per-Sample Upper-Only LoRA (`ScaledLoraLinear`)
- Wrap linear layers `[q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj]` **strictly on layers $k^* \dots 35$** with a custom `ScaledLoraLinear` accepting `lora_scale: Tensor[B, 1, 1]` (`0.0` for `NORMAL_LLM`, `1.0` for `SLOW_DECISION`).
- Enables single mixed-mode batches and short-circuits `lora_B(lora_A(x))` completely when `scale == 0.0`.
- Shared chat template stays neutral (never instructs `<action>` in the system prompt so base `NORMAL_LLM` behavior is untouched).

---

## 2. Dataset Architecture (65,000 Examples | Cross-Model Verified | ~3,900 API Calls)

| Bucket | Count | Source & Generator | Pack Size & Cap | API Calls |
| --- | --- | --- | --- | --- |
| **B1. Broad Knowledge & Tool Decisions** | 28,000 | Free HF: MMLU-Pro, ARC, OpenBookQA, CommonsenseQA, LogiQA, BoolQ, ToolBench-MC (incl. 15% synthetic illegal-option masking + adversarial positive decisions containing `"compare"`/`"trade-offs"`) | — | **0** |
| **B2. Multi-Domain Operational Decisions** | 12,000 | **Dedicated `build_b2_generate_solve_prompt`** on ModelScope `Qwen/Qwen4-35B-A3B` across 8 domains × 20 sub-scenario templates (incl. 20% explicit illegal-option masks) | **8 / call**, `max_tokens=8192` | **1,500** |
| **B3a. Synthetic Deceptive Rule-Twist Traps** | 5,000 | ModelScope `Qwen/Qwen4-35B-A3B` Track C generate+solve with JSON array `<legal_actions>` (fixes comma-split bug!) | **5 / call**, `max_tokens=8192` | **1,000** |
| **B3b. Cross-Model Trap Verification** | *(verifies B3a)* | **Different model family / thinking ON** (Groq `qwen/qwen3.8-27b` or `DeepSeek` + Python verifier for numeric traps) — eliminates same-model blind-spot confirmation bias! Drop all disagreements. | **10 / call** | **500** *(Groq/DeepSeek)* |
| **B3c. Deep Native `<think>` SFT Traces** | 7,000 | Rejection-sampled native `<think>` traces (`enable_thinking=True` on ModelScope `Qwen4-35B-A3B` + local `Qwen3-4B` rejection sampling on hard MMLU-Pro/LogiQA/verified traps so `Qwen3-4B`'s exploratory reasoning isn't flattened!) | **4 / call** | **~1,250** *(+ local 4B)* |
| **B4a. Standard Normal-LLM Prompts** | 10,000 | Free HF: UltraChat, OpenHermes-2.5, Magicoder, GSM8K-open (`M=0`) | — | **0** |
| **B4b. Adversarial Fake-Structured Normal** | 3,000 | ModelScope `Qwen4-35B-A3B`: diverse prompts with `<STATE>/<OPTIONS>` asking for open-ended design, post-mortem, synthesis, or multi-step critique (balanced against B1/B2 `"compare"` decisions) | **8 / call**, `max_tokens=8192` | **375** |
| **Total** | **65,000** | Hybrid Free + Multi-Model Verified | — | **~4,125 ModelScope + ~500 Groq/DS** |

### Strict Zero-Leakage 4-Way Data Partition (Fixes Stage-3 & Stage-4 Leakage!)
- **`train_s1_s2` (51,000):** Used for Stage 1 ($E_k$) and Stage 2 (Upper LoRA SFT on hard subset). Includes a dedicated 2,000-item `replay_train` slice reserved for Stage 4 flywheel mixing.
- **`cal_voc` (6,000 decision states — COMPLETELY HELD OUT from Stage 1 & Stage 2!):** 2,000 easy + 2,000 hard + 2,000 verified traps. Exclusively used for post-Stage-1 temperature scaling $T_{\text{cal}}$, Mahalanobis $(\mu_{\text{dec}}, \Sigma_{\text{dec}}^{-1})$, and Stage 3 on-policy VoC calibration. *(Zero `NORMAL_LLM` items in VoC loss.)*
- **`val_id` (3,000):** Strictly untouched by training, calibration, or flywheel replay.
- **`val_ood_traps` (1,500):** 2 held-out domains (*aerospace/maritime dispatch* + *legal clause arbitration*), **adversarially paraphrased by a different model** to strip `"RULE OVERRIDE"`/`"However, rule #7"` generator boilerplate, plus **manual human audit of 200 items** and 300 unseen fake-structured normal prompts.
- **`val_normal_llm` (500):** Open-ended reasoning/chat/code eval.

---

## 3. Hardcore Training Protocol (4 Stages, Pre-Tokenized for `g6e.xlarge`)

### Pre-Tokenization Step (Eliminates 4-vCPU Bottleneck)
Before Stage 1, tokenize every `<STATE>` and every `<OPT>` span **once offline** into Arrow/Parquet token-ID lists. During training, PyTorch `collate_fn` randomly permutes option token-ID lists in microseconds with zero BPE string overhead.

### Stage 1: Simultaneous 4-Layer Parallel Sweep & $E_k$ Training (~5–7 hrs on 1× L40S)
- Load frozen `Qwen3-4B` in BF16 with `low_cpu_mem_usage=True`.
- Run one frozen forward pass through layers `0..19` under `torch.no_grad()`, attaching **4 parallel $E_k$ modules** at $k \in \{8, 12, 16, 20\}$ (6 epochs, AdamW `lr=3e-4`, cosine decay, batch size 64).
- **Stage-1 Loss (Action + Independent Mode Gate only; VoC head is NOT instantiated yet):**
  $$\mathcal{L}_{\text{S1}} = \mathbb{I}[M_{\text{legal}} \ge 2]\,\mathcal{L}_{\text{CE}}^{\text{smooth}=0.05}\big(\pi_k(\cdot \mid s), y_{\text{opt}}\big) + 0.5\,\mathcal{L}_{\text{BCE}}\big(p_{\text{normal\_llm}}(s), y_{\text{mode}}\big)$$
- **Post-Stage-1 Selection & Calibration (strictly on held-out `cal_voc`):**
  1. Pick optimal $k^* = \arg\min_k (\text{err}_{\text{val}} + \gamma \cdot \text{escalation\_regret})$ among `{8, 12, 16, 20}`.
  2. Fit scalar temperature $T_{\text{cal}}$ on `cal_voc`.
  3. Fit and freeze $(\mu_{\text{dec}}, \Sigma_{\text{dec}}^{-1})$ on `cal_voc` ID decision `h_ctx` embeddings.

### Stage 2: Upper-Layer LoRA SFT ($k^* \dots 35$ Only) (~5–7 hrs on 1× L40S)
- Freeze layers `0..35` and $E_{k^*}$. Train `ScaledLoraLinear` (`r=16, alpha=32`) strictly on layers `k*..35` using the ~7,000 native `<think>...</think>\n<action>X</action>` traces from `train_s1_s2` (never touching `cal_voc`).
- **Unit Test Gate (`tests/test_zero_recompute.py`):** Verify `scale=0.0` matches monolithic base `Qwen3-4B` (`<1e-4` FP32) and `scale=1.0` beats fast-exit $E_{k^*}$ by ≥+8–15% on `cal_voc` traps.

### Stage 3: Unbiased On-Policy Local VoC Calibration (Strictly on Held-Out `cal_voc`, ~5–6 hrs)
- **Runtime parity:** Run on-policy rollouts on the **6,000 unseen `cal_voc` decision states** using the **exact same chat template and constrained `<action>A..P</action>` decoder** as serving (batched `torch.compile` FlashAttention-2 or parity-checked vLLM, $G=4$ on hard/traps, $G=1$ on easy) → obtain true local $\bar{R}_{\text{think}}^{\text{local}}(s)$ and $\bar{c}(s)$.
- Evaluate frozen $E_{k^*}$ on `cal_voc` → realized fast correctness $R_{\text{fast}}(s) = \mathbb{I}[\arg\max_{m \in A_{\text{legal}}} \pi_k(m \mid s) = y^*]$ (eliminates the `+0.125–0.25` $\sum \pi^2$ upward bias!).
- Compute unbiased VoC target:
  $$g(s) = \bar{R}_{\text{think}}^{\text{local}}(s) - R_{\text{fast}}(s) - \lambda_{\text{tok}}\bar{c}(s) - \lambda_{\text{prefill}}$$
- Initialize and train **only `VoCHeadMLP`** (leaving $\pi_k$, trunk, `ModeGateMLP`, and Mahalanobis stats 100% frozen!) using Huber + Pairwise Margin Ranking loss (<5 min).

### Stage 4: Clean Self-Supervised Flywheel Proof (~2 hrs)
- Split the 500 held-out *aerospace/maritime* OOD states into **350 adaptation stream + 150 untouched OOD test** (plus monitor *legal arbitration* retention).
- **Freeze `W_down`, `Q_ctx` cross-attention, `ModeGateMLP`, and Mahalanobis stats** (guaranteeing zero Mode Gate or OOD drift!).
- Across Rounds 1–3: collect escalated states where `SLOW_DECISION` emitted a confident pseudo-label $\hat{y}_{\text{slow}}$ (**zero oracle $y^*$ peeking!**), mix 50/50 with `replay_train` (never `val_id`), fine-tune **only** `q_opt` + Cross-Option Transformer + Bilinear Pointer Head for 2 epochs, refresh `VoCHeadMLP` on `cal_voc` + pseudo-labeled stream, and measure escalation drop on the 150 untouched OOD test items.

---

## 4. Non-Strawman Baselines & Honest Evaluation Protocol

Run **all 5 systems inside the exact same PyTorch + `torch.compile` + FlashAttention-2 runtime** on 1× L40S (BF16), reporting both **short-context (`T ≈ 512`)** and **long-context (`T ≈ 4096`)** regimes across per-slice metrics (`val_id_easy`, `val_id_hard`, `val_ood_traps`, `val_normal_llm`):

| System | Fair Parity Spec | What It Tests |
| --- | --- | --- |
| **B-1a / B-1b. Strong Tiny DM + VoC + Full Qwen3-4B** | Pretrained `Qwen3-0.6B` AND `Qwen3-1.7B` equipped with the **exact same $E + u_k + \text{VoC}$ head** on their final layer + full `Qwen3-4B + Upper LoRA` | True competitive baseline (tests whether 16 layers of 4B beats a smaller standalone model on trap accuracy & long-context prefill savings) |
| **B-2. Iso-FLOP Standalone DM** | Pretrained `Qwen3-1.7B` fine-tuned as standalone decision model | Value of shared 4B backbone + seamless fallback |
| **B-3. Naive v1 `<THINK>`-in-Softmax Fusion** | Original v1 spec (fixed slot head + `<THINK>` inside action softmax) | Ablation proving Fix 1A equivariance + decoupled VoC beats v1 across variable $M$ |
| **B-4. Always-Slow Qwen3-4B (+ Upper LoRA)** | Full `<think>` decode on every decision | Accuracy ceiling & slow latency baseline |
| **Ours: Depth-Split Fusion v2.1** | Frozen `Qwen3-4B` + $E_{k^*}$ + Upper LoRA, swept across $\tau_{\text{budget}}$ | Full Pareto frontier |

---

## 5. Realistic AWS Budget (`g6e.xlarge`: 1× L40S 48 GB, 4 vCPUs, 32 GiB RAM, 400 GB EBS)

| Stage | GPU Hours (`Qwen3-4B`) | Spot (~\$1.00/hr) | On-Demand (\$1.86/hr) |
| --- | --- | --- | --- |
| Stage 1: Pre-tokenize + 4-layer sweep + `cal_voc` calibration | 7 hrs | ~\$7 | ~\$13 |
| Stage 2: Upper-layer LoRA SFT (7k native `<think>` traces) | 6 hrs | ~\$6 | ~\$11 |
| Stage 3: On-policy 6k `cal_voc` rollouts + `VoCHeadMLP` fit | 6 hrs | ~\$6 | ~\$11 |
| Stage 4: Flywheel + 4 strong baselines + full `T=512`/`T=4096` Pareto eval | 25 hrs | ~\$25 | ~\$47 |
| Buffer (~1.3×) + 400 GB gp3 EBS + S3 checkpoint sync | 16 hrs | ~\$21 | ~\$36 |
| **Grand Total (`Qwen3-4B`)** | **~60 GPU-hrs** | **~\$65** | **~\$118** |
| **Grand Total (`Qwen3-8B` scale-up)** | **~100 GPU-hrs** | **~\$110** | **~\$195** |

*(Memory rule for 32 GiB host RAM: always load models with `low_cpu_mem_usage=True, torch_dtype=torch.bfloat16` and run FP32 unit tests on a 4-layer micro-Qwen3 or on-GPU FP32 for `4B` so host RAM never OOMs.)*

---

## 6. Build Order (Local \$0 AWS First)

1. **`src/prompt_format.py` + `src/exit_module.py` + `tests/test_permutation_equiv.py`:** Build Fix 1A (shared `<STATE>` + batched options), decoupled `ModeGateMLP`/`VoCHeadMLP`, NaN-safe `u_k`, legal-masked cross-option transformer, and prove `<1e-5` permutation equivariance + zero NaNs on `M ∈ {0, 1, 2, 8}` locally on CPU.
2. **`src/packing.py` upgrades + `scripts/build_free_datasets.py` + `scripts/generate_packed_data.py`:** Fix comma-split bug (JSON `<legal_actions>`), bump `max_tokens=8192`, add `B2` generator + cross-model `B3b` verifier (Groq/DeepSeek), generate the full 65k dataset locally (**\$0 AWS**).
3. **`src/fused_model.py` + `tests/test_zero_recompute.py` + Stage 1–4 training scripts:** Build `ScaledLoraLinear` + exact `Qwen3` `DynamicCache` split-forward and verify zero-recompute equivalence locally before launching AWS `g6e.xlarge`.
