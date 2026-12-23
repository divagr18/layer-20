<p align="center">
  <img src="docs/layer20-banner.svg" alt="Layer 20: a decision model and a full LLM in one Qwen3-4B." width="100%">
</p>

Layer 20 model: [Hugging Face](https://huggingface.co/divagr1925/Qwen3-4B-Layer20) · [ModelScope](https://www.modelscope.ai/models/Spartan1925/Qwen3-4B-Layer20)  
Qwenputer, a computer inside Qwen's weights: [GitHub](https://github.com/divagr18/qwenputer)

**Layer 20 is a hybrid model: both an LLM and a decision model, with a built-in early exit gate.**

It's Qwen3-4B with the gate at layer 20. Easy decisions exit there, hard ones keep going and think,
and everything else runs as normal Qwen3-4B.

<p align="center"><img src="docs/demo.gif" alt="Layer 20 answering a refund question at layer 20, thinking through an expense rule, then writing a bedtime story as normal Qwen3-4B." width="100%"></p>

The recording runs three prompts through the same model: a support decision that exits at layer 20,
an expense-policy decision that goes on to think, and a story request that runs as normal Qwen3-4B.

Software that both decides and talks usually needs two models, a classifier for the choices and an
LLM for everything else. Here the decision model is an 85 MB add-on that shares Qwen's own layers, so
there's one model to load and serve.

## How the gate works

<p align="center"><img src="docs/gate.png" alt="Three panels. a: an attention mask where each option sees the prompt and itself but no other option. b: the layer 20 hidden states are pooled, compared and scored, and the prompt alone decides whether this is a decision. c: three layer stacks for exit, think and LLM." width="100%"></p>

A decision request is a prompt plus a list of options. Both go through Qwen's first 20 layers in a
single pass, using the attention mask in panel **a**. Each option can attend to the prompt and to
itself, but not to the other options, and every option starts at the same position. To Qwen, each
option looks like it came straight after the prompt, so the order of the list doesn't affect the
scores. Each one is phrased as a question: "Proposed option: ... Is this the best option for the state
above?"

At layer 20, a 28M-parameter head reads the hidden states (panel **b**). It pools the prompt into one
vector and each option into another, then runs a small attention block over them so the options can be
compared with each other. The result is a probability for every option. A separate classifier uses the
pooled prompt, and whether any options were given, to predict if the request is a decision at all.

Those two outputs pick the route (panel **c**):

| Gate output | Route | What runs |
|---|---|---|
| A decision, with a clear lead | **Exit** | Nothing more. The top option is the answer. |
| A decision, but the top two are close | **Think** | Layers 21-36 with the LoRA on. The model writes a short `<think>` block, then its answer. |
| Not a decision | **LLM** | Layers 21-36 with the LoRA off, which is normal Qwen3-4B. |

"Close" means the top two options are less than 0.3 apart in probability. About 20% of DecisionBench
cases fall under that. Raise `--min-margin` to think more often, or lower it to exit more often.

Qwen's weights are frozen throughout. The head only reads hidden states, and the LoRA exists only in
layers 21-36, so all three routes share identical lower layers. With the LoRA off, the logits matched
stock Qwen3-4B bit for bit in our checks.

## Continuing past layer 20

<p align="center"><img src="docs/handoff.png" alt="Two grids of layers against tokens. a: the gate computes layers 1 to 20 for every token. b: thinking reuses the prompt's part of that work, and computes the options and layers 21 to 36." width="100%"></p>

When the gate picks **Think**, layers 1-20 have already processed the prompt. The gate's prompt starts
with exactly the same tokens as the thinking prompt, so that work can be kept: the attention cache for
layers 1-20 and the hidden states at layer 20 (panel **b**, blue). The options are read again, this
time as one lettered list, because the model needs to see them together to reason about them.

On DecisionBench this reuses 84% of the prompt tokens in the lower layers. Time until thinking starts,
on an L40S:

| Prompt length | Starting over | Continuing from layer 20 |
|---|---|---|
| Under 800 tokens | **50 ms** | 53 ms |
| 800-1,600 tokens | 62 ms | **55 ms** |
| 1,600-3,200 tokens | 113 ms | **80 ms** |

It helps on long prompts and does nothing for short ones. The code is in
[`src/handoff.py`](src/handoff.py). The demo script doesn't use it yet and starts over.

## Quickstart

```bash
git clone https://github.com/divagr18/layer-20 && cd layer-20
pip install -r requirements.txt
hf download divagr1925/Qwen3-4B-Layer20 --local-dir checkpoints
python scripts/demo.py --showcase --cuda-graphs
```

This runs the three prompts from the recording. It needs an NVIDIA GPU, and the first run downloads
Qwen3-4B (about 8 GB). To ask your own question:

```bash
python scripts/demo.py --cuda-graphs \
    --ask "A customer was charged twice for the same order. What should support do?" \
    --options "Refund the duplicate charge" "Refund both charges" "Close the ticket"
```

Without `--options` it runs as a normal chat model. The demo accepts up to 8 options and a 256-token
prompt. Use `--max-state-len` for longer prompts. The model itself was built for up to 16 options.

## Benchmarks

[DecisionBench v4](https://github.com/atlanai/decision-bench) has 1,071 decisions over JSON records
from real software tasks. None of it was used for training. Everything ran on one L40S.

| | Accuracy | Tokens written | Decisions per second |
|---|---|---|---|
| **Layer 20, exit** | 74.9 | **0** | **27.2** |
| Qwen3-4B, thinking off | 75.4 | 1 | 16.8 |
| **Layer 20, think** | 81.6 | 84 | |
| Qwen3-4B, full thinking | **84.7** | 565 | |

Thinking off is the fair comparison for the exit. It also answers immediately, but it runs all 36
layers and generates a token. Exiting at layer 20 is about 1.6x faster at about the same accuracy. The
exit score is the average of three training runs, and speed was measured on 268 of the cases, one at a
time, in plain PyTorch.

The **Think** row forces every case to think. It uses about a seventh of the tokens of full thinking
and scores 3 points lower. If accuracy matters more than speed, use Qwen's full thinking, which is
still available with the LoRA off.

We also checked whether the gate can tell decisions from chat, using 1,299 held-out chat prompts and
3,821 decisions. 439 of the chat prompts came with a list of options, to look like decisions. All the
chat went to normal Qwen, and at most one decision was misrouted in each of three training runs.

## Training

Only the head and the LoRA are trained.

The head learned from about 32,000 examples, roughly 9,700 of them ordinary chat and maths prompts so
it could learn what isn't a decision. Another 8,289 decisions over realistic JSON records were added
later. Qwen models wrote and solved those, and a case was kept only when a separate DeepSeek check
agreed on the answer. They took DecisionBench accuracy from 68.5% to about 75%.

The LoRA learned from short reasoning traces, with the options shuffled so it couldn't learn to favour
a letter. We also trained a version on the extra JSON decisions. It scored 80.8%, no better than the
original, so the original is the one released. The other is in the model repo under `extras/`.

## Limits

- The gate can misread short requests. "Don't pick one. In three short sentences, tell me what each of
  these is best at" was treated as a decision. Leave the options out when you want a written answer.
- It can be confidently wrong. Asked about a `backup` folder that an agent hadn't created, it chose to
  delete it. Don't let it make irreversible decisions on its own.
- On routine decisions in fields it wasn't trained on (aerospace, maritime and legal, 159 cases), the
  exit scored 67.3% against 74.2% for Qwen with thinking off.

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
