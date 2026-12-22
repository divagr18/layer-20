<p align="center">
  <img src="docs/layer20-banner.svg" alt="Layer 20: a decision model and a full LLM in one Qwen3-4B." width="100%">
</p>

<p align="center">
  <a href="https://huggingface.co/divagr1925/Qwen3-4B-Layer20">Hugging Face</a> ·
  <a href="https://www.modelscope.ai/models/Spartan1925/Qwen3-4B-Layer20">ModelScope</a> ·
  <a href="https://github.com/divagr18/qwenputer">Qwenputer</a>
</p>

# The hybrid Qwen

**A decision model and a full LLM, living in the same 4B.**

Give Layer 20 a list of options and it picks one halfway through the network, before writing a single word. Ask it anything else and all of Qwen3-4B shows up to answer.

You deploy one model. It works out which one you need.

<p align="center">
  <img src="docs/demo.gif" alt="Layer 20 making a snap decision, thinking through a closer one, and then chatting as normal Qwen3-4B." width="100%">
</p>

## Snap. Think. Talk.

**Snap.** Clear choice? It exits at layer 20 with an answer. The other 16 layers never run.

**Think.** Close call? A small adapter switches on and it reasons briefly before choosing.

**Talk.** Not a choice at all? The adapter switches off and you get the original Qwen3-4B, weights untouched.

Use it wherever software has to choose and talk: agents picking their next step, support desks routing tickets, assistants that need to know when to act and when to explain.

## Try it

You'll need an NVIDIA GPU with about 12 GB of memory.

```bash
git clone https://github.com/divagr18/layer-20 && cd layer-20
pip install -r requirements.txt
hf download divagr1925/Qwen3-4B-Layer20 --local-dir checkpoints

python scripts/demo.py --cuda-graphs \
  --ask "A customer was charged twice for one order. What should support do?" \
  --options "Refund the duplicate" "Refund both charges" "Close the ticket"
```

Leave out `--options` and just talk to it.

## The trick

Qwen3-4B has 36 layers, and by layer 20 it has often made up its mind. We put a small head there to read the decision early, plus a switchable adapter above it for the hard ones. Together they add 85 MB to an 8 GB model.

<details>
<summary><b>Show me the numbers</b></summary>
<br>

Measured on an NVIDIA L40S with [DecisionBench v4](https://github.com/atlanai/decision-bench), which we never trained on.

| | Accuracy | Decisions per second | Tokens written |
|---|---|---|---|
| **Layer 20, snap** | 74.9% | **27.2** | **0** |
| Qwen3-4B, no thinking | 75.4% | 16.8 | 1 |
| **Layer 20, think** | 81.6% | | 84 |
| Qwen3-4B, full thinking | 84.7% | | 565 |

Layer 20 is a faster way to use Qwen, not a smarter Qwen. When accuracy matters most, full thinking is still in there. It can also mistake a short "don't pick, just compare these" request for a choice, so leave the options out when you want to chat. Speed was measured one request at a time in plain PyTorch on 268 of the 1,071 cases.

To reproduce: `scripts/compare_stock.py`, `scripts/ablate_gate1.py` and `scripts/eval_gate2.py`.

</details>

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
