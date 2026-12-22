<p align="center">
  <img src="docs/layer20-banner.svg" alt="Layer 20: a decision model and a full LLM in one Qwen3-4B." width="100%">
</p>

Layer 20 model: [Hugging Face](https://huggingface.co/divagr1925/Qwen3-4B-Layer20) · [ModelScope](https://www.modelscope.ai/models/Spartan1925/Qwen3-4B-Layer20)  
Qwenputer, a computer inside Qwen's weights: [GitHub](https://github.com/divagr18/qwenputer)

**Layer 20 is a hybrid model: Qwen3-4B with a decision model built in at its 20th layer.** Hand it a
question and some options, and it answers from the middle of the network. The last 16 layers don't
run and no text is generated. Hand it anything else and it's Qwen3-4B, all 36 layers, with its
original weights.

It works because Qwen has often settled on a choice long before it reaches its last layer. A small
head at layer 20 reads that choice straight out of the model's hidden state. If two options are too
close, the model switches on a LoRA in its upper layers and thinks before it picks.

Normally you'd deploy a decision model to choose and an LLM to talk. This is one deployment that
does both.

<p align="center"><img src="docs/demo.gif" alt="Layer 20 answering a refund question at layer 20, thinking through an expense rule, then writing a bedtime story as normal Qwen3-4B." width="100%"></p>

## One model, three ways through

```
layers 1-20     read the prompt and the options
layer 20        is this a choice? is there a clear winner?

  clear winner  ->  answer now, layers 21-36 never run
  close call    ->  layers 21-36 with the LoRA on, think, then pick
  not a choice  ->  layers 21-36 as they shipped, plain Qwen3-4B
```

The recording above shows all three. Asked what to do about a customer who was charged twice, the
model picks "Refund the duplicate charge" at layer 20, in 23 ms.

Then it gets a trickier one: managers can approve up to $500, or $2,000 for travel, and a manager
has a $1,200 flight. At layer 20 it leans the wrong way, 60% for sending it to a director. That
isn't a big enough lead, so it keeps going, works through the travel rule, and lands on "The manager
approves it".

The last prompt asks for a bedtime story. There's nothing to choose, so the LoRA stays off and Qwen
writes the story.

## Quickstart

```bash
git clone https://github.com/divagr18/layer-20 && cd layer-20
pip install -r requirements.txt
hf download divagr1925/Qwen3-4B-Layer20 --local-dir checkpoints
python scripts/demo.py --showcase --cuda-graphs
```

That runs the three prompts from the recording. To ask your own:

```bash
python scripts/demo.py --cuda-graphs \
    --ask "A customer was charged twice for the same order. What should support do?" \
    --options "Refund the duplicate charge" "Refund both charges" "Close the ticket"
```

Drop `--options` to chat. You need an NVIDIA GPU. The first run also downloads Qwen3-4B, about 8 GB.

## Inside layer 20

**The options are read side by side.** They go through the first 20 layers in the same pass as the
prompt. Each one sees the prompt but none of the others, and they all sit at the same positions, so
the order you list them in doesn't change their scores.

**The head reads and never writes.** It has 28M parameters. It takes the hidden states at layer 20,
compares the options, and gives each a probability. It also decides whether the request is a choice
at all. Nothing it does touches Qwen's own computation.

**The LoRA lives only above layer 20.** All three routes share the same first 20 layers, and when the
LoRA is off, the output is bit-for-bit identical to stock Qwen3-4B. The head and the LoRA add 85 MB
between them.

When a choice turns out to need thinking, the upper layers can also pick up from the work already
done instead of rereading the prompt ([`src/handoff.py`](src/handoff.py)). That starts to pay off on
prompts over about 800 tokens. The demo keeps it simple and rereads.

## Benchmarks

[DecisionBench v4](https://github.com/atlanai/decision-bench), 1,071 cases, on one L40S. It was never
used for training.

| | Accuracy | Tokens written | Decisions per second |
|---|---|---|---|
| **Layer 20, answering at layer 20** | 74.9 | **0** | **27.2** |
| Qwen3-4B, thinking off | 75.4 | 1 | 16.8 |
| **Layer 20, thinking on every case** | 81.6 | 84 | |
| Qwen3-4B, full thinking | **84.7** | 565 | |

Stopping at layer 20 is about 1.6x faster than Qwen's own quick answer, at about the same accuracy.
It doesn't make Qwen smarter: full thinking is still the most accurate, and it's still in there. Speed
was measured one request at a time in plain PyTorch, on 268 of the cases.

It isn't always right about what it's looking at. It sent all 1,299 of our held-out chat prompts to
plain Qwen, but in a later hand test it treated "Don't pick one, tell me what each is best at" as a
choice. It also confidently chose to delete a backup folder it hadn't made. Don't give it the last
word on anything you can't undo.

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
