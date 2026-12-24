# TinyGPT

A GPT-style language model I built from scratch: my own tokenizer, my own transformer, my own training loop. I trained it on recipes, so you give it the name of a dish and it writes the ingredients and the steps. It runs entirely in your browser, so there is no server and nothing to pay for.

**Try it: https://joshuacortes195.github.io/tinygpt/**

The page opens on a saved example. Nothing big is downloaded until you press Generate, and the button says how much it will be (110 MB with a GPU, 28 MB without one). After that the model stays on your device.

![Demo of the site](docs/demo.gif)

## What it does

- **Try it.** Type the name of a dish and watch the model write the recipe one token at a time, laid out like a cookbook page. Typos in the dish name are corrected before the model sees it. Sliders for temperature, top-k, top-p and length, plus a seed so runs are repeatable.
- **Look inside.** See how your text was split into tokens, what the model's top 10 guesses were at every step, and which earlier words each attention head was looking at.
- **Compare.** Run the same prompt through two models side by side.
- **How I built it.** Architecture, model stats and the real loss curves from training.

## How it works

```
text ──> BPE tokenizer ──> token + position embeddings
                                    │
                    ┌───────────────▼────────────────┐
                    │ LayerNorm → causal attention ─+ │
                    │ LayerNorm → MLP (GELU) ───────+ │  x N blocks
                    └───────────────┬────────────────┘
                                    ▼
                  LayerNorm → output layer (tied to embeddings)
                                    ▼
                        probabilities for the next token
```

- **Tokenizer:** byte-level BPE with a 4,096 token vocab, written in Python and ported to TypeScript. Both are tested against the same golden cases so they always produce identical ids.
- **Model:** decoder-only transformer with hand-written multi-head causal self-attention, pre-LayerNorm blocks, GELU MLPs and tied input/output embeddings. No `nn.Transformer`, no `nn.MultiheadAttention`, no Hugging Face.
- **Training:** AdamW, cosine schedule with warmup, gradient clipping, mixed precision on CUDA, and checkpoints that resume bit-for-bit.
- **Data:** recipes from [RecipeNLG](https://recipenlg.cs.put.poznan.pl/), about 329M tokens, each one a title, an ingredient list and directions. The dataset is for non-commercial research and education use, which is what this project is.
- **Browser:** the model is exported to ONNX and run with ONNX Runtime Web in a Web Worker. WebGPU when the browser has it, WebAssembly otherwise. A KV cache keeps each step from redoing the ones before it.

| Model | Parameters | Layers / heads / width | Context | Val loss | Training time |
| --- | --- | --- | --- | --- | --- |
| Recipes small | 10.5M | 5 / 6 / 384 | 256 | 1.537 | 48 min |
| Recipes | 27.4M | 8 / 8 / 512 | 256 | 1.430 | 2 h 59 min |

Both were trained on one RTX 3060. In Chrome, the 27M model writes about 75 tokens/sec on WebGPU.

**Earlier versions.** I first trained the same code on TinyStories (short children's stories) and, as a side experiment, fine-tuned SmolLM2-135M on those stories with my own LoRA code. Those models are no longer on the site, but the code, configs and results are still here and written up in [LEARNING.md](LEARNING.md).

More detail on every part, with the reasoning behind it, is in [LEARNING.md](LEARNING.md).

## The KV cache

The model writes one token at a time. It used to read the whole text again for every new token, so it got slower as the recipe got longer. But a token only ever looks back, so what the model worked out about the earlier tokens never changes. Now it keeps that work (the keys and values of every layer) and each step only runs the newest token. The text comes out the same.

On WebGPU the cache stays on the graphics card between steps. On WebAssembly it is handed back in from memory. The model file is the same size as before.

Tokens per second for the 27M model in Chrome on my laptop, a 2018 MacBook Pro with integrated Intel graphics. Median of 5 runs, old and new taking turns, with the slowest and fastest run in brackets. Other programs were running at the time.

| | WebGPU before | WebGPU now | WebAssembly before | WebAssembly now |
| --- | --- | --- | --- | --- |
| Short text (8 to 48 tokens) | 12.9 (9.4 to 13.1) | 13.9 (11.0 to 15.3) | 22.8 (22.0 to 23.0) | 77.3 (75.0 to 78.4) |
| Long text (208 to 248 tokens) | 4.9 (4.8 to 5.0) | 13.8 (12.9 to 14.1) | 3.0 (2.9 to 3.1) | 55.7 (55.2 to 58.6) |
| A whole 200 token recipe | 8.1 (7.7 to 8.2) | 14.4 (12.3 to 14.6) | 6.6 (6.5 to 6.7) | 66.3 (66.0 to 68.4) |
| Past 256 tokens | 5.8 (4.5 to 5.9) | 5.8 (5.5 to 5.9) | 2.7 (2.6 to 2.7) | 2.6 (2.5 to 2.6) |

- **It helps most on WebAssembly.** On WebGPU every step has a fixed cost for talking to the graphics card, and the cache can't remove that. On this laptop the CPU is now the faster of the two.
- **Past 256 tokens nothing changes.** That is the most the model can see. After that the oldest token drops off, every other token moves to a new position, and the saved work is wrong, so it reads the whole window each step like before.
- **The 75 tokens/sec above is from before the cache**, on a desktop with an RTX 3060. It still has to be measured again there with `npm run bench -- speed webgpu`.

**Is it still the same model?** Every step was compared with a full pass over the whole text, always taking the top guess, up to a full window and 16 tokens past it:

| Where | Steps | Same token | Largest difference in a score |
| --- | --- | --- | --- |
| PyTorch against ONNX with the cache, on the CPU | 996 | all | 0.00006 |
| Chrome on WebGPU, new file against the old one | 1,059 | all | 0.00005 |
| Chrome on WebAssembly, 8-bit file with and without its cache | 1,059 | 1,058 | 0.24 |

The 8-bit file rounds the numbers inside the model, and once in a long while one sits right on the edge and goes the other way. It is also a new file, so it can write different text than the old 8-bit one did. On 2,992 steps against the full precision model, the old and the new one each picked the same token 2,943 times, and the new one's worst miss was half as big. `npm run bench -- parity webgpu` and `parity wasm` run the last two checks again.

## Layout

```
model/            Python: tokenizer, GPT, training, ONNX export
  tinygpt/        the package
  configs/        recipes.yaml, recipes-small.yaml, plus the older story configs
  scripts/        prepare_data, train, sample, export_onnx, finetune_lora
  tests/
web/              React + TypeScript + Vite + Tailwind
  public/models/  manifest.json + one folder per model
shared/fixtures/  tokenizer test cases checked by both Python and TypeScript
LEARNING.md       notes on how each part works
TRAINING.md       step by step guide for training and publishing a model
PROGRESS.md       what is done and what is left
```

## Run it yourself

```bash
# python side
python -m venv .venv
.venv\Scripts\activate            # mac/linux: source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu124   # nvidia gpu
pip install -e "./model[dev]"
cd model && pytest

# web side
cd web
npm install
npm test
npm run dev
npm run bench -- speed webgpu    # with the cache against without it, in a real chrome
```

No NVIDIA GPU? Install the CPU build instead: `pip install torch --index-url https://download.pytorch.org/whl/cpu`. The smoke config trains on a CPU in a few minutes.

On an Intel Mac, PyTorch stopped shipping wheels after 2.2, so use Python 3.11 with `pip install torch==2.2.2 "numpy<2"`.

To train the real models and publish them, follow [TRAINING.md](TRAINING.md).

## Adding a model to the site

The site never hardcodes a model. It reads `web/public/models/manifest.json`, so adding one is:

```bash
cd model
python scripts/export_onnx.py runs/recipes/ckpt.pt --id recipes --name "Recipes (27M)" --default --format recipe
cd ../web
npm run deploy
```

The export writes every model twice: with the KV cache and without. The site uses the cached files and falls back to the plain ones when they are missing. To add the cached files to a model that is already exported, run `python scripts/add_cache.py recipes recipes-small`. It reads the weights out of the ONNX file, so it doesn't need the checkpoint, and it gets the model from the live site if the folder isn't there.
