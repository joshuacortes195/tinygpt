# TinyGPT: project breakdown

A full write-up of what this project is, what I built, and the numbers behind it. I use this as the source when I add the project to my resume, portfolio or LinkedIn, so everything here is meant to be accurate and copyable.

Last updated: 2026-10-10

## At a glance

| | |
| --- | --- |
| **What** | A GPT-style language model built from scratch that writes recipes, running entirely in the browser |
| **Live demo** | https://joshuacortes195.github.io/tinygpt/ |
| **Repo** | https://github.com/joshuacortes195/tinygpt |
| **When** | October 2026 |
| **Role** | Solo project, everything from the tokenizer to the website |
| **Languages** | Python, TypeScript |
| **ML** | PyTorch, ONNX, ONNX Runtime Web, WebGPU, WebAssembly, Hugging Face Transformers (fine-tuning experiment only) |
| **Web** | React, Vite, Tailwind CSS, Web Workers |
| **Testing** | pytest, Vitest, a headless Chrome smoke test against the live site |
| **Hardware** | One NVIDIA RTX 3060 (12 GB) |
| **Hosting** | GitHub Pages, static files only, no server |

## One-line version

Built a GPT-style transformer, tokenizer and training loop from scratch in PyTorch, trained a 27M parameter model on 329M tokens of recipes, and shipped it to run fully in the browser on WebGPU at about 75 tokens per second.

## Short version

TinyGPT is a small language model I wrote myself instead of using a library: my own byte-level BPE tokenizer, my own decoder-only transformer with hand-written attention, and my own training loop. I trained it on recipes, so you type the name of a dish and it writes the ingredients and steps. The trained model is exported to ONNX and runs in the visitor's browser, so there is no backend and hosting is free. The site also lets you look inside the model: how the text was split into tokens, the model's top 10 guesses at every step, and what each attention head was looking at.

## What I built

### Tokenizer
- Byte-level BPE tokenizer with a 4,096 token vocabulary, written in Python and ported to TypeScript for the browser.
- Both versions read the same `tokenizer.json` and are tested against the same 20 golden cases (emoji, accents, CJK, whitespace, control characters), so they always produce identical token ids.
- Made training fast by counting unique chunks once and only updating the chunks affected by each merge.
- Tokenized a 2.2 GB dataset (559M tokens) with flat memory use by streaming it in 8 MB pieces.

### Model
- Decoder-only transformer, the same shape as GPT-2 but smaller.
- Hand-written multi-head causal self-attention, pre-LayerNorm blocks, GELU MLPs, learned position embeddings and tied input/output embeddings.
- No `nn.Transformer`, no `nn.MultiheadAttention`, no `scaled_dot_product_attention`. Writing attention by hand is also what lets the model return its attention weights for the visualizations.
- Three sizes from one codebase, picked by a config file:

| Config | Parameters | Layers / heads / width | Context |
| --- | --- | --- | --- |
| smoke | 0.7M | 3 / 3 / 96 | 64 |
| small | 10.5M | 5 / 6 / 384 | 256 |
| base | 27.4M | 8 / 8 / 512 | 256 |

### Training loop
- AdamW with weight decay on the weight matrices only, warmup then cosine learning rate decay, gradient clipping, gradient accumulation and mixed precision on CUDA.
- Checkpoints that resume bit-for-bit: a test stops a run half way, resumes it, and checks the final weights are identical to a run that never stopped.
- Metrics (train loss, validation loss, learning rate, tokens per second) logged to a file the website reads to draw the real loss curves.

### Export to the browser
- Exports each model to ONNX in full precision (fp32) and 8-bit quantized (int8, about a quarter of the size).
- Parity tests run the same inputs through PyTorch and ONNX Runtime at 20 sequence lengths. fp32 has to match almost exactly; int8 has to pick the same top token.
- Files over GitHub's 100 MB limit are split into parts at export time and stitched back together by the site while downloading.

### Website
- Static React app with four parts: Try it, Look inside, Compare, and How I built it.
- The model runs in a Web Worker so the page stays responsive and the Stop button works instantly.
- Tries WebGPU first and falls back to WebAssembly on the CPU with the smaller int8 file.
- Sampling (temperature, top-k, top-p) is done in TypeScript with a seeded random number generator, so the same prompt, settings and seed always give the same output.
- The site never hardcodes a model. It reads a manifest file, so adding a model is one export command and a deploy.
- Recipe output is laid out like a cookbook page (title, ingredient list, numbered steps) while it is still streaming in.
- Dish names are tidied before the model sees them: capitalised the way the training data is, and typos fixed against the 5,000 most common words in real recipe titles.
- Built for phones too: nothing depends on hover, and the attention view leads with highlighted text because a 256 by 256 grid is unreadable on a small screen.

### LoRA fine-tuning experiment
- Fine-tuned SmolLM2-135M on the same story data using my own LoRA implementation (rank 8, on the query and value projections of all 30 layers).
- Trained 460,800 of 134.5M parameters (0.34%) for 3,000 steps in 24 minutes.
- Compared it fairly to my from-scratch models using loss per byte, since the two use different tokenizers.

## Numbers

### Recipes models (what the site runs now)
Trained on RecipeNLG, about 329M tokens.

| Model | Parameters | Steps | Validation loss | Training time |
| --- | --- | --- | --- | --- |
| Recipes small | 10.5M | 25,000 | 1.537 | 48 min |
| Recipes | 27.4M | 36,000 | 1.430 | 2 h 59 min |

### Story models (first version)
Trained on TinyStories, 559M tokens.

| Model | Parameters | Steps | Tokens seen | Time | Training speed | Validation loss |
| --- | --- | --- | --- | --- | --- | --- |
| smoke | 0.7M | 6,000 | 25M | 74 s | | 2.377 |
| small | 10.5M | 25,000 | 410M | 53 min | 134k tokens/sec | 1.342 |
| base | 27.4M | 36,000 | 590M | 2 h 47 min | 60k tokens/sec | 1.208 |

### Speed in the browser
Measured in Chrome on my desktop, story models, 120 tokens per run.

| Model | Download (fp32 / int8) | WebGPU fp32 | WebAssembly int8 | WebAssembly fp32 |
| --- | --- | --- | --- | --- |
| small | 42 MB / 11 MB | 87 tokens/sec | 31 | 22 |
| base | 110 MB / 28 MB | 76 tokens/sec | 13 | 9 |

The 27M recipes model writes about 75 tokens/sec on WebGPU.

### Quantization
- int8 files are about 4x smaller and about 45% faster on the CPU.
- On 20 test prompts, int8 picked the same top token as fp32 100% of the time for base and 95% for small.

### Fine-tuning comparison

| Model | Trained on stories | Val loss per token | Val loss per byte |
| --- | --- | --- | --- |
| SmolLM2-135M as downloaded | nothing | 2.131 | 0.518 |
| SmolLM2-135M + my LoRA | 12M tokens, 24 min | 1.666 | 0.405 |
| small (mine, 10.5M) | 410M tokens, 53 min | 1.342 | 0.337 |
| base (mine, 27.4M) | 590M tokens, 2 h 47 min | 1.208 | 0.303 |

Fine-tuning 0.34% of the weights for 24 minutes closed about half the gap, but my 27M from-scratch model still beat the adapted 135M model on this narrow task.

### Testing
- About 60 automated tests across Python (pytest) and TypeScript (Vitest).
- Tests run on CPU with tiny models and fake data, so the whole suite takes seconds and never needs a GPU.
- A headless Chrome script runs against the live site at desktop and phone sizes and fails on any console error or sideways scroll.

## Problems I ran into and fixed

- **Exported model was 60% too big.** The first ONNX export was 4.6 MB for a 2.9 MB model. The output layer shares its weights with the embedding table, but the exporter stored a transposed second copy. Multiplying by the embedding table directly kept one copy and the file dropped to 3.0 MB.
- **Model hung on the live site but not locally.** GitHub Pages gzips the model files, so the size header was the zipped size. The library sized its buffer from that header and then rebuilt and copied the buffer for every chunk past the end. I fixed it in the worker by reading each file myself and handing over a response with the real size. Load time on the live site went to about 14 seconds.
- **Python and JavaScript disagreed on whitespace.** `\s` means slightly different things in the two languages, which would make the tokenizers produce different ids. Using the Unicode-defined `\p{White_Space}` and storing the pattern inside `tokenizer.json` made them match.
- **Lowercase prompts gave nonsense.** Typing `ramen noodles` looked to the model like the middle of an ingredient line, because training titles are always capitalised and followed by an `Ingredients:` heading. The site now reshapes the prompt to match the training data.
- **GitHub's 100 MB file limit.** The full-precision base model is 110 MB, so large files are split into 45 MB parts on export and joined in the browser.

## Design decisions I can explain

- **Why BPE and why byte-level:** common words become one token, rare words fall back to pieces, and nothing is ever out of vocabulary.
- **Why run in the browser:** no server to pay for, and nothing a visitor types leaves their device.
- **Why no KV cache:** with a 256 token context a full pass per token is affordable, and the simpler graph is much easier to verify against PyTorch.
- **Why fp32 on the GPU and int8 on the CPU:** speed is not the problem on WebGPU, while download size and speed both matter on the CPU.
- **Why a manifest:** the site has no model names or sizes in its code, so switching from stories to recipes changed data files, not code.
- **Why pre-LayerNorm, weight tying, AdamW, warmup and cosine decay:** each is written up with its reasoning in [LEARNING.md](LEARNING.md).

## Resume bullets

Pick two to four depending on space.

- Built a GPT-style language model from scratch in PyTorch (custom BPE tokenizer, hand-written multi-head attention and training loop) and trained a 27M parameter model on 329M tokens of recipes in 3 hours on a single RTX 3060
- Exported the model to ONNX and deployed it to run fully in the browser with ONNX Runtime Web, reaching about 75 tokens/sec on WebGPU with a WebAssembly fallback and no backend server
- Cut model download size 4x with int8 quantization while keeping 100% top-token agreement with the full-precision model across 20 test prompts
- Ported the tokenizer from Python to TypeScript and verified both against shared golden test cases so the browser and training pipeline produce identical token ids
- Implemented LoRA from scratch and fine-tuned SmolLM2-135M by training 0.34% of its weights in 24 minutes, then benchmarked it against the from-scratch model using loss per byte
- Built an interactive React interface that visualises tokenization, next-token probabilities and per-head attention weights, backed by about 60 automated tests and a headless browser check against the live site

## Skills this project shows

Transformer architecture, attention, tokenization, training loops and optimizers, mixed precision training, model evaluation, quantization, ONNX export, on-device and in-browser inference, WebGPU, Web Workers, parameter-efficient fine-tuning (LoRA), cross-language testing, static deployment.

## Where the detail lives

- [README.md](README.md): overview and how to run it
- [LEARNING.md](LEARNING.md): how every part works and why
- [TRAINING.md](TRAINING.md): step by step guide to training and publishing a model
- [PROGRESS.md](PROGRESS.md): what was done in each phase
