import hashlib
import inspect
import json
import shutil
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .model import GPT


# what the browser calls: token ids in, scores for the next token and the attention maps out
class ExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids):
        x, attns, _ = self.model.hidden(input_ids, return_attn=True)
        # only the last position matters for picking the next token
        last = x[:, -1, :]
        return tied_logits(self.model, last), torch.stack(attns, dim=1)


# multiply by the embedding table directly so the file stores the tied weights once
def tied_logits(model, last):
    return (model.wte.weight @ last.transpose(0, 1)).transpose(0, 1)


# the kv cache version: also takes the saved keys and values, and hands back the longer ones
# with an empty cache it does a full pass, so this one file covers the prompt, the steps and the attention view
class CachedExportWrapper(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, *flat_past):
        # keys and values arrive as one flat list, pair them up per layer
        past = [(flat_past[i], flat_past[i + 1]) for i in range(0, len(flat_past), 2)]
        x, attns, present = self.model.hidden(input_ids, return_attn=True, past=past)
        # attention goes out one layer at a time straight from the softmax, stacking it would cost a step extra work
        return (tied_logits(self.model, x[:, -1, :]), *[t for kv in present for t in kv], *attns)


# the names the site uses to wire each step's output into the next step's input
def cache_names(n_layer):
    past = [f"past_{kind}_{i}" for i in range(n_layer) for kind in ("key", "value")]
    present = [name.replace("past", "present") for name in past]
    attention = [f"attention_{i}" for i in range(n_layer)]
    return past, present, attention


# reads the trained weights back out of a plain fp32 export, bit for bit
# handy when the checkpoint is on another machine, the published file holds every weight anyway
def model_from_onnx(path, config):
    import onnx
    from onnx import numpy_helper

    graph = onnx.load(str(path)).graph
    stored = {init.name: init for init in graph.initializer}
    # identical weights (like biases that are still zero) are stored once and pointed at by the others
    for node in graph.node:
        if node.op_type == "Identity" and node.input[0] in stored:
            stored[node.output[0]] = stored[node.input[0]]
    weights = {}
    # embeddings, layernorms and biases kept their pytorch names
    for name, init in stored.items():
        if name.startswith("model."):
            weights[name.removeprefix("model.")] = numpy_helper.to_array(init)
    # linear weights got renamed and flipped, but the node that uses them still says which layer it is
    for node in graph.node:
        if node.op_type == "MatMul" and node.input[1] in stored and node.output[0].startswith("/blocks."):
            layer = node.output[0].strip("/").replace("/MatMul_output_0", "").replace("/", ".")
            weights[f"{layer}.weight"] = numpy_helper.to_array(stored[node.input[1]]).T
    # the output layer is the embedding table
    weights["head.weight"] = weights["wte.weight"]

    model = GPT(config)
    # strict, so a missing or extra weight is an error and not a silent random layer
    model.load_state_dict({k: torch.from_numpy(v.copy()) for k, v in weights.items()}, strict=True)
    return model.eval()


# only the newer torch versions have the dynamo switch, and they need it off
def _export_flags():
    return {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}


# writes the fp32 onnx file, sequence length stays flexible
def export_fp32(model, path, opset=17):
    model = model.cpu().eval()
    example = torch.randint(0, model.config.vocab_size, (1, min(8, model.config.block_size)))
    torch.onnx.export(
        ExportWrapper(model),
        (example,),
        str(path),
        input_names=["input_ids"],
        output_names=["logits", "attention"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "seq"},
            "logits": {0: "batch"},
            "attention": {0: "batch", 3: "seq", 4: "seq"},
        },
        opset_version=opset,
        **_export_flags(),
    )


# writes the fp32 file with the kv cache, both the new tokens and the cache can be any length
def export_cached_fp32(model, path, opset=17):
    model = model.cpu().eval()
    cfg = model.config
    past_names, present_names, attention_names = cache_names(cfg.n_layer)
    ids = torch.randint(0, cfg.vocab_size, (1, 3))
    past = [torch.zeros(1, cfg.n_head, 4, cfg.n_embd // cfg.n_head) for _ in past_names]
    torch.onnx.export(
        CachedExportWrapper(model),
        (ids, *past),
        str(path),
        input_names=["input_ids", *past_names],
        output_names=["logits", *present_names, *attention_names],
        dynamic_axes={
            "input_ids": {1: "seq"},
            **{name: {2: "past"} for name in past_names},
            **{name: {2: "total"} for name in present_names},
            **{name: {2: "seq", 3: "total"} for name in attention_names},
        },
        opset_version=opset,
        **_export_flags(),
    )


# makes a smaller int8 copy, weights are stored as 8 bit numbers
def export_int8(fp32_path, int8_path):
    from onnxruntime.quantization import QuantType, quantize_dynamic

    quantize_dynamic(str(fp32_path), str(int8_path), weight_type=QuantType.QUInt8)


# int8 for the kv cache file. the normal int8 export rounds with one range for the whole text, so one new token on
# its own gets rounded differently than the same token inside the full text, and the cache would change what the
# model writes. here every token is scaled by its own largest number instead, so it doesn't matter who is next to it
def export_cached_int8(fp32_path, int8_path):
    import onnx
    from onnx import helper, numpy_helper

    export_int8(fp32_path, int8_path)
    small = onnx.load(str(int8_path))
    small.graph.initializer.extend([
        numpy_helper.from_array(np.float32(1 / 127), "row_step"),
        numpy_helper.from_array(np.uint8(128), "row_zero"),
        # every size a row can be scaled by, in steps of about 9 percent
        numpy_helper.from_array(np.exp(np.arange(-110, 140) / 12).astype(np.float32), "row_ladder"),
        numpy_helper.from_array(np.float32(np.inf), "row_never"),
    ])
    # follows a tensor to the one multiply that uses it
    users = {name: node for node in small.graph.node if node.op_type == "Mul" for name in node.input}
    # the row sizes go back in at the very end of each layer. putting them in the scale looks simpler, but onnx
    # runtime merges these nodes when it loads the file and quietly expects a single number there
    resize, nodes = {}, []
    for node in small.graph.node:
        if node.op_type == "DynamicQuantizeLinear":
            # the rest of the graph keeps using these three names
            rounded, scale, zero = node.output
            x, size = node.input[0], f"{rounded}_size"
            resize[users[users[scale].output[0]].output[0]] = size
            nodes += [
                helper.make_node("Abs", [x], [f"{rounded}_abs"]),
                helper.make_node("ReduceMax", [f"{rounded}_abs"], [f"{rounded}_top"], axes=[-1], keepdims=1),
                # take the smallest size on the ladder that fits. using the exact size would let its last few digits
                # through, and those depend on how many tokens ran together, which sometimes flips a rounding
                helper.make_node("LessOrEqual", [f"{rounded}_top", "row_ladder"], [f"{rounded}_fits"]),
                helper.make_node("Where", [f"{rounded}_fits", "row_ladder", "row_never"], [f"{rounded}_sizes"]),
                helper.make_node("ReduceMin", [f"{rounded}_sizes"], [size], axes=[-1], keepdims=1),
                # every row now fits between -1 and 1, so one fixed step works for all of them
                helper.make_node("Div", [x, size], [f"{rounded}_unit"]),
                helper.make_node("QuantizeLinear", [f"{rounded}_unit", "row_step", "row_zero"], [rounded]),
                helper.make_node("Identity", ["row_step"], [scale]),
                helper.make_node("Identity", ["row_zero"], [zero]),
            ]
            continue
        nodes.append(node)
        if node.output[0] in resize:
            out = node.output[0]
            node.output[0] = f"{out}_unit"
            nodes.append(helper.make_node("Mul", [f"{out}_unit", resize[out]], [out]))
    del small.graph.node[:]
    small.graph.node.extend(nodes)
    onnx.save(small, str(int8_path))


def _session(path):
    import onnxruntime as ort

    return ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])


# compares pytorch against the onnx files on the same inputs
def check_parity(model, fp32_path, int8_path=None, samples=None, n=20, seed=0):
    model = model.cpu().eval()
    rng = np.random.default_rng(seed)
    cfg = model.config
    fp32 = _session(fp32_path)
    int8 = _session(int8_path) if int8_path else None

    max_logit_diff, max_attn_diff = 0.0, 0.0
    int8_agree, int8_max_diff = 0, 0.0
    for i in range(n):
        # try lots of different lengths, including the shortest and the longest
        T = [1, cfg.block_size][i] if i < 2 else int(rng.integers(2, cfg.block_size + 1))
        if samples is not None:
            # real text is a fairer test for int8 than random ids
            start = int(rng.integers(0, len(samples) - T))
            ids = np.asarray(samples[start : start + T], dtype=np.int64)[None, :]
        else:
            ids = rng.integers(0, cfg.vocab_size, size=(1, T), dtype=np.int64)

        with torch.no_grad():
            logits, _, attn = model(torch.from_numpy(ids), return_attn=True)
        want = logits[:, -1, :].numpy()

        got, got_attn = fp32.run(None, {"input_ids": ids})
        max_logit_diff = max(max_logit_diff, float(np.abs(got - want).max()))
        max_attn_diff = max(max_attn_diff, float(np.abs(got_attn - attn.numpy()).max()))

        if int8 is not None:
            q = int8.run(["logits"], {"input_ids": ids})[0]
            int8_agree += int(q.argmax() == want.argmax())
            int8_max_diff = max(int8_max_diff, float(np.abs(q - want).max()))

    report = {"fp32_max_logit_diff": max_logit_diff, "fp32_max_attention_diff": max_attn_diff, "inputs": n}
    if int8 is not None:
        report["int8_top1_agreement"] = int8_agree / n
        report["int8_max_logit_diff"] = int8_max_diff
    return report


# feeds texts to the cached file one token at a time and compares every step with pytorch's normal full pass
# texts should be real writing, random ids make the top guesses near ties
def check_cached_parity(model, fp32_path, int8_path, texts, prompt_tokens=8):
    model = model.cpu().eval()
    cfg = model.config
    past_names, present_names, attention_names = cache_names(cfg.n_layer)
    empty = np.zeros((1, cfg.n_head, 0, cfg.n_embd // cfg.n_head), dtype=np.float32)
    # [largest logit difference, steps with the same top token]
    totals = {"fp32": [0.0, 0], "int8": [0.0, 0], "int8_self": [0.0, 0]}
    max_attn_diff, steps = 0.0, 0

    # what pytorch says at every position, worked out in one pass without the cache
    wants = []
    for ids in texts:
        with torch.no_grad():
            logits, _, attn = model(torch.tensor([ids]), return_attn=True)
        wants.append((logits[0].numpy(), attn[0].numpy()))

    for precision, path in (("fp32", fp32_path), ("int8", int8_path)):
        session = _session(path)
        for ids, (want, want_attn) in zip(texts, wants):
            past, fed = [empty] * len(past_names), 0
            # the prompt goes in together, then one token per step up to a full window
            for end in range(prompt_tokens, len(ids) + 1):
                feeds = {"input_ids": np.array([ids[fed:end]], dtype=np.int64), **dict(zip(past_names, past))}
                out = session.run(["logits", *present_names, *attention_names], feeds)
                logits, past, attns = out[0][0], out[1 : 1 + len(past_names)], out[1 + len(past_names) :]
                totals[precision][0] = max(totals[precision][0], float(np.abs(logits - want[end - 1]).max()))
                totals[precision][1] += int(logits.argmax() == want[end - 1].argmax())
                if precision == "int8":
                    # int8 is never exactly pytorch, but with and without the cache it has to agree with itself
                    whole = {"input_ids": np.array([ids[:end]], dtype=np.int64), **{name: empty for name in past_names}}
                    alone = session.run(["logits"], whole)[0][0]
                    totals["int8_self"][0] = max(totals["int8_self"][0], float(np.abs(logits - alone).max()))
                    totals["int8_self"][1] += int(logits.argmax() == alone.argmax())
                if precision == "fp32":
                    steps += 1
                    # the new rows have to match the same rows of the full attention grid
                    rows = np.stack([a[0] for a in attns])
                    max_attn_diff = max(max_attn_diff, float(np.abs(rows - want_attn[:, :, fed:end, :end]).max()))
                fed = end
    return {
        "steps": steps,
        "fp32_max_logit_diff": totals["fp32"][0],
        "fp32_top1_agreement": totals["fp32"][1] / steps,
        "fp32_max_attention_diff": max_attn_diff,
        "int8_max_logit_diff": totals["int8"][0],
        "int8_top1_agreement": totals["int8"][1] / steps,
        # the int8 file with the cache against the same file without it
        "int8_cache_max_logit_diff": totals["int8_self"][0],
        "int8_cache_top1_agreement": totals["int8_self"][1] / steps,
    }


# texts to check with: real validation text when there is some, otherwise whatever the model writes itself
def check_texts(model, samples=None, n=4, seed=0):
    size = model.config.block_size
    if samples is not None and len(samples) > size:
        rng = np.random.default_rng(seed)
        starts = rng.integers(0, len(samples) - size, size=n)
        return [np.asarray(samples[s : s + size], dtype=np.int64).tolist() for s in starts]
    g = torch.Generator().manual_seed(seed)
    start = torch.randint(0, model.config.vocab_size, (n, 1), generator=g)
    return model.generate(start, size - 1, temperature=0.8, top_k=50, generator=g).tolist()


# makes the two kv cache files in a model folder, checks them, and returns what config.json needs to know
def export_cached_files(model, out_dir, samples=None):
    out_dir = Path(out_dir)
    # new names, so a browser can never mix them up with the older files it has saved
    fp32_path, int8_path = out_dir / "model.kv.onnx", out_dir / "model.kv.int8.onnx"
    export_cached_fp32(model, fp32_path)
    export_cached_int8(fp32_path, int8_path)
    parity = check_cached_parity(model, fp32_path, int8_path, check_texts(model, samples))
    # fp32 has to be the same model or nothing gets published
    assert parity["fp32_max_logit_diff"] < 1e-3 and parity["fp32_top1_agreement"] == 1.0, f"cached export does not match pytorch: {parity}"
    return {"cached_files": {"fp32": split_file(fp32_path), "int8": split_file(int8_path)}, "cached_parity": parity}


# github refuses files over 100 MB, so big files get cut into parts the site glues back together
def split_file(path, part_bytes=45_000_000):
    path = Path(path)
    size = path.stat().st_size
    # the site checks this after downloading
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if size <= part_bytes:
        return {"file": path.name, "bytes": size, "sha256": digest}
    parts = []
    with open(path, "rb") as f:
        while True:
            chunk = f.read(part_bytes)
            if not chunk:
                break
            name = f"{path.name}.part{len(parts)}"
            (path.parent / name).write_bytes(chunk)
            parts.append(name)
    # the whole file is not needed once the parts exist
    path.unlink()
    return {"parts": parts, "bytes": size, "sha256": digest}


# shrinks metrics.jsonl down to something a chart can load fast
def downsample_metrics(metrics_path, max_points=200):
    rows = []
    if Path(metrics_path).exists():
        for line in Path(metrics_path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
    train = [r for r in rows if r.get("train_loss") is not None]
    stride = max(1, len(train) // max_points)
    kept = train[::stride]
    # always keep the very last point
    if train and kept[-1] is not train[-1]:
        kept.append(train[-1])
    return {
        "train": [{"step": r["step"], "loss": r["train_loss"], "lr": r["lr"]} for r in kept],
        "val": [{"step": r["step"], "loss": r["val_loss"]} for r in rows if r.get("val_loss") is not None],
        "tokens_per_sec": float(np.median([r["tokens_per_sec"] for r in train])) if train else None,
    }


# writes the whole model folder the website loads
def export_model_folder(model, ckpt, tokenizer_path, metrics_path, out_dir, name, description="", samples=None):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path, int8_path = out_dir / "model.onnx", out_dir / "model.int8.onnx"

    export_fp32(model, fp32_path)
    export_int8(fp32_path, int8_path)
    parity = check_parity(model, fp32_path, int8_path, samples=samples)

    shutil.copyfile(tokenizer_path, out_dir / "tokenizer.json")
    metrics = downsample_metrics(metrics_path)
    (out_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    cfg = model.config
    val_points = metrics["val"]
    config = {
        "name": name,
        "description": description,
        "vocab_size": cfg.vocab_size,
        "block_size": cfg.block_size,
        "n_layer": cfg.n_layer,
        "n_head": cfg.n_head,
        "n_embd": cfg.n_embd,
        "params": model.num_params(),
        "training_tokens": ckpt.get("tokens_seen"),
        "training_steps": ckpt.get("step"),
        "training_seconds": ckpt.get("elapsed"),
        "final_val_loss": val_points[-1]["loss"] if val_points else None,
        "has_attention": True,
        "files": {"fp32": split_file(fp32_path), "int8": split_file(int8_path)},
        "parity": parity,
        # the version with the kv cache, the site prefers it and keeps the plain files as a fallback
        **export_cached_files(model, out_dir, samples),
    }
    (out_dir / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    return config


# adds the model to manifest.json, or updates it if it is already listed
def add_to_manifest(manifest_path, model_id, name, description, make_default=False, examples=None, text_format=None):
    manifest_path = Path(manifest_path)
    manifest = {"default": model_id, "models": []}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entry = {"id": model_id, "name": name, "description": description, "path": model_id}
    # starting prompts the site offers for this model
    if examples:
        entry["examples"] = list(examples)
    # tells the site to lay the writing out a certain way, like a recipe
    if text_format:
        entry["format"] = text_format
    manifest["models"] = [m for m in manifest["models"] if m["id"] != model_id] + [entry]
    if make_default:
        manifest["default"] = model_id
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
