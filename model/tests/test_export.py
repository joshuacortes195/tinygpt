import hashlib
import json

import numpy as np
import pytest
import torch

from tinygpt.export import (
    add_to_manifest,
    cache_names,
    check_parity,
    check_texts,
    downsample_metrics,
    export_cached_files,
    export_fp32,
    export_int8,
    model_from_onnx,
)
from tinygpt.model import GPT, GPTConfig

ort = pytest.importorskip("onnxruntime")


@pytest.fixture(scope="module")
def exported(tmp_path_factory):
    torch.manual_seed(0)
    model = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=2, n_head=2, n_embd=32)).eval()
    out = tmp_path_factory.mktemp("export")
    export_fp32(model, out / "model.onnx")
    export_int8(out / "model.onnx", out / "model.int8.onnx")
    return model, out


# onnx has to give the same numbers as pytorch at every sequence length
def test_fp32_matches_pytorch(exported):
    model, out = exported
    report = check_parity(model, out / "model.onnx", out / "model.int8.onnx")
    assert report["fp32_max_logit_diff"] < 1e-4
    assert report["fp32_max_attention_diff"] < 1e-4
    assert 0.0 <= report["int8_top1_agreement"] <= 1.0


def test_dynamic_length_and_output_shapes(exported):
    _, out = exported
    sess = ort.InferenceSession(str(out / "model.onnx"), providers=["CPUExecutionProvider"])
    for T in (1, 5, 16):
        ids = np.zeros((1, T), dtype=np.int64)
        logits, attn = sess.run(None, {"input_ids": ids})
        assert logits.shape == (1, 64)
        assert attn.shape == (1, 2, 2, T, T)


def test_int8_is_smaller(exported):
    _, out = exported
    assert (out / "model.int8.onnx").stat().st_size < (out / "model.onnx").stat().st_size


def test_downsample_metrics(tmp_path):
    path = tmp_path / "metrics.jsonl"
    rows = [
        {"step": i, "train_loss": 5.0 - i * 0.001, "val_loss": 4.0 if i % 100 == 0 else None, "lr": 1e-3, "tokens_per_sec": 1000.0}
        for i in range(1, 1001)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    out = downsample_metrics(path, max_points=100)
    assert len(out["train"]) <= 102
    assert out["train"][-1]["step"] == 1000
    assert len(out["val"]) == 10


def test_manifest_add_and_update(tmp_path):
    path = tmp_path / "manifest.json"
    add_to_manifest(path, "a", "A", "first")
    add_to_manifest(path, "b", "B", "second", make_default=True)
    m = add_to_manifest(path, "a", "A2", "renamed")
    assert m["default"] == "b"
    assert [x["id"] for x in m["models"]] == ["b", "a"]
    assert m["models"][1]["name"] == "A2"


# big files become parts that add back up to the original
def test_split_file(tmp_path):
    from tinygpt.export import split_file

    small = tmp_path / "small.onnx"
    small.write_bytes(b"x" * 100)
    assert split_file(small, part_bytes=1000) == {"file": "small.onnx", "bytes": 100, "sha256": hashlib.sha256(b"x" * 100).hexdigest()}

    big = tmp_path / "big.onnx"
    payload = bytes(range(256)) * 10
    big.write_bytes(payload)
    info = split_file(big, part_bytes=1000)
    assert info["bytes"] == len(payload) and len(info["parts"]) == 3
    assert not big.exists()
    assert b"".join((tmp_path / p).read_bytes() for p in info["parts"]) == payload


# token by token with the cache has to match pytorch's full pass, attention included
def test_cached_export_matches_pytorch(exported, tmp_path):
    model, _ = exported
    info = export_cached_files(model, tmp_path)
    parity = info["cached_parity"]
    assert parity["fp32_max_logit_diff"] < 1e-4
    assert parity["fp32_max_attention_diff"] < 1e-4
    assert parity["fp32_top1_agreement"] == 1.0
    # rounding is the same with and without the cache, so int8 agrees with itself
    assert parity["int8_cache_max_logit_diff"] < 0.05
    # 4 texts, each fed as an 8 token prompt and then one token at a time to the end of the window
    assert parity["steps"] == 4 * (16 - 8 + 1)
    assert info["cached_files"]["fp32"]["bytes"] == (tmp_path / "model.kv.onnx").stat().st_size


# the shapes the site relies on, for an empty cache and for a growing one
def test_cached_export_shapes(exported, tmp_path):
    model, _ = exported
    export_cached_files(model, tmp_path)
    session = ort.InferenceSession(str(tmp_path / "model.kv.onnx"), providers=["CPUExecutionProvider"])
    past, present, attention = cache_names(2)
    assert [i.name for i in session.get_inputs()] == ["input_ids", *past]
    assert [o.name for o in session.get_outputs()] == ["logits", *present, *attention]
    for saved, new in ((0, 5), (5, 1), (3, 4), (15, 1)):
        feeds = {name: np.zeros((1, 2, saved, 16), dtype=np.float32) for name in past}
        out = session.run(None, {"input_ids": np.zeros((1, new), dtype=np.int64), **feeds})
        assert out[0].shape == (1, 64)
        assert all(o.shape == (1, 2, saved + new, 16) for o in out[1:5])
        assert all(o.shape == (1, 2, new, saved + new) for o in out[5:])


# the published file is enough to get every weight back, down to the last bit
def test_weights_come_back_from_onnx(exported):
    model, out = exported
    copy = model_from_onnx(out / "model.onnx", model.config)
    for name, weight in model.state_dict().items():
        assert torch.equal(weight, copy.state_dict()[name]), name


# real text is used when there is some, and every text fills the window exactly
def test_check_texts():
    from tinygpt.model import GPT, GPTConfig

    model = GPT(GPTConfig(vocab_size=64, block_size=16, n_layer=1, n_head=2, n_embd=32)).eval()
    samples = np.arange(1000, dtype=np.uint16)
    assert all(t == list(range(t[0], t[0] + 16)) for t in check_texts(model, samples))
    assert [len(t) for t in check_texts(model)] == [16] * 4
