"""Adds the kv cache files to models that are already exported. No checkpoint needed."""
import argparse
import hashlib
import json
import tempfile
import urllib.request
from pathlib import Path

from tinygpt.export import export_cached_files, model_from_onnx
from tinygpt.model import GPTConfig

WEB_MODELS = Path(__file__).resolve().parent.parent.parent / "web" / "public" / "models"
LIVE_MODELS = "https://joshuacortes195.github.io/tinygpt/models"


# the file names behind one entry in config.json
def names(info):
    return info.get("parts") or [info["file"]]


# copies a model folder down from the live site, for a machine that never trained it
def download(model_id, folder):
    print(f"{folder} is not here, getting it from the live site")
    folder.mkdir(parents=True, exist_ok=True)

    def get(name):
        with urllib.request.urlopen(f"{LIVE_MODELS}/{model_id}/{name}") as res:
            (folder / name).write_bytes(res.read())

    get("tokenizer.json")
    get("metrics.json")
    get("config.json")
    config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
    for info in config["files"].values():
        for name in names(info):
            get(name)
        size = sum((folder / name).stat().st_size for name in names(info))
        assert size == info["bytes"], f"{model_id}: got {size} bytes, expected {info['bytes']}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("ids", nargs="*", default=["recipes", "recipes-small"], help="folders under web/public/models")
    p.add_argument("--models", default=str(WEB_MODELS), help="where the model folders are")
    args = p.parse_args()

    for model_id in args.ids:
        folder = Path(args.models) / model_id
        if not (folder / "config.json").exists():
            download(model_id, folder)
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))

        # glue the fp32 parts back together and read the weights out of them
        with tempfile.TemporaryDirectory() as tmp:
            whole = Path(tmp) / "model.onnx"
            whole.write_bytes(b"".join((folder / name).read_bytes() for name in names(config["files"]["fp32"])))
            shape = {k: config[k] for k in ("vocab_size", "block_size", "n_layer", "n_head", "n_embd")}
            model = model_from_onnx(whole, GPTConfig(**shape))
        assert model.num_params() == config["params"], "the weights don't add up to the size in config.json"

        config.update(export_cached_files(model, folder))
        (folder / "config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

        # a list to check the upload against
        print(json.dumps(config["cached_parity"], indent=2))
        for info in config["cached_files"].values():
            for name in names(info):
                data = (folder / name).read_bytes()
                print(f"{model_id}/{name}  {len(data)} bytes  sha256 {hashlib.sha256(data).hexdigest()}")


if __name__ == "__main__":
    main()
