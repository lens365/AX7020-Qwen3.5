import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = str(Path(os.environ.get("AX7020_MODEL_DIR", ROOT / "model")).resolve())
ARTIFACT_DIR = str(Path(os.environ.get("AX7020_ARTIFACT_DIR", ROOT / "artifacts")).resolve())


def checkpoint_path():
    model = Path(MODEL_DIR)
    original = model / "model.safetensors"
    if original.is_file():
        return str(original)
    index = json.loads((model / "model.safetensors.index.json").read_text(encoding="utf-8"))
    shards = set(index["weight_map"].values())
    if len(shards) != 1:
        raise ValueError("The Qwen3.5-0.8B exporter expects a single safetensors shard")
    return str(model / shards.pop())
