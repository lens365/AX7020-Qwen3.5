"""Export the AX7020 BFP8 runtime artifacts from a local Qwen3.5-0.8B snapshot."""

import argparse
import os
from pathlib import Path
import subprocess
import sys


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=root / "model")
    parser.add_argument("--output", type=Path, default=root / "artifacts")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, AX7020_MODEL_DIR=str(args.model.resolve()),
               AX7020_ARTIFACT_DIR=str(output))
    for name in ("prune_vocab_64k.py", "export_tokenizer_64k_bin.py",
                 "slice_embeddings_64k.py", "export_qwen35_weights_bfp8_64k.py"):
        subprocess.run([sys.executable, str(root / "vocab" / name)], env=env, check=True)
    subprocess.run([
        sys.executable, str(root / "pfsys_next/runtime/export_head_q8.py"),
        str(output / "embedding_64k.bin"), str(output / "head_q8.bin"),
    ], check=True)


if __name__ == "__main__":
    main()
