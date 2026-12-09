#!/usr/bin/env python3
"""
export_tokenizer_64k_bin.py - Packs 64K pruned vocabulary into a compact C-loadable tokenizer_64k.bin
Target: Bare-metal / Embedded ARM Cortex-A9 on Zynq-7020 (ALINX AX7020)
Binary Layout:
  Header:
    - magic: 4 bytes b'TK64'
    - vocab_size: uint32 (65536)
    - max_token_len: uint32
  Records (repeated 65536 times):
    - token_id: uint32 (0..65535)
    - str_len: uint8
    - bytes: str_len bytes of UTF-8 text
"""

import os
import sys
import json
import struct
from transformers import AutoTokenizer

from export_paths import ARTIFACT_DIR as VOCAB_DIR, MODEL_DIR as MODEL_PATH
MAP_PATH   = os.path.join(VOCAB_DIR, "new_to_old_64k.json")
OUT_BIN    = os.path.join(VOCAB_DIR, "tokenizer_64k.bin")

def export_64k_tokenizer():
    print("=" * 70)
    print("  Exporting 64K Tokenizer Binary for C/ARM Runtime")
    print("=" * 70)

    print(f"[*] Loading tokenizer from {MODEL_PATH}...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)

    print(f"[*] Loading new_to_old mapping from {MAP_PATH}...")
    with open(MAP_PATH, "r", encoding="utf-8") as f:
        new_to_old = json.load(f)

    assert len(new_to_old) == 65536, f"Expected 65536 tokens, got {len(new_to_old)}"

    # Decode each new token ID into its raw UTF-8 bytes
    print("[*] Decoding 65,536 tokens...")
    token_records = []
    max_len = 0

    for new_id in range(65536):
        orig_id = new_to_old[new_id]
        tok_str = tokenizer.decode([orig_id], skip_special_tokens=False)
        tok_bytes = tok_str.encode("utf-8", errors="replace")
        if len(tok_bytes) > 255:
            tok_bytes = tok_bytes[:255]
        if len(tok_bytes) > max_len:
            max_len = len(tok_bytes)
        token_records.append((new_id, tok_bytes))

    print(f"[*] Max token length: {max_len} bytes")
    print(f"[*] Packing binary buffer with magic 'TK64'...")

    buf = bytearray()
    buf.extend(b"TK64")
    buf.extend(struct.pack("<II", 65536, max_len))

    for new_id, tok_bytes in token_records:
        buf.extend(struct.pack("<IB", new_id, len(tok_bytes)))
        buf.extend(tok_bytes)

    with open(OUT_BIN, "wb") as f:
        f.write(buf)

    print(f"[*] Exported {len(buf)} bytes ({len(buf)/(1024*1024):.2f} MB) -> {OUT_BIN}")
    print("=" * 70)

if __name__ == "__main__":
    export_64k_tokenizer()
