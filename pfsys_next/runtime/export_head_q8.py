"""Export the board's output head as contiguous signed INT8 rows and FP32 scales."""
import os
import sys

import numpy as np

VOCAB = 65536
HIDDEN = 1024


def export(source, destination):
    expected = VOCAB * HIDDEN * 2
    if os.path.getsize(source) != expected:
        raise ValueError("Unexpected BF16 embedding file size")
    original = np.memmap(source, dtype="<u2", mode="r", shape=(VOCAB, HIDDEN))
    scales = np.empty(VOCAB, dtype="<f4")
    temp = destination + ".tmp"
    try:
        with open(temp, "wb") as out:
            for start in range(0, VOCAB, 256):
                rows = (original[start:start + 256].astype("<u4") << 16).view("<f4")
                if not np.isfinite(rows).all():
                    raise ValueError("Non-finite output weight")
                scale = np.maximum(np.max(np.abs(rows), axis=1) / np.float32(127.0),
                                   np.finfo(np.float32).tiny)
                scales[start:start + len(rows)] = scale
                np.rint(rows / scale[:, None]).clip(-127, 127).astype(np.int8).tofile(out)
            scales.tofile(out)
            out.flush()
            os.fsync(out.fileno())
        if os.path.getsize(temp) != VOCAB * (HIDDEN + 4):
            raise RuntimeError("Incomplete Q8 output table")
        os.replace(temp, destination)
    finally:
        if os.path.exists(temp):
            os.unlink(temp)


if __name__ == "__main__":
    export(sys.argv[1], sys.argv[2])
