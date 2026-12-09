"""CPU chunked Gated DeltaNet with the board's existing packed state format."""
import numpy as np


def gdn_chunk(out, state, qkv, alpha, beta, chunk):
    tokens = len(qkv)
    assert qkv.shape == (tokens, 6144) and out.shape == (tokens, 2048)
    assert state.shape == (16, 128, 128)
    assert alpha.shape == beta.shape == (tokens, 16) and 1 <= chunk <= 64

    # The C kernel groups columns by four, then rows by four.
    packed = state.reshape(16, 32, 32, 4, 4)
    live = packed.transpose(0, 2, 4, 1, 3).reshape(16, 128, 128)
    rows = qkv.reshape(tokens, 3, 16, 128)
    output = out.reshape(tokens, 16, 128)
    for h in range(16):
        s = live[h]
        for first in range(0, tokens, chunk):
            last = min(first + chunk, tokens)
            length = last - first
            q = np.ascontiguousarray(rows[first:last, 0, h, :])
            k = np.ascontiguousarray(rows[first:last, 1, h, :])
            v = rows[first:last, 2, h, :]
            a, b = alpha[first:last, h], beta[first:last, h]
            # decay[t,i] is a[i+1] * ... * a[t], diagonal one.
            decay = np.eye(length, dtype=np.float32)
            for t in range(1, length):
                decay[t, :t] = decay[t - 1, :t] * a[t]
            prefix = np.cumprod(a, dtype=np.float32)

            coeff = (np.dot(k, k.T) * decay) * b[:, None]
            delta = (v - np.dot(k, s) * prefix[:, None]) * b[:, None]
            for t in range(1, length):
                delta[t] -= np.dot(coeff[t, :t], delta[:t])

            output[first:last, h, :] = (np.dot(q, s) * prefix[:, None] +
                                       np.dot(np.dot(q, k.T) * decay, delta))
            s = s * prefix[-1] + np.dot(k.T * decay[-1], delta)
        packed[h] = s.reshape(32, 4, 32, 4).transpose(2, 0, 3, 1)
