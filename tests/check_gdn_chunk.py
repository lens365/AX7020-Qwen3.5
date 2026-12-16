import time
import numpy as np
from gdn_chunk import gdn_chunk

rng = np.random.RandomState(7020)
T = 64
qkv = rng.uniform(-0.12, 0.12, (T, 6144)).astype(np.float32)
alpha = rng.uniform(0.85, 1.0, (T, 16)).astype(np.float32)
beta = rng.uniform(0.01, 0.9, (T, 16)).astype(np.float32)
base = rng.uniform(-0.02, 0.02, (16, 128, 128)).astype(np.float32)
state = base.copy()
out = np.empty((T, 2048), dtype=np.float32)

def recurrent():
    q, k, v = qkv.reshape(T, 3, 16, 128).transpose(1, 0, 2, 3)
    s = base.reshape(16, 32, 32, 4, 4).transpose(0, 2, 4, 1, 3).reshape(16, 128, 128).copy()
    exp = np.empty((T, 16, 128), dtype=np.float32)
    for t in range(T):
        s *= alpha[t, :, None, None]
        gap = (v[t] - np.einsum('hkv,hk->hv', s, k[t])) * beta[t, :, None]
        s += k[t, :, :, None] * gap[:, None, :]
        exp[t] = np.einsum('hkv,hk->hv', s, q[t])
    return exp.reshape(T, 2048), s.reshape(16, 32, 4, 32, 4).transpose(0, 3, 1, 4, 2).reshape(base.shape)

expect, end = recurrent()
for block in (8, 16, 32, 64):
    state[:] = base
    now = time.monotonic()
    gdn_chunk(out, state, qkv, alpha, beta, block)
    print(block, 1000*(time.monotonic()-now), np.max(np.abs(out-expect)), np.max(np.abs(state-end)))
    np.testing.assert_allclose(out, expect, atol=4e-7, rtol=2e-5)
    np.testing.assert_allclose(state, end, atol=4e-7, rtol=2e-5)

if '--board' in __import__('sys').argv:
    import ctypes as c
    import os
    from pathlib import Path
    default_lib = Path(__file__).resolve().parents[1] / 'pfsys_next' / 'runtime' / 'libqwen_kernels.so'
    lib = c.CDLL(os.environ.get('QWEN_GDN_CHECK_LIB', str(default_lib)))
    c_fn = lib.qwen_gdn_prefill
    c_fn.argtypes = [c.c_void_p] * 5 + [c.c_int]
    c_fn.restype = None
    state[:] = base
    then = time.monotonic()
    c_fn(out.ctypes.data, state.ctypes.data, qkv.ctypes.data, alpha.ctypes.data, beta.ctypes.data, T)
    print('native C ms={:.2f}'.format(1000 * (time.monotonic() - then)))
    np.testing.assert_allclose(out, expect, atol=4e-7, rtol=2e-5)
    np.testing.assert_allclose(state, end, atol=4e-7, rtol=2e-5)
    chunk_fn = getattr(lib, 'qwen_gdn_chunk', None)
    if chunk_fn is not None:
        chunk_fn.argtypes = [c.c_void_p] * 5 + [c.c_int] * 2
        chunk_fn.restype = None
        ref_out = np.empty_like(out)
        ref_state = np.empty_like(state)
        for block in (8, 16, 32, 64):
            for lengths in ((64,), (22, 19, 23)):
                for candidate, ys, ss in ((c_fn, ref_out, ref_state), (chunk_fn, out, state)):
                    ss[:] = base
                    offset = 0
                    began = time.monotonic()
                    for count in lengths:
                        args = (ys[offset:].ctypes.data, ss.ctypes.data,
                                qkv[offset:].ctypes.data, alpha[offset:].ctypes.data,
                                beta[offset:].ctypes.data, count)
                        candidate(*args) if candidate is c_fn else candidate(*(args + (block,)))
                        offset += count
                    elapsed = (time.monotonic() - began) * 1000
                    if candidate is c_fn:
                        recurrent_ms = elapsed
                np.testing.assert_allclose(out, ref_out, atol=4e-7, rtol=2e-5)
                np.testing.assert_allclose(state, ref_state, atol=4e-7, rtol=2e-5)
                print('chunk C {} {} recurrent={:.2f} ms chunk={:.2f} ms out={:.3g} state={:.3g}'.format(
                    block, lengths, recurrent_ms, elapsed, np.max(np.abs(out - ref_out)),
                    np.max(np.abs(state - ref_state))))
