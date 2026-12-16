"""Check GDN state tiling and block activation rounding on the board."""
import ctypes
import os
from pathlib import Path

import numpy as np

os.environ.setdefault('OMP_NUM_THREADS', '2')
kernels = ctypes.CDLL(str(Path(__file__).resolve().parents[1] / 'pfsys_next' / 'runtime' / 'libqwen_kernels.so'))
single = kernels.gdn_recurrent_step
single.argtypes = [ctypes.c_void_p] * 7 + [ctypes.c_int] * 2
single.restype = None
batch = kernels.qwen_gdn_prefill
batch.argtypes = [ctypes.c_void_p] * 5 + [ctypes.c_int]
batch.restype = None

rng = np.random.RandomState(7020)
qkv = rng.uniform(-0.1, 0.1, (64, 6144)).astype(np.float32)
a = rng.uniform(0.75, 1.0, (64, 16)).astype(np.float32)
b = rng.uniform(0.01, 0.9, (64, 16)).astype(np.float32)
prior = rng.uniform(-0.02, 0.02, (16, 128, 128)).astype(np.float32)
expected_state, actual_state = prior.copy(), prior.copy()
expected = np.empty((64, 2048), dtype=np.float32)
actual = np.empty_like(expected)

for t in range(len(qkv)):
    p = qkv[t].ctypes.data
    single(expected[t].ctypes.data, expected_state.ctypes.data, p, p + 8192, p + 16384,
           a[t].ctypes.data, b[t].ctypes.data, 16, 128)

for start, end in ((0, 21), (21, len(qkv))):
    batch(actual[start].ctypes.data, actual_state.ctypes.data, qkv[start].ctypes.data,
          a[start].ctypes.data, b[start].ctypes.data, end - start)

assert np.array_equal(expected.view(np.uint32), actual.view(np.uint32))
assert np.array_equal(expected_state.view(np.uint32), actual_state.view(np.uint32))
print('GDN bit-exact for 64 outputs and final state over two chunks')

pack = kernels.qwen_pl_pack
pack.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 2
pack.restype = None
x = rng.uniform(-1.0, 1.0, (64, 3584)).astype(np.float32)
x[0, :64] = 0.0
x[1, :64] = np.arange(-32, 32, dtype=np.float32) + 0.5
x[1, 0] = 16384.0
x[2, :64] = x[2, :64] * np.float32(1e-21)
blocks = x.reshape(64, -1, 64)
amax = np.max(np.abs(blocks), axis=2)
usable = amax > np.float32(1e-20)
scale = np.zeros_like(amax)
scale[usable] = amax[usable] / np.float32(16384.0)
ratio = np.zeros_like(amax)
ratio[usable] = np.float32(16384.0) / amax[usable]
want = np.rint(blocks * ratio[:, :, None]).astype(np.int16)
got = np.empty_like(want)
got_scale = np.empty_like(scale)
pack(x.ctypes.data, got.ctypes.data, got_scale.ctypes.data, *x.shape)
assert np.array_equal(want, got)
assert np.array_equal(scale.view(np.uint32), got_scale.view(np.uint32))
print('Quantization bit-exact for 229376 scalars, including signed half ties')

# Compare batched preparation and gated normalization to the original entry points.
if hasattr(kernels, 'qwen_gdn_prepare'):
    tokens = 17
    qkv_test = rng.normal(0.0, 0.2, (tokens, 6144)).astype(np.float32)
    norm_test = rng.normal(0.0, 0.2, (tokens, 1024)).astype(np.float32)
    conv_ref = rng.normal(0.0, 0.2, (3, 6144)).astype(np.float32)
    conv_batch = conv_ref.copy()
    conv_split = conv_ref.copy()
    conv_w = rng.normal(0.0, 0.2, (6144, 4)).astype(np.float32)
    wa = rng.normal(0.0, 0.03, (16, 1024)).astype(np.float32)
    wb = rng.normal(0.0, 0.03, (16, 1024)).astype(np.float32)
    nea = -np.ones(16, dtype=np.float32)
    dt = np.zeros(16, dtype=np.float32)
    mixed_ref = np.empty_like(qkv_test)
    mixed_batch = np.empty_like(qkv_test)
    alpha_ref = np.empty((tokens, 16), dtype=np.float32)
    beta_ref = np.empty_like(alpha_ref)
    alpha_batch = np.empty_like(alpha_ref)
    beta_batch = np.empty_like(alpha_ref)
    ptr = ctypes.c_void_p
    ci = ctypes.c_int
    cf = ctypes.c_float

    conv = kernels.causal_conv1d_update_silu
    conv.argtypes = [ptr] * 4 + [ci]
    conv.restype = None
    qk = kernels.qk_l2norm
    qk.argtypes = [ptr] * 2 + [ci] * 2
    qk.restype = None
    gates = kernels.gdn_gates
    gates.argtypes = [ptr] * 7 + [ci] * 2
    gates.restype = None
    prepare = kernels.qwen_gdn_prepare
    prepare.argtypes = [ptr] * 11 + [ci]
    prepare.restype = None

    for t in range(tokens):
        mixed_ptr = mixed_ref[t].ctypes.data
        conv(mixed_ptr, qkv_test[t].ctypes.data, conv_ref.ctypes.data, conv_w.ctypes.data, 6144)
        qk(mixed_ptr, mixed_ptr + 8192, 16, 128)
        gates(alpha_ref[t].ctypes.data, beta_ref[t].ctypes.data, norm_test[t].ctypes.data,
              wa.ctypes.data, wb.ctypes.data, nea.ctypes.data, dt.ctypes.data, 16, 1024)
    prepare(mixed_batch.ctypes.data, alpha_batch.ctypes.data, beta_batch.ctypes.data,
            qkv_test.ctypes.data, norm_test.ctypes.data, conv_batch.ctypes.data, conv_w.ctypes.data,
            wa.ctypes.data, wb.ctypes.data, nea.ctypes.data, dt.ctypes.data, tokens)

    for left, right in ((mixed_ref, mixed_batch), (conv_ref, conv_batch),
                        (alpha_ref, alpha_batch), (beta_ref, beta_batch)):
        assert np.array_equal(left.view(np.uint32), right.view(np.uint32))

    if hasattr(kernels, 'qwen_gdn_gates_batch'):
        gates_batch = kernels.qwen_gdn_gates_batch
        gates_batch.argtypes = [ptr] * 7 + [ci]
        gates_batch.restype = None
        alpha_batch.fill(np.nan)
        beta_batch.fill(np.nan)
        mixed_batch.fill(np.nan)
        gates_batch(alpha_batch.ctypes.data, beta_batch.ctypes.data, norm_test.ctypes.data,
                    wa.ctypes.data, wb.ctypes.data, nea.ctypes.data, dt.ctypes.data, tokens)
        prepare(mixed_batch.ctypes.data, None, None, qkv_test.ctypes.data, None,
                conv_split.ctypes.data, conv_w.ctypes.data, None, None, None, None, tokens)
        for left, right in ((mixed_ref, mixed_batch), (conv_ref, conv_split),
                            (alpha_ref, alpha_batch), (beta_ref, beta_batch)):
            assert np.array_equal(left.view(np.uint32), right.view(np.uint32))
        print('Independent GDN gates and Conv/QK are bit-exact')

    attn = rng.normal(0.0, 0.2, (tokens, 2048)).astype(np.float32)
    z = rng.normal(0.0, 0.2, (tokens, 2048)).astype(np.float32)
    w = rng.normal(1.0, 0.2, 128).astype(np.float32)
    out_ref = np.empty_like(attn)
    out_batch = np.empty_like(attn)
    gated = kernels.rmsnorm_gated
    gated.argtypes = [ptr] * 4 + [ci] * 2 + [cf]
    gated.restype = None
    finish = kernels.qwen_gdn_finish
    finish.argtypes = [ptr] * 4 + [ci]
    finish.restype = None
    for t in range(tokens):
        gated(out_ref[t].ctypes.data, attn[t].ctypes.data, z[t].ctypes.data,
              w.ctypes.data, 16, 128, 1e-6)
    finish(out_batch.ctypes.data, attn.ctypes.data, z.ctypes.data, w.ctypes.data, tokens)
    assert np.array_equal(out_ref.view(np.uint32), out_batch.view(np.uint32))
    print('GDN batched preparation, causal state and gated normalization bit-exact')

if hasattr(kernels, 'qwen_pl_pack_ffn'):
    batch, width = 17, 3584
    gate, up = [rng.uniform(-5, 5, (batch, width)).astype(np.float32) for _ in range(2)]
    result = np.empty_like(gate)
    kernels.swiglu.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int]
    kernels.swiglu.restype = None
    for t in range(batch):
        kernels.swiglu(result[t].ctypes.data, gate[t].ctypes.data, up[t].ctypes.data, width)
    ref_x = np.empty((batch, width), dtype=np.int16)
    ref_scales = np.empty((batch, width // 64), dtype=np.float32)
    want_x, want_scales = np.empty_like(ref_x), np.empty_like(ref_scales)
    pack(result.ctypes.data, ref_x.ctypes.data, ref_scales.ctypes.data, batch, width)
    ffn = kernels.qwen_pl_pack_ffn
    ffn.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 2
    ffn.restype = None
    ffn(gate.ctypes.data, up.ctypes.data, want_x.ctypes.data, want_scales.ctypes.data, batch, width)
    np.testing.assert_array_equal(ref_x, want_x)
    np.testing.assert_array_equal(ref_scales.view(np.uint32), want_scales.view(np.uint32))
    print('Fused PS SwiGLU and A16 packing are bit-exact')
