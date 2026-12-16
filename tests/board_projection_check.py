"""One real Qwen projection per supported width, through the active PL driver."""
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pfsys_next' / 'runtime'))
from qwen_real_engine import QwenRealEngine

def check(eng):
    if eng._prefill_pl is None:
        raise RuntimeError('Run with QWEN_PL=1')
    if eng._prefill_pl.extended_decode:
        eng._prefill_pl.switch_mode(True)
    tested = set()
    rng = np.random.RandomState(143)
    for name, projection in eng._gemv_cache.items():
        mant, exps, rows, width = projection[:4]
        if width in tested:
            continue
        tokens = 1 if eng._prefill_pl.single_token_only else 17
        x = rng.uniform(-1, 1, size=(tokens, width)).astype(np.float32)
        expected = np.empty((len(x), rows), dtype=np.float32)
        eng._k_prefill(expected.ctypes.data, x.ctypes.data, mant, exps, rows, width, len(x))
        before = eng._prefill_pl.run_seconds
        actual = eng._prefill_project(projection, x)
        ms = (eng._prefill_pl.run_seconds - before) * 1000
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=2e-5)
        print('PL projection {} {}x{} max_abs={:.3g} projection_ms={:.3f}'.format(
            name, rows, width, np.max(np.abs(actual - expected)), ms), flush=True)
        tested.add(width)
    if tested != {1024, 2048, 3584}:
        raise RuntimeError('Unexpected Qwen projection widths {}'.format(tested))
    cases = []
    if eng._prefill_pl._groups:
        full = next(p for p in eng._plan if p['full'])
        linear = next(p for p in eng._plan if not p['full'])
        cases = [
            ('K/V/Q', tuple(full[name] for name in ('k', 'v', 'q'))),
            ('Gate/Up', (full['mlp_gate'], full['mlp_up'])),
            ('QKV/Z', (linear['qkv'], linear['z'])),
        ]
    for name, projections in cases:
        parts = tuple(p[:4] for p in projections)
        group = eng._prefill_pl._groups.get(parts)
        if group is None or (group[0] > 6144 and tokens > 1):
            continue
        x = rng.uniform(-1, 1, size=(tokens, projections[0][3])).astype(np.float32)
        expected = tuple(eng._prefill_project(p, x) for p in projections)
        before = eng._prefill_pl.launches
        actual = eng._prefill_group(projections, x)
        assert eng._prefill_pl.launches - before == 1
        for a, b in zip(expected, actual):
            np.testing.assert_array_equal(a, b)
        print('Merged {} is bit-exact in one launch for {} tokens'.format(name, tokens), flush=True)
    if eng._ping_mode == 'resident':
        eng._prefill_pl.switch_mode(False)
        layer = eng._plan[0]
        pair = (layer['mlp_gate'], layer['mlp_up'])
        x = rng.uniform(-1, 1, size=(17, pair[0][3])).astype(np.float32)
        expected = eng._prefill_group(pair, x)
        eng._prefill_pl.stage(x)
        first = eng._prefill_pl.project_rows_group(pair, 0, 1792, len(x), bank=0)
        tail = eng._prefill_pl.project_rows_group(pair, 1792, 1792, len(x), bank=1)
        for reference, front, back in zip(expected, first, tail):
            np.testing.assert_array_equal(reference, np.concatenate((front, back), axis=1))
        print('Resident Gate/Up row slices are bit-exact', flush=True)
    print('PL counters', dict(zip(eng._prefill_pl.COUNTERS, eng._prefill_pl.totals)))


if __name__ == '__main__':
    check(QwenRealEngine())
