"""Check greedy verification and rejection against the live single-token runner."""
import sys
import time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pfsys_next' / 'runtime'))
from chat_v3 import IM_END, Session, load_engine
from prompt_lookup import draft_suffix

eng, tokenizer = load_engine(256)
pl = eng._prefill_pl
positions = 8 if pl.verify8 else 3
prompt = 'Continue the pattern, copying the text exactly. Red blue green red blue green red blue green red blue green.'
prefix = Session(max_ctx=256, reserve=8).turn_ids(tokenizer.encode, prompt)
pool = eng.paged_attn

def start():
    eng.reset_state()
    return eng.prefill(prefix, predict_last=True)

def states():
    return [(eng.conv_states[l].copy(), eng.recurrent_states[l].copy())
            for l in eng.linear_attn_layers]

cur = start()
expected = []
committed = []
began = time.monotonic()
nxt = cur
for _ in range(positions):
    nxt = eng.forward_token(nxt)
    expected.append(nxt)
    committed.append(states())
serial_time = time.monotonic() - began

assert start() == cur
n0 = pool.seq_len
began = time.monotonic()
before = pl.totals
projection_before = pl.run_seconds
good = eng.verify_lookup(cur, expected[:-1])
hit = time.monotonic() - began
assert good == expected and pool.seq_len == n0 + positions, (good, expected)
if pl.verify8:
    byte_count = pl.totals[1] - before[1] + pl.totals[3] - before[3]
    assert 490000000 <= byte_count <= 515000000, byte_count
    print('Verified {} positions in one weight scan, HP bytes={}, PL projection={:.1f} ms'.format(
          positions, byte_count, 1000 * (pl.run_seconds - projection_before)), flush=True)
for (conv, gdn), (exp_conv, exp_gdn) in zip(states(), committed[-1]):
    np.testing.assert_allclose(conv, exp_conv, rtol=2e-5, atol=2e-5)
    np.testing.assert_allclose(gdn, exp_gdn, rtol=2e-5, atol=2e-5)

assert start() == cur
n0 = pool.seq_len
began = time.monotonic()
bad = eng.verify_lookup(cur, [(expected[0] + 1) % 65536] + expected[1:-1])
miss = time.monotonic() - began
assert bad == expected[:1] and pool.seq_len == n0 + 1
for (conv, gdn), (exp_conv, exp_gdn) in zip(states(), committed[0]):
    np.testing.assert_array_equal(conv, exp_conv)
    np.testing.assert_array_equal(gdn, exp_gdn)
assert eng.forward_token(bad[0]) == expected[1]
candidate = draft_suffix(prefix + [cur], positions - 1, IM_END)
print('Lookup draft available={} prefix_replay_verified=True'.format(bool(candidate)))
print('Greedy serial {}={:.3f}s unanimous draft={:.3f}s rejected draft={:.3f}s'.format(
      positions, serial_time, hit, miss))
