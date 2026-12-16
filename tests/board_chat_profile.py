"""Profile two exact ChatML prompt sizes on a single initialized AX7020 runtime."""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'pfsys_next' / 'runtime'))

os.environ.setdefault("QWEN_DEBUG", "1")
from board_projection_check import check
from chat_v3 import Session, Sampler, generate, load_engine


def run():
    engine, tokenizer = load_engine(256)
    check(engine)
    decode_only = engine._prefill_pl.single_token_only and os.environ.get('QWEN_PL_HYBRID') != '1'
    sizes = (22,) if decode_only else (22, 64)
    for wanted in sizes:
        sess = Session(max_ctx=256, reserve=8)
        for base in ("Hello", "Say hello.", "Say hello in English.", ""):
            prompt = next(
                (base + " hello" * extra for extra in range(wanted + 1)
                 if len(sess.turn_ids(tokenizer.encode, base + " hello" * extra)) == wanted),
                None)
            if prompt is not None:
                break
        if prompt is None:
            raise RuntimeError("No prompt produces {} tokens".format(wanted))
        engine.reset_state()
        print("[profile] ChatML input tokens {}".format(wanted), flush=True)
        _, tokens = generate(engine, tokenizer, sess, prompt, max_new=6, sampler=Sampler())
        if len(tokens) < 2:
            raise RuntimeError("Generation did not reach the decode path")
        print("[profile] validated {} output tokens".format(len(tokens)), flush=True)

    if os.environ.get("QWEN_PL_HYBRID") == "1":
        pool = engine.paged_attn
        previous = pool.seq_len
        live_blocks = list(pool.block_table)
        snapshots = []
        for i, b in enumerate(live_blocks):
            lines = min(pool.block_size, previous - i * pool.block_size)
            snapshots.append((b, lines, pool.k_pool[b, :, :, :lines].copy(),
                              pool.v_pool[b, :, :, :lines].copy()))
        print("[profile] continuation with {} cached tokens".format(previous), flush=True)
        _, tokens = generate(engine, tokenizer, sess, "Say hello again.", max_new=6, sampler=Sampler())
        if len(tokens) < 2 or pool.seq_len <= previous or pool.block_table[:len(live_blocks)] != live_blocks:
            raise RuntimeError("Continuation lost its previous context")
        for b, lines, k, v in snapshots:
            if (pool.k_pool[b, :, :, :lines] != k).any() or (pool.v_pool[b, :, :, :lines] != v).any():
                raise RuntimeError("Continuation overwrote its cached KV prefix")
        print("[profile] confirmed KV prefix across two hybrid turns", flush=True)


if __name__ == '__main__':
    run()
