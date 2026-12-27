"""Host work per NPU pass, measured on the CPU (results/host.md). No NPU, at most 2 threads.

  python -m ngpu.eval.host_bench

Inputs: the real final hidden states of the saved prompts (cache/lmhead-2bit/, made by ngpu.eval.lmhead_2bit), the
checkpoint's LM head rows (the tied embedding, memory mapped as the engine does), and screen logits from an int4 LM head
emulated here (model.q4). Parts: (1) batched against per-row rescoring at every position, (2) times.
"""
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"
os.environ["KMP_BLOCKTIME"] = "0"  # as the engine's callers set it

import json  # noqa: E402
import struct  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import model as m  # noqa: E402

sys.path[:0] = [os.path.join(m.ROOT, "engine"), os.path.join(m.ROOT, "tests")]
import host_work  # noqa: E402

K_TOP, CHUNK, BLOCK = 64, 8192, 256
now = time.perf_counter


def lm_rows():
    """the tied LM head as a read-only uint16 (bf16 bits) memory map of the checkpoint, as gen_engine.STReader makes it"""
    path = os.path.join(m.MODEL, "model.safetensors")
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        info = json.loads(f.read(n))["model.embed_tokens.weight"]
    assert info["dtype"] == "BF16" and info["shape"] == [m.V, m.D]
    return path, 8 + n + info["data_offsets"][0]


def mapped():
    path, off = lm_rows()
    return np.memmap(path, np.uint16, "r", off, (m.V, m.D))


def f32(rows):
    return torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16).float()


def per_row(lg, h, rows):
    """upstream's Engine.rescore without the buffer sync"""
    ids = np.sort(torch.topk(lg, K_TOP, sorted=False).indices.numpy())
    lg[torch.from_numpy(ids)] = f32(np.ascontiguousarray(rows[ids])) @ h


def one_product(lgs, hs, rows):
    """the alternative: one matrix-matrix product over the rows any q needs"""
    ids = [np.sort(torch.topk(lg, K_TOP, sorted=False).indices.numpy()) for lg in lgs]
    union = np.unique(np.concatenate(ids))
    out = f32(np.ascontiguousarray(rows[union])) @ torch.stack(hs, 1)
    for q, (lg, i) in enumerate(zip(lgs, ids)):
        lg[torch.from_numpy(i)] = out[torch.from_numpy(np.searchsorted(union, i)), q]


def screen_blocks(H):
    """(first position, [b, V] screen logits) with the LM head in int4"""
    emb = f32(np.array(mapped()))  # ~1 GB for the few seconds the quantization takes
    qs, ss = [], []
    for r in range(0, m.V, CHUNK):
        q, s = m.q4(emb[r:r + CHUNK])
        qs.append(q)
        ss.append(s)
    del emb
    for p in range(0, len(H), BLOCK):
        x = H[p:p + BLOCK].T
        parts = []
        for q, s in zip(qs, ss):
            w = (q.view(len(q), -1, 128).float() * s[..., None]).view(len(q), -1)
            parts.append(w @ x)
        yield p, torch.cat(parts).T.contiguous()


def med(xs):
    return 1e3 * float(np.median(xs))


def timed(fn, reps):
    out = []
    for i in range(reps):
        t = now()
        fn(i)
        out.append(now() - t)
    return med(out)


def main():
    m.setup(2)
    saved = torch.load(os.path.join(m.ROOT, "cache", "lmhead-2bit", "hidden-final-ref.pt"), weights_only=True)
    H = torch.cat([s["h"] for s in saved]).float()
    rows = mapped()
    print(f"{len(H)} positions", flush=True)

    # 1. agreement, k consecutive positions per pass; 2. the logits of some positions are kept for the timing
    keep, stats = [], {k: dict(passes=0, bits_differ=0, argmax_differ=0, mm_argmax_differ=0, mm_bits_differ=0,
                               mm_max_diff=0.0, ids_differ=0, union=0) for k in (2, 4, 8)}
    for p, block in screen_blocks(H):
        if len(keep) < 2 * BLOCK:
            keep += [r.clone() for r in block]
        h = H[p:p + len(block)]
        ref = block.clone()
        for i in range(len(block)):
            per_row(ref[i], h[i], rows)
        for k, s in stats.items():
            for a in range(0, len(block) - k + 1, k):
                got, mm = block[a:a + k].clone(), block[a:a + k].clone()
                host_work.rescore_batch(list(got), list(h[a:a + k]), rows, True, K_TOP)
                one_product(list(mm), list(h[a:a + k]), rows)
                want = ref[a:a + k]
                s["passes"] += 1
                s["bits_differ"] += int((got != want).any(1).sum())
                s["argmax_differ"] += int((got.argmax(1) != want.argmax(1)).sum())
                s["mm_bits_differ"] += int((mm != want).any(1).sum())
                s["mm_argmax_differ"] += int((mm.argmax(1) != want.argmax(1)).sum())
                s["mm_max_diff"] = max(s["mm_max_diff"], float((mm - want).abs().max()))
                s["ids_differ"] += sum(not np.array_equal(host_work.top_ids(x, K_TOP), host_work.torch_top_ids(x, K_TOP))
                                       for x in block[a:a + k])
                s["union"] += len(np.unique(torch.topk(block[a:a + k], K_TOP, 1).indices.numpy()))
    for k, s in stats.items():
        s["union"] = round(s["union"] / s["passes"], 1)
        print(f"agreement k={k}: {s}", flush=True)

    # times: page cache warm (the agreement run touched the rows), medians
    n = len(keep)
    order = np.random.default_rng(1)
    for threads in (1, 2):
        torch.set_num_threads(threads)
        for k in (1, 2, 4, 8):
            t = {"per row (upstream)": [], "per row, top_ids": [], "batched": [], "one product": []}
            for i in range(200):
                a = (i * k) % (n - k)
                lgs = [keep[a + q] for q in range(k)]
                hs = [H[a + q] for q in range(k)]
                for name in order.permutation(list(t)):  # shuffled: a variant profits from the cache the last one warmed
                    work = [x.clone() for x in lgs]
                    t0 = now()
                    if name == "per row (upstream)":
                        for lg, h in zip(work, hs):
                            per_row(lg, h, rows)
                    elif name == "per row, top_ids":
                        for lg, h in zip(work, hs):
                            host_work.rescore_batch([lg], [h], rows, True, K_TOP)
                    elif name == "batched":
                        host_work.rescore_batch(work, hs, rows, True, K_TOP)
                    else:
                        one_product(work, hs, rows)
                    t[name].append(now() - t0)
            print(f"rescore threads={threads} k={k} ms/pass: " + ", ".join(f"{a} {med(b):.3f}" for a, b in t.items()),
                  flush=True)

    # stages of one row
    for threads in (1, 2):
        torch.set_num_threads(threads)
        work = [x.clone() for x in keep[:100]]
        ids = [np.sort(torch.topk(x, K_TOP, sorted=False).indices.numpy()) for x in work]
        got = [np.ascontiguousarray(rows[i]) for i in ids]
        conv = [f32(g) for g in got]
        vals = [c @ H[i] for i, c in enumerate(conv)]
        stage = {
            "topk 64": lambda i: torch.topk(work[i], K_TOP, sorted=False).indices.numpy(),
            "top_ids 64": lambda i: host_work.top_ids(work[i], K_TOP),
            "sort ids": lambda i: np.sort(ids[i]),
            "read 64 rows": lambda i: np.ascontiguousarray(rows[ids[i]]),
            "bf16 to f32": lambda i: f32(got[i]),
            "64 dot products": lambda i: conv[i] @ H[i],
            "write back": lambda i: work[i].__setitem__(torch.from_numpy(ids[i]), vals[i]),
        }
        print(f"stages threads={threads} ms: " + ", ".join(f"{a} {timed(f, 100):.3f}" for a, f in stage.items()),
              flush=True)
        # rows whose pages this process has not mapped yet (soft page faults on the OS file cache)
        fresh = []
        for i in range(30):
            r = mapped()
            t0 = now()
            np.ascontiguousarray(r[ids[i]])
            fresh.append(now() - t0)
            del r
        print(f"read 64 rows through a new mapping: {med(fresh):.3f} ms", flush=True)

    other(keep)


def other(keep):
    """the rest of the host work that runs without XRT"""
    import pytest

    import engine_stubs

    torch.set_num_threads(2)
    rng = np.random.default_rng(0)
    Vp = -(-m.V // 128) * 128
    buf = rng.standard_normal(Vp).astype(np.float32)
    old = lambda i: buf.reshape(-1, 4, 16)[:, [0, 2, 1, 3]].reshape(-1)[:m.V].copy()  # noqa: E731
    print(f"logits reorder ms (ordinary memory): upstream {timed(old, 200):.3f}, "
          f"new {timed(lambda i: host_work.unpack_logits(buf, m.V), 200):.3f}", flush=True)

    import gen_server as srv
    lgs = [x.numpy() for x in keep[:100]]
    p = type("P", (), dict(temperature=0.0, presence=0.0, frequency=0.0, rep=1.0, top_k=0, top_p=1.0, min_p=0.0))()
    pen = srv.Penalties(list(range(100, 600)))
    print(f"greedy pick ms: sample() {timed(lambda i: srv.sample(lgs[i], None, [], p, rng, pen), 100):.3f}, "
          f"finite check {timed(lambda i: np.isfinite(lgs[i]).all(), 100):.3f}, "
          f"argmax {timed(lambda i: int(lgs[i].argmax()), 100):.3f}", flush=True)

    with pytest.MonkeyPatch.context() as mp:
        ge = engine_stubs.load(mp)
        e = object.__new__(ge.Engine)
        tys = dict(A_PAR_S=4096, OBJ=4224, BP=32, S=8, ACTS=1 << 16)
        PL = type("PL", (), dict(tys, act=staticmethod(lambda n, q: {"F": 0, "PAR": 2048, "PAR_S": 4096}[n])))
        e.PL, e.tmax = PL, 4096
        e.spec = type("S", (), dict(D=m.D, HD=m.HD, window=0, embed_scale=1.0))
        e.emb = mapped()
        e.act_u16 = np.zeros(1 << 16, np.uint16)
        e.act_i32 = e.act_u16.view(np.int32)
        e.cs = {k: rng.integers(0, 1 << 16, (4096, 2 * m.HD), np.uint16) for k in ("full", "sliding")}
        e.actbo = type("B", (), dict(sync=lambda *a: None))()
        print(f"write_token without the sync, ms: {timed(lambda i: e.write_token(1000 + i, 100 + i), 200):.3f}",
              flush=True)

    over = []
    for _ in range(50):
        t = now()
        time.sleep(0.026)
        over.append(now() - t - 0.026)
    print(f"time.sleep(26 ms) wakes late by: median {med(over):.3f} ms, max {1e3 * max(over):.3f} ms; "
          f"one sleep(0): {timed(lambda i: time.sleep(0), 1000) * 1e3:.2f} us")


if __name__ == "__main__":
    main()
