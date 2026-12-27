"""Can the NPU screen the LM head with 2 bits per weight while the host recomputes the top N rows exactly? CPU only.

  python -m ngpu.eval.lmhead_2bit          final hidden states, then screen quality of every encoding
  python -m ngpu.eval.lmhead_2bit time     host rescoring time (single-threaded numpy, not the final kernel)

The final hidden states of the saved prompts (results/bench-baseline-*.json) are computed once with the int4 target
emulation (model.py's parts, one layer of weights in memory at a time) and cached in cache/lmhead-2bit/.
The int4 LM head is read from the engine's packed file in cache/packed/. At most 2 threads and about 1.5 GB of RAM.
"""
import os
import sys

THREADS = "1" if "time" in sys.argv[1:] else "2"
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = THREADS

import ctypes  # noqa: E402
import glob  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from . import model as m  # noqa: E402
from .verify_pack import unpack  # noqa: E402
from .verify_target import refs  # noqa: E402

WORK = os.path.join(m.ROOT, "cache", "lmhead-2bit")
CHUNK = 8192
NS = (16, 32, 64, 128, 256)
KEEP = max(NS)


def wait_for_ram(gb=3.0):
    class S(ctypes.Structure):
        _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(x, ctypes.c_uint64) for x in "abcdefg"]
    while True:
        s = S(n=ctypes.sizeof(S))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        if s.b >= gb * 2**30:  # b: available physical memory
            return
        print(f"{s.b / 2**30:.1f} GB free, waiting", flush=True)
        time.sleep(30)


def hidden():
    """{set, P, answer, h [T, D] bf16 final normed hidden states, top [T] emulated token} per saved prompt"""
    path = os.path.join(WORK, "hidden-final-ref.pt")
    if os.path.exists(path):
        return torch.load(path, weights_only=True)
    R = refs()
    streams = [p + t for _, _, p, t, _ in R]
    b = lambda x: x.bfloat16().float()
    with m.ckpt() as fc:
        xs = []
        emb = fc.get_slice("model.embed_tokens.weight")
        for s in streams:
            xs.append(torch.cat([emb[i:i + 1] for i in s]).float())
        for i in range(m.NL):
            wait_for_ram()
            t0 = time.time()
            p = f"model.layers.{i}."
            w = {k: m.deq(fc.get_tensor(p + v + ".weight")) for k, v in m.MATS.items()}
            n1 = fc.get_tensor(p + "input_layernorm.weight").float()
            n2 = fc.get_tensor(p + "post_attention_layernorm.weight").float()
            for j, x in enumerate(xs):
                pos = torch.arange(len(x))
                h = b(m.rms(x, n1))
                q, k, v = (m.heads(b(h @ w[r].T), n) for r, n in (("q", m.NH), ("k", m.NKV), ("v", m.NKV)))
                q, k = m.rope(q, pos), b(m.rope(k, pos))
                k, v = k.repeat_interleave(m.NH // m.NKV, 0), v.repeat_interleave(m.NH // m.NKV, 0)
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(-1, m.D)
                x = x + b(b(a) @ w["o"].T)
                h = b(m.rms(x, n2))
                xs[j] = x + b(b(F.silu(b(h @ w["gate"].T)) * b(h @ w["up"].T)) @ w["down"].T)
            del w
            print(f"layer {i}: {time.time() - t0:.0f} s", flush=True)
        fin = fc.get_tensor("model.norm.weight").float()
    out = [dict(set=s, P=len(p), answer=t, h=m.rms(x, fin).bfloat16()) for (s, _, p, t, _), x in zip(R, xs)]
    os.makedirs(WORK, exist_ok=True)
    torch.save(out, path)
    return out


def int16_act(h):
    """the cores' activation quantizer (gen_kern.cc quant_groups): int16, one power-of-two scale per 128 values"""
    g = h.view(len(h), -1, 128)
    sc = torch.exp2(torch.floor(torch.log2(g.abs().amax(2, keepdim=True).clamp_min(2.0**-95))) - 14)
    return ((g / sc).round() * sc).view_as(h)


# ---- encodings: (bf16 rows as f32 [n, D], int4 q [n, D], int4 scales [n, D / 128]) -> approximate rows f32 ----
def grouped(x, g=128):
    return x.reshape(len(x), -1, g)


def refit(W, c, g=128):
    """least squares scale per group for fixed codes c, stored as bf16"""
    W, c = grouped(W, g), grouped(c, g)
    s = ((W * c).sum(2) / c.pow(2).sum(2).clamp_min(1e-12)).bfloat16().float()
    return (c * s[..., None]).reshape(len(W), -1)


def lloyd(W, g=128, iters=12):
    """best uniform 4-level quantizer {-3,-1,1,3} x s per group: alternate codes and least squares scale"""
    w = grouped(W, g)
    a = w.abs()
    best_e = torch.full(a.shape[:2], float("inf"))
    best_s = torch.zeros(a.shape[:2])
    for init in (0.6, 0.9, 1.3):
        s = a.mean(2) * init / 1.5
        for _ in range(iters):
            c = 1 + 2 * (a > 2 * s[..., None]).float()
            s = (a * c).sum(2) / c.pow(2).sum(2)
        s = s.bfloat16().float()
        c = 1 + 2 * (a > 2 * s[..., None]).float()
        e = (a - c * s[..., None]).pow(2).sum(2)
        better = e < best_e
        best_e, best_s = torch.where(better, e, best_e), torch.where(better, s, best_s)
    c = 1 + 2 * (a > 2 * best_s[..., None]).float()
    return (torch.where(w < 0, -c, c) * best_s[..., None]).reshape(len(W), -1)


def two_level(W, g=128, iters=12):
    """levels {-b,-a,a,b} with a and b fitted per group (2 scales per group)"""
    w = grouped(W, g)
    a = w.abs()
    t = a.mean(2) * 1.3
    for _ in range(iters):
        hi = a > t[..., None]
        nh = hi.sum(2)
        x = (a * ~hi).sum(2) / (g - nh).clamp_min(1)
        y = (a * hi).sum(2) / nh.clamp_min(1)
        t = (x + y) / 2
    v = torch.where(a > t[..., None], y.bfloat16().float()[..., None], x.bfloat16().float()[..., None])
    return torch.where(w < 0, -v, v).reshape(len(W), -1)


def top2(q):
    return (q >> 2).float()  # -2 .. 1: the upper two bits of the int4 value


def encodings(mean):
    """name -> (bytes of one half panel [32 rows x 128], function). Current int4 is 2112 bytes."""
    exp = lambda s: s.repeat_interleave(128, 1)
    return {
        "int4 (current)": (2112, lambda W, q, s: q.float() * exp(s)),
        "top2 plain": (1088, lambda W, q, s: 4 * top2(q) * exp(s)),
        "top2 midpoint": (1088, lambda W, q, s: (4 * top2(q) + 1.5) * exp(s)),
        "top2 refit": (1088, lambda W, q, s: refit(W, top2(q) + 0.375)),
        "own 2-bit (Lloyd)": (1088, lambda W, q, s: lloyd(W)),
        "own 2-bit, mean row removed": (1088, lambda W, q, s: lloyd(W - mean)),
        "own 2-bit, two levels, mean removed": (1152, lambda W, q, s: two_level(W - mean)),
        "own 2-bit, groups of 64, mean removed": (1152, lambda W, q, s: lloyd(W - mean, 64)),
    }


def lm_parts():
    """int4 codes and scales of the LM head from the engine's packed file"""
    path = glob.glob(os.path.join(m.ROOT, "cache", "packed", "*rtn_v1*.npk"))[0]
    f = np.memmap(path, np.uint8, "r")
    off, size = 502157312 + 8448, m.V // 64 * (m.D // 128) * 4224  # verify_pack.py's LM + O
    for r in range(0, m.V, CHUNK):
        n = min(CHUNK, m.V - r)
        q, s = unpack(f[off + r // 64 * (size // (m.V // 64)):][:n // 64 * (size // (m.V // 64))], n, m.D)
        yield r, q, s


def rows_bf16(r, n):
    with m.ckpt() as c:
        return c.get_slice("model.embed_tokens.weight")[r:r + n].float()


def main():
    m.setup(threads=2)
    wait_for_ram()
    assert m.V % 64 == 0
    S = hidden()
    H = torch.cat([r["h"] for r in S]).float()
    T = len(H)
    gen, sets, emu_tok = [], [], []
    base = 0
    for r in S:
        for j, t in enumerate(r["answer"]):
            gen.append(base + r["P"] - 1 + j)
            sets.append(r["set"])
            emu_tok.append(t)
        base += len(r["h"])
    gen = torch.tensor(gen)
    Hq = int16_act(H)

    # pass 1: exact argmax over the whole vocabulary, the mean row
    wait_for_ram()
    best = torch.full((T,), -float("inf"))
    true = torch.zeros(T, dtype=torch.long)
    mean = torch.zeros(m.D)
    for r in range(0, m.V, CHUNK):
        W = rows_bf16(r, min(CHUNK, m.V - r))
        mean += W.sum(0)
        v, i = (W @ H.T).max(0)
        up = v > best
        best, true = torch.where(up, v, best), torch.where(up, i + r, true)
    mean /= m.V
    print(f"{T} positions, {len(gen)} generated; emulated exact argmax equals the engine's saved token at "
          f"{(true[gen] == torch.tensor(emu_tok)).float().mean():.4f}", flush=True)

    # approximate score of the true token per encoding
    enc = encodings(mean)
    uniq, inv = true.unique(return_inverse=True)
    q_u = torch.zeros(len(uniq), m.D, dtype=torch.int8)
    s_u = torch.zeros(len(uniq), m.D // 128)
    W_u = torch.zeros(len(uniq), m.D)
    for r, q, s in lm_parts():
        sel = (uniq >= r) & (uniq < r + len(q))
        q_u[sel], s_u[sel] = q[uniq[sel] - r], s[uniq[sel] - r]
    with m.ckpt() as c:
        sl = c.get_slice("model.embed_tokens.weight")
        for k, t in enumerate(uniq.tolist()):
            W_u[k] = sl[t:t + 1][0].float()
    st = {n: (f(W_u, q_u, s_u)[inv] * Hq).sum(1) for n, (_, f) in enc.items()}

    # pass 2: top KEEP candidates per encoding with their exact logits, and the rank of the true token
    top = {n: (torch.full((T, KEEP), -float("inf")), torch.zeros(T, KEEP, dtype=torch.long),
               torch.full((T, KEEP), -float("inf"))) for n in enc}  # approx, id, exact
    above = {n: torch.zeros(T, dtype=torch.long) for n in enc}
    err = {n: [0.0, 0.0, 0] for n in enc}
    for r, q, s in lm_parts():
        wait_for_ram()
        t0 = time.time()
        W = rows_bf16(r, len(q))
        if r == 0:  # the packed file holds the codes the recipe in model.py gives
            a, b = m.q4(W[:512])
            assert torch.equal(a, q[:512]) and torch.equal(b, s[:512])
        E = (W @ H.T).T.contiguous()
        here = (true >= r) & (true < r + len(q))
        at = here.nonzero()[:, 0]
        for n, (_, f) in enc.items():
            L = (f(W, q, s) @ Hq.T).T.contiguous()
            d = L[::7] - E[::7]
            # the spread of the error over the vocabulary at one position is what moves ranks; a common shift does not
            err[n][0] += d.sum(1).double()
            err[n][1] += d.pow(2).sum(1).double()
            err[n][2] += d.shape[1]
            above[n] += (L > st[n][:, None]).sum(1)
            above[n][at] -= (L[at, true[at] - r] > st[n][at]).long()
            v, i = L.topk(KEEP, 1)
            va, ia, ea = top[n]
            va, ia = torch.cat([va, v], 1), torch.cat([ia, i + r], 1)
            ea = torch.cat([ea, E.gather(1, i)], 1)
            va, j = va.topk(KEEP, 1)
            top[n] = va, ia.gather(1, j), ea.gather(1, j)
            del L
        print(f"rows {r + len(q)}/{m.V}: {time.time() - t0:.0f} s", flush=True)

    # the current method: int4 top 64, exact rescoring
    pick = lambda n, N: top[n][1][:, :N].gather(1, top[n][2][:, :N].argmax(1, keepdim=True))[:, 0]
    cur = pick("int4 (current)", 64)
    res = dict(positions=T, generated=len(gen),
               engine_token_match=float((true[gen] == torch.tensor(emu_tok)).float().mean()),
               current_vs_exact_gen=int((cur[gen] != true[gen]).sum()),
               current_vs_exact_all=int((cur != true).sum()), enc={})
    names = np.array(sets)
    for n, (bytes_, _) in enc.items():
        rank = above[n] + 1
        e = err[n]
        spread = float((e[1] / e[2] - (e[0] / e[2])**2).clamp_min(0).mean().sqrt())
        d = dict(bytes=bytes_, mb=m.V // 64 * (m.D // 128) * 2 * bytes_ / 1e6, error_std=spread,
                 rank_max_gen=int(rank[gen].max()), rank_max_all=int(rank.max()),
                 rank_q=[float(np.quantile(rank[gen].numpy(), x)) for x in (0.5, 0.99, 0.999)], N={})
        for N in NS:
            p = pick(n, N)
            d["N"][N] = dict(
                diff_cur_gen=int((p[gen] != cur[gen]).sum()), diff_cur_all=int((p != cur).sum()),
                diff_exact_gen=int((p[gen] != true[gen]).sum()), diff_exact_all=int((p != true).sum()),
                sets={x: int((p[gen] != cur[gen])[torch.from_numpy(names == x)].sum()) for x in ("chat", "edit", "repeat")})
        res["enc"][n] = d
        print(n, json.dumps(d), flush=True)
    res["set_sizes"] = {x: int((names == x).sum()) for x in ("chat", "edit", "repeat")}
    with open(os.path.join(WORK, "result.json"), "w") as f:
        json.dump(res, f, indent=1)
    print({k: v for k, v in res.items() if k != "enc"})


def timing():
    """one thread: gather N bf16 rows of the LM head, widen to f32, dot with the hidden state, argmax"""
    m.setup(threads=1)
    wait_for_ram()
    with m.ckpt() as c:
        lm = c.get_tensor("model.embed_tokens.weight").view(torch.int16).numpy().view(np.uint16)
    H = torch.cat([r["h"] for r in hidden()]).float().numpy()
    rng = np.random.default_rng(0)
    for N in NS:
        ids = [np.sort(rng.choice(m.V, N, replace=False)) for _ in range(1600)]  # random rows: the cache is cold
        out = {}
        for rows in (1, 8):
            ts = []
            for a in range(0, len(ids) - rows + 1, rows):
                t0 = time.perf_counter()
                for k in range(rows):
                    r = (lm[ids[a + k]].astype(np.uint32) << 16).view(np.float32)
                    int(ids[a + k][np.argmax(r @ H[(a + k) % len(H)])])
                ts.append(time.perf_counter() - t0)
            out[rows] = (np.median(ts) * 1e3, np.quantile(ts, 0.9) * 1e3)
        print(f"N={N}: 1 row median {out[1][0]:.3f} ms (p90 {out[1][1]:.3f}), "
              f"8 rows median {out[8][0]:.3f} ms (p90 {out[8][1]:.3f})", flush=True)


if __name__ == "__main__":
    timing() if "time" in sys.argv[1:] else main()
