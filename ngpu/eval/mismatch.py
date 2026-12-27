"""Where the k-row engine's k = 1 tokens differ from upstream's: near tie or error? CPU only (results/mismatches.md).

  scripts\\py.cmd -m ngpu.eval.mismatch ref       both engines' saved tokens against an f32 reference of the int4 weights
  scripts\\py.cmd -m ngpu.eval.mismatch krow [ID ..]  the first differing positions on the k-row engine's emulated cores

ref: every saved token stream runs through the int4 target (model.q4's weights, equal to the packed file: verify_pack) twice:
"f32" without any rounding between the operations, "bf16" with the values between them rounded to bf16. The logits are those of the
checkpoint's bf16 LM head rows over the whole vocabulary, which both engines approximate by a screen and exact rescoring.
krow: the real core code (tests/aie_emu) up to the differing position, about 15 s per 8 tokens. Its final hidden state times all LM head
rows is the exact answer; the raw 2-bit screen logits of the same pass show the rank the screen gave that token.
"""
import json
import os
import sys

for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "2"

import time  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from . import lmhead_2bit as lm2  # noqa: E402
from . import model as m  # noqa: E402

WORK = os.path.join(m.ROOT, "cache", "mismatch")
SETS = ("chat", "edit", "repeat")


def saved():
    """[{set, id, prompt, base, ours, base_margins, ours_margins, at (first differing token or None)}]"""
    out = []
    for s in SETS:
        a, b = (json.load(open(os.path.join(m.ROOT, "results", f"bench-{n}.json"), encoding="utf-8"))
                for n in (f"baseline-{s}", f"ours-{s}-k1"))
        for p, q, x, y in zip(a["prompts"], b["prompts"], a["tokens"], b["tokens"]):
            assert p["prompt_ids"] == q["prompt_ids"]
            out.append(dict(set=s, id=p["id"], prompt=p["prompt_ids"], base=x, ours=y, base_margins=p["margins"],
                            ours_margins=q["margins"], at=next((i for i, (u, v) in enumerate(zip(x, y)) if u != v), None)))
    return out


def hidden(streams):
    """{variant: final normed hidden states of all streams, one after the other}, f32"""
    path = os.path.join(WORK, "hidden.pt")
    if os.path.exists(path):
        d = torch.load(path, weights_only=True)
        if d["streams"] == streams:
            return d["h"]
    rounded = {"f32": lambda x: x, "bf16": lambda x: x.bfloat16().float()}
    with m.ckpt() as fc:
        emb = fc.get_slice("model.embed_tokens.weight")
        ids = sorted({t for s in streams for t in s})
        rows = dict(zip(ids, torch.cat([emb[i:i + 1] for i in ids]).float()))
        xs = {v: [torch.stack([rows[t] for t in s]) for s in streams] for v in rounded}
        del rows
        state, start = os.path.join(WORK, "layers.pt"), 0
        os.makedirs(WORK, exist_ok=True)
        if os.path.exists(state):
            d = torch.load(state, weights_only=True)
            if d["streams"] == streams:
                xs, start = d["xs"], d["next"]
        for i in range(start, m.NL):
            lm2.wait_for_ram(2.6)
            t0, p = time.time(), f"model.layers.{i}."
            w = {k: m.deq(fc.get_tensor(p + n + ".weight")) for k, n in m.MATS.items()}
            n1, n2 = (fc.get_tensor(p + n + ".weight").float() for n in ("input_layernorm", "post_attention_layernorm"))
            for v, b in rounded.items():
                for j, x in enumerate(xs[v]):
                    pos = torch.arange(len(x))
                    h = b(m.rms(x, n1))
                    q, k, val = (m.heads(b(h @ w[r].T), n) for r, n in (("q", m.NH), ("k", m.NKV), ("v", m.NKV)))
                    q, k = m.rope(q, pos), b(m.rope(k, pos))
                    k, val = (z.repeat_interleave(m.NH // m.NKV, 0) for z in (k, val))
                    a = F.scaled_dot_product_attention(q, k, val, is_causal=True).transpose(0, 1).reshape(-1, m.D)
                    x = x + b(b(a) @ w["o"].T)
                    h = b(m.rms(x, n2))
                    xs[v][j] = x + b(b(F.silu(b(h @ w["gate"].T)) * b(h @ w["up"].T)) @ w["down"].T)
            del w
            torch.save(dict(streams=streams, xs=xs, next=i + 1), state)
            print(f"layer {i}: {time.time() - t0:.0f} s", flush=True)
        fin = fc.get_tensor("model.norm.weight").float()
    out = {v: m.rms(torch.cat(x), fin) for v, x in xs.items()}
    torch.save(dict(streams=streams, h=out), path)
    os.remove(state)
    return out


def exact(H, toks):
    """(two best ids, their logits, logits of toks) per row of H over all bf16 LM head rows"""
    val, ids, own = torch.full((len(H), 2), -torch.inf), torch.zeros(len(H), 2, dtype=torch.long), torch.zeros(len(H))
    for r in range(0, m.V, lm2.CHUNK):
        lg = (lm2.rows_bf16(r, min(lm2.CHUNK, m.V - r)) @ H.T).T
        here = ((toks >= r) & (toks < r + lg.shape[1])).nonzero()[:, 0]
        own[here] = lg[here, toks[here] - r]
        t = lg.topk(2)
        val, j = torch.cat([val, t.values], 1).topk(2)
        ids = torch.cat([ids, t.indices + r], 1).gather(1, j)
    return ids, val, own


def screen_rank(H, want):
    """rank (1 = best) of each of the tokens want [rows, n] in the 2-bit screen of its row of H"""
    x = lm2.int16_act(H)
    uniq, inv = want.unique(return_inverse=True)
    w = torch.zeros(len(uniq), m.D)
    for r, q, s in lm2.lm_parts():
        sel = (uniq >= r) & (uniq < r + len(q))
        at = uniq[sel] - r
        w[sel] = 4 * lm2.top2(q[at]) * s[at].repeat_interleave(128, 1)
    score = (w[inv] * x[:, None]).sum(2)
    above = torch.zeros_like(want)
    for r, q, s in lm2.lm_parts():
        lg = (4 * lm2.top2(q) * s.repeat_interleave(128, 1)) @ x.T
        for n in range(want.shape[1]):
            above[:, n] += ((lg > score[:, n] + 1e-4) & (torch.arange(r, r + len(q))[:, None] != want[:, n])).sum(0)
    return above + 1


def ref():
    S = saved()
    streams, where = [], []                      # where: (engine, index in S) per stream
    for i, r in enumerate(S):
        for e in ("base", "ours"):
            if e == "base" or r["at"] is not None:
                streams.append(r["prompt"] + r[e])
                where.append((e, i))
    Hs = hidden(streams)
    toks, rows, tag, base = [], [], [], 0        # generated positions
    for s, (e, i) in zip(streams, where):
        P = len(S[i]["prompt"])
        for j, t in enumerate(S[i][e]):
            toks.append(t)
            rows.append(base + P - 1 + j)
            tag.append((e, i, j))
        base += len(s)
    toks, rows = torch.tensor(toks), torch.tensor(rows)
    index = {t: n for n, t in enumerate(tag)}
    first = {i: index["base", i, r["at"]] for i, r in enumerate(S) if r["at"] is not None}
    result = {}
    for v, H in Hs.items():
        H = H[rows]
        ids, val, own = exact(H, toks)
        rank = screen_rank(H, ids[:, :1])[:, 0]
        print(f"\n== reference {v}: worst screen rank of the exact best token over {len(H)} positions: {int(rank.max())}")
        for i, n in first.items():
            r, a = S[i], S[i]["at"]
            pair = torch.tensor([[r["base"][a], r["ours"][a]]])
            _, _, lb = exact(H[n:n + 1], pair[0, :1])
            _, _, lo = exact(H[n:n + 1], pair[0, 1:])
            sr = screen_rank(H[n:n + 1], pair)[0].tolist()
            print(f"{r['set']} {r['id']} token {a}: exact best {int(ids[n, 0])} {float(val[n, 0]):.4f}, second {int(ids[n, 1])} "
                  f"{float(val[n, 1]):.4f}; baseline {pair[0, 0]} {float(lb):.4f} screen rank {sr[0]}, "
                  f"ours {pair[0, 1]} {float(lo):.4f} screen rank {sr[1]}")
        for e in ("base", "ours"):
            sel, eng = [], []
            for i, r in enumerate(S):
                src = e if (e, i, 0) in index else "base"
                sel += [index[src, i, j] for j in range(len(r[e]))]
                eng += r[f"{e}_margins"]
            sel, eng = torch.tensor(sel), torch.tensor(eng)
            miss = toks[sel] != ids[sel, 0]
            # the engine's token minus the best other one, in the engine and in the reference
            gap = torch.where(miss, own[sel] - val[sel, 0], val[sel, 0] - val[sel, 1])
            noise = eng - gap
            per = {s: [0, 0] for s in SETS}
            k = 0
            for r in S:
                per[r["set"]][0] += int(miss[k:k + len(r[e])].sum())
                per[r["set"]][1] += len(r[e])
                k += len(r[e])
            lost = -gap[miss]
            print(f"{e}: {int(miss.sum())} of {len(sel)} saved tokens are not the reference's best {per}; the reference prefers its own by "
                  f"median {float(lost.median()):.4f}, max {float(lost.max()):.4f}; margin error: mean {float(noise.mean()):.4f}, "
                  f"std {float(noise.std()):.4f}, |median| {float(noise.abs().median()):.4f}, 99 % {float(noise.abs().quantile(.99)):.4f}, "
                  f"max {float(noise.abs().max()):.4f}", flush=True)
        result[v] = dict(ids=ids, val=val, own=own, rank=rank)
    torch.save(dict(tag=tag, toks=toks, result=result), os.path.join(WORK, "ref.pt"))


def krow(names):
    from .krow_emulate import engine
    import host_work
    import krow_host as kh
    S = [r for r in saved() if r["at"] is not None and (not names or r["id"] in names)]
    eng = engine([8])
    raw, rescore = [], kh.rescore
    kh.rescore = lambda lg, *a: (raw.append(lg.clone()), rescore(lg, *a))[1]
    for r in S:
        a, ids = r["at"], r["prompt"] + r["base"][:r["at"]]
        eng.reset()
        t0 = time.time()
        lg = eng.feed(ids)
        h, screen = eng.hidden[-1:], raw[-1]
        best, val, _ = exact(h, torch.zeros(1, dtype=torch.long))
        pair = [r["base"][a], r["ours"][a]]
        own = [float(exact(h, torch.tensor([t]))[2][0]) for t in pair]
        rank = [int((screen > screen[t]).sum()) + 1 for t in [int(best[0, 0]), *pair]]
        got = torch.topk(lg, 2)
        print(f"{r['set']} {r['id']} token {a}, {len(ids)} positions, {time.time() - t0:.0f} s: "
              f"exact best over all rows {int(best[0, 0])} {float(val[0, 0]):.4f}, "
              f"second {int(best[0, 1])} {float(val[0, 1]):.4f}; engine code gives {got.indices.tolist()} margin "
              f"{float(got.values[0] - got.values[1]):.4f}, NPU run gave {pair[1]} margin {r['ours_margins'][a]}; "
              f"baseline token {pair[0]} {own[0]:.4f}, ours {pair[1]} {own[1]:.4f}; screen rank of the exact best, baseline's, ours: {rank}; "
              f"64 candidates hold all three: {set([int(best[0, 0]), *pair]) <= set(host_work.top_ids(screen, 64).tolist())}", flush=True)
        os.makedirs(WORK, exist_ok=True)
        torch.save(dict(h=h, screen=screen), os.path.join(WORK, f"krow-{r['set']}-{r['id']}.pt"))


if __name__ == "__main__":
    m.setup(2)
    if sys.argv[1] == "ref":
        ref()
    else:
        krow(sys.argv[2:])
