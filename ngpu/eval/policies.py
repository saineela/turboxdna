"""Replay drafting policies over the tables of collect.py. Exact for a given token stream, because greedy acceptance
depends only on tokens.   python -m ngpu.eval.policies [table names, default: ref int4]

A policy returns its guesses and the milliseconds its head needed.

tokens/pass = answer tokens after the first / verify passes (the target's own token included; the first answer token
comes from the prompt pass). Speeds use pass = BASE + row cost x guesses checked,
plus the head's time when it runs.
"""
import os
import random
import sys

import numpy as np
import torch

from . import model as m

BASE = 29.7                                        # ms, plain step of results/baseline.md
COSTS = (1.0, 2.0, 3.7)                            # ms per extra row; 3.7 is the worst value seen for row 2
BUILT = (0, 1, 3, 7)                               # pass sizes compiled for the NPU
DS_RUN, EA_STEP, EA_FIX = 9.0, 3.0, 0.5             # assumed CPU ms with int4 kernels, from head_cost.py: one DSpark
#   block; one EAGLE-3 step; feeding the accepted rows into the EAGLE-3 cache


def match(h, most=16):
    """longest suffix of h that occurred before, latest occurrence: (length, index after it)"""
    L = len(h)
    c = np.flatnonzero(h[:L - 1] == h[L - 1])
    if not len(c):
        return 0, 0
    n = 1
    while n < most:
        d = c[c >= n]
        d = d[h[d - n] == h[L - 1 - n]]
        if not len(d):
            break
        c, n = d, n + 1
    return n, int(c[-1]) + 1


def copy(h, at, k):
    """k tokens from position at on, reading on into the copy itself"""
    out = []
    for i in range(k):
        out.append(int(h[at + i]) if at + i < len(h) else out[at + i - len(h)])
    return out


class Stream:
    def __init__(self, r):
        self.set, self.id = r["set"], r["id"]
        self.P, self.ans = len(r["prompt"]), len(r["answer"])
        self.t = np.array(r["prompt"] + r["answer"])
        self.r = r
        self.n = self.ans - 2 if self.ans >= 2 else 0       # anchors P .. P + ans - 2 minus the last
        self.look, self.ext = {}, {}
        self.head = {}
        for h in ("dspark", "eagle3"):
            if h in r:
                x = [z.numpy() for z in r[h]]
                self.head[h] = dict(tok=x[0], conf=x[1], p=x[2] if h == "dspark" else x[1], ru=x[-1])

    def lookup(self, a):
        """(match length, 15 guesses)"""
        if a not in self.look:
            h = self.t[:a + 1]
            n, at = match(h)
            self.look[a] = (n, copy(h, at, 15) if n else [])
        return self.look[a]

    def extend(self, a, d, k, least):
        """d continued by lookup on history + d, to k guesses"""
        key = (a, tuple(d), k, least)
        if key not in self.ext:
            h = np.append(self.t[:a + 1], d).astype(self.t.dtype)
            n, at = match(h)
            self.ext[key] = d + copy(h, at, k - len(d)) if n >= least else d
        return self.ext[key]


def run(s, policy):
    """policy(stream, anchor) -> (guesses, head ms). Returns (tokens, passes, head ms, {guesses checked: passes})"""
    a, end = s.P, s.P + s.ans - 1
    passes = hr = 0
    rows = {}
    while a < end:
        room = end - a - 1                                  # the last token of a pass is always the target's own
        d, used = policy(s, a) if room > 0 else ([], 0)
        d = d[:room]
        j = 0
        while j < len(d) and d[j] == s.t[a + 1 + j]:
            j += 1
        a += j + 1
        passes += 1
        hr += used
        rows[len(d)] = rows.get(len(d), 0) + 1
    return s.ans - 1, passes, hr, rows


# ---- policies ----
def plain(s, a):
    return [], 0


def ngram(k, lo=2, hi=4):
    """the engine's present rule (n-gram lo:hi)"""
    def f(s, a):
        n, g = s.lookup(a)
        return (g[:k] if n >= lo else []), 0
    return f


def longest(k):
    return lambda s, a: (s.lookup(a)[1][:k], 0)


def ms(name, k):
    return DS_RUN if name == "dspark" else EA_FIX + EA_STEP * k


def head(name, k):
    return lambda s, a: (s.head[name]["tok"][a - s.P][:k].tolist(), ms(name, k))


def hybrid(name, k, least=3, kh=None):
    """lookup if at least `least` tokens match, else the head with kh guesses"""
    def f(s, a):
        n, g = s.lookup(a)
        return (g[:k], 0) if n >= least else (s.head[name]["tok"][a - s.P][:kh or k].tolist(), ms(name, kh or k))
    return f


def referee(name, k, sure=8, least=2, bar=0.0):
    """a match of `sure` tokens is followed at once; for a shorter one (`least` or more) the head's first guess decides:
    lookup if they agree or the head gives its guess less than `bar`, else the head"""
    def f(s, a):
        n, g = s.lookup(a)
        if n >= sure:
            return g[:k], 0
        i, h = a - s.P, s.head[name]
        if n >= least and (g[0] == h["tok"][i][0] or h["p"][i][0] < bar):
            return g[:k], ms(name, 1)
        return h["tok"][i][:k].tolist(), ms(name, k)
    return f


def extended(name, k, keep=3, ext=4, least=3):
    """hybrid, but the head makes only `keep` guesses; lookup continues them when `ext` or more tokens then match"""
    def f(s, a):
        n, g = s.lookup(a)
        if n >= least:
            return g[:k], 0
        return s.extend(a, s.head[name]["tok"][a - s.P][:keep].tolist(), k, ext), ms(name, keep)
    return f


def adaptive(name, cost, sure=8, least=2, bar=0.0, built=BUILT, base=BASE, goal=80.0):
    """referee, with the head's draft length chosen per pass from its own certainty (DSpark's confidence output,
    EAGLE-3's probabilities): the length with the most (expected tokens - time x goal speed). EAGLE-3 also stops
    drafting once another step is not worth its time"""
    top = max(built)

    def f(s, a):
        n, g = s.lookup(a)
        if n >= sure:
            return g[:top], 0
        i, h = a - s.P, s.head[name]
        if n >= least and (g[0] == h["tok"][i][0] or h["p"][i][0] < bar):
            return g[:top], ms(name, 1)
        e, c, made = [0.0], 1.0, 0
        for x in h["conf"][i][:top]:
            if name == "eagle3" and c * 0.8 * 1000 / goal < EA_STEP:
                break
            c *= float(x)
            made += 1
            e.append(e[-1] + c)
        k = max((k for k in built if k <= made), key=lambda k: e[k] - cost * k * goal / 1000)
        return h["tok"][i][:k].tolist(), ms(name, made)
    return f


def tree(s, name, k, least=3):
    """tokens/pass of the hybrid with a two-branch tree: k nodes, the most probable of the head's chain tokens and
    their runners-up (leaves only; probability of a runner-up taken as (1 - p) / 2)"""
    a, end, passes = s.P, s.P + s.ans - 1, 0
    while a < end:
        n, g = s.lookup(a)
        passes += 1
        if n >= least:
            j = 0
            while j < k and a + 1 + j < end and g[j] == s.t[a + 1 + j]:
                j += 1
        else:
            i, h = a - s.P, s.head[name]
            if i >= len(h["tok"]):
                a += 1
                continue
            cand, c = [], 1.0
            for d in range(min(8, h["tok"].shape[1])):
                p = float(h["p"][i][d])
                cand += [(c * p, d, 0), (c * (1 - p) / 2, d, 1)]
                c *= p
            sel = {(d, b) for _, d, b in sorted(cand, key=lambda x: (-x[0], x[1]))[:k]}
            j = 0
            while (j, 0) in sel and a + 1 + j < end and h["tok"][i][j] == s.t[a + 1 + j]:
                j += 1
            if (j, 1) in sel and a + 1 + j < end and h["ru"][i][j] == s.t[a + 1 + j]:
                j += 1
        a += j + 1
    return s.ans - 1, passes, 0, {k: passes}


def recycling(k):
    """Token Recycling as a chain: lookup from 2 tokens on, else follow the last seen best successor of each token
    (the engine already has every checked row's best tokens; only rows on the accepted path are used here)"""
    def f(s, a):
        n, g = s.lookup(a)
        if n >= 2:
            return g[:k], 0
        d, x = [], int(s.t[a])
        for _ in range(k):
            p = np.flatnonzero(s.t[s.P:a] == x)
            if not len(p):
                break
            x = int(s.r["top8"][p[-1] + 1, 0])
            d.append(x)
        return d, 0
    return f


# ---- totals ----
def totals(S, policy, runner=None):
    out = [runner(s) if runner else run(s, policy) for s in S]
    rows = {}
    for o in out:
        for k, v in o[3].items():
            rows[k] = rows.get(k, 0) + v
    return sum(o[0] for o in out), sum(o[1] for o in out), sum(o[2] for o in out), rows, out


def speed(tot, cost, base=BASE):
    """tok/s; a pass costs the smallest built size that holds its guesses"""
    t, _, hr, rows, _ = tot
    ms = hr + sum(n * (base + cost * min(b for b in BUILT + (15,) if b >= k)) for k, n in rows.items())
    return 1000 * t / ms


def spread(out, n=2000):
    """90 % interval of tokens/pass when the prompts are redrawn"""
    rnd = random.Random(0)
    v = []
    for _ in range(n):
        x = [rnd.choice(out) for _ in out]
        v.append(sum(o[0] for o in x) / sum(o[1] for o in x))
    v.sort()
    return v[n // 20], v[-n // 20]


def table(groups, pol, trees=True):
    sets = list(groups)
    print("| method | K | " + " | ".join(f"{x}: tokens/pass (90 % range), tok/s" for x in sets) + " |")
    print("|---" * (2 + len(sets)) + "|")
    for name, k, p in pol:
        c = []
        for x in sets:
            t = [totals(groups[x], p(q) if name.startswith("adaptive") else p) for q in COSTS]
            lo, hi = spread(t[1][4])
            c.append(f"{t[1][0] / t[1][1]:.2f} ({lo:.2f}-{hi:.2f}), " + "/".join(f"{speed(u, q):.0f}" for u, q in zip(t, COSTS)))
        print(f"| {name} | {k} | " + " | ".join(c) + " |")
    if trees:
        for h in ("dspark", "eagle3"):
            for k in (3, 7):
                c = [totals(groups[x], None, lambda s: tree(s, h, k)) for x in sets]
                print(f"| lookup 3+, else {h}, two-branch tree | {k} | " + " | ".join(f"{t[0] / t[1]:.2f}" for t in c) + " |")


def main():
    names = sys.argv[1:] or ["ref", "int4"]
    for nm in names:
        S = [Stream(r) for r in torch.load(os.path.join(m.WORK, f"table-{nm}.pt"), weights_only=True)]
        sets = list(dict.fromkeys(s.set for s in S))
        groups = {x: [s for s in S if s.set == x and s.ans > 1] for x in sets}
        print(f"\n## {nm}: " + ", ".join(f"{x} {len(g)} prompts / {sum(s.ans - 1 for s in g)} tokens" for x, g in groups.items()))
        print(f"tok/s for {'/'.join(map(str, COSTS))} ms per guess row; plain pass {BASE} ms, DSpark {DS_RUN} ms a run, EAGLE-3 {EA_FIX} + {EA_STEP} ms a step\n")
        pol = [("no guesses", 0, plain)]
        for k in (1, 3, 7):
            pol += [("lookup, today's rule (2+ match)", k, ngram(k)), ("lookup, longest match 1+", k, longest(k)),
                    ("lookup + recycled successors", k, recycling(k))]
            for h in ("dspark", "eagle3"):
                pol += [(h, k, head(h, k)), (f"lookup 3+, else {h}", k, hybrid(h, k)),
                        (f"{h} referees lookup", k, referee(h, k))]
                if k == 7:
                    pol += [(f"lookup 3+, else {h} 3 guesses", k, hybrid(h, k, kh=3)),
                            (f"lookup 3+, else {h} 3 guesses continued by lookup", k, extended(h, k))]
        for h in ("dspark", "eagle3"):
            pol += [(f"adaptive {h}, sizes 0/1/3/7", "0-7", lambda q, h=h: adaptive(h, q)),
                    (f"adaptive {h}, sizes 0/1/3", "0-3", lambda q, h=h: adaptive(h, q, built=(0, 1, 3)))]
        table(groups, pol)


if __name__ == "__main__":
    main()
