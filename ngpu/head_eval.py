"""The EAGLE-3 drafter measured without the NPU: its guesses on saved answers, its time on this CPU, and the real accept loop
replayed with assumed pass times.

  scripts\\py.cmd -m ngpu.head_eval tables [ours base train]   the real head (ngpu/head.py, int4, 1-bit screen) drafts 7 tokens at
                                       every position of the saved answers, fed from the emulated target's final hidden states
                                       -> cache/head-eagle3/chains-<group>.npz   (about 2 min per 3000 positions)
  scripts\\py.cmd -m ngpu.head_eval time [threads ..]          head time per draft on this CPU -> cache/head-eagle3/time.json
  scripts\\py.cmd -m ngpu.head_eval replay [group]             ngpu.draft's loop and drafter over the saved answers with a table
                                       in place of the head and a clock in place of the engine: tokens per pass and predicted tok/s

What is measured: the guesses (so tokens per pass for these token streams are exact) and the head's CPU time. What is assumed: the pass
times (TIMES below) and that the NPU's hidden states are as good for the head as the emulated ones. Every tok/s here is a prediction.
`ours` are the k-row engine's own answers to the 15 benchmark prompts; the map (head_fit) never saw them. `train` are the 68 answers
the map was fitted on, so the head looks better there than it is.
"""
import json
import os
import sys
import time

import numpy as np

from . import head as H
from .draft import HeadDrafter, LookupK, spec_generate_k

DEPTH = 7
SETS = ("edit", "repeat", "chat")
# pass times in ms, with host work: (plain 1-row pass, verify pass of the 8-row program, extra for a 1-row pass after an 8-row
# one, extra for an 8-row pass after a 1-row one)
TIMES = {
    # results/engine-first-run.md, from the benchmark's own decode times: k = 1 runs give 24.1 to 25.2 ms per token, and the
    # edit k = 8 run (455 plain and 310 verify passes in 21.4 s) then leaves 32 ms per verify pass
    "first NPU run (measured, 2026-12-26)": (24.5, 32.0, 0.0, 0.0),
    # results/host.md: run times 19.5 and 22.6 ms, 21.2 and 25.3 ms after the other program; host work 1.5 and 2.8 ms per
    # pass after the host changes, from a replay without the NPU
    "after the host changes (host.md, not measured on the NPU)": (21.0, 25.4, 1.7, 2.7),
}


def load_streams(group):
    import torch
    from . import head_fit as hf
    return [r for r in torch.load(os.path.join(hf.WORK, "hidden.pt"), weights_only=True) if r["group"] == group]


def chains(r, head, depth=DEPTH):
    """the head's draft at every anchor of the answer: (tokens [n, depth], probabilities [n, depth]); anchor i is the answer's
    token i, so row i guesses the answer's tokens i + 1 .."""
    toks, P = r["prompt"] + r["answer"], len(r["prompt"])
    hid = r["h_final"].float().numpy()
    n = len(r["answer"]) - 1
    T, Pr = np.zeros((max(n, 0), depth), np.int32), np.zeros((max(n, 0), depth), np.float32)
    head.reset(toks[:P + 1])
    head.observe(0, hid[:P])
    for i in range(n):
        d, ps = head.draft(depth)
        T[i], Pr[i] = d, ps
        head.push(toks[P + 1 + i])
        head.observe(P + i, hid[P + i:P + i + 1])
    return T, Pr


def tables(groups, log=print):
    head = H.Eagle3Head(log=log)
    for g in groups:
        S, out, t0 = load_streams(g), {}, time.time()
        for j, r in enumerate(S):
            out[f"t{j}"], out[f"p{j}"] = chains(r, head)
        meta = [dict(set=r["set"], id=r["id"], prompt=r["prompt"], answer=r["answer"]) for r in S]
        np.savez(os.path.join(H.WORK, f"chains-{g}.npz"), meta=json.dumps(meta), **out)
        n = sum(len(out[f"t{j}"]) for j in range(len(S)))
        log(f"{g}: {len(S)} answers, {n} positions, {time.time() - t0:.0f} s, kernel {head.k.kind}, screen {head.screen}")


def load_tables(group):
    z = np.load(os.path.join(H.WORK, f"chains-{group}.npz"))
    meta = json.loads(str(z["meta"]))
    for j, r in enumerate(meta):
        r["tok"], r["p"] = z[f"t{j}"], z[f"p{j}"]
    return meta


# ---- the head's time ----
def head_time(threads, n=150, log=print):
    """median ms of draft(1), draft(3) and draft(5) at the positions of one edit answer, and of the first draft (the prompt's rows)"""
    r = next(x for x in load_streams("ours") if x["set"] == "edit")
    toks, P, hid = r["prompt"] + r["answer"], len(r["prompt"]), r["h_final"].float().numpy()
    out = {}
    for th in threads:
        head = H.Eagle3Head(threads=th, log=lambda *a: None)
        head.reset(toks[:P + 1])
        head.observe(0, hid[:P])
        t0 = time.perf_counter()
        head.draft(1)
        first = time.perf_counter() - t0
        ts = {1: [], 3: [], 5: []}
        for a in range(P + 1, min(P + n, len(toks) - 1)):
            head.push(toks[a])
            head.observe(a - 1, hid[a - 1:a])
            for k in ts:
                t0 = time.perf_counter()
                head.draft(k)
                ts[k].append(time.perf_counter() - t0)
        med = {k: 1e3 * sorted(v)[len(v) // 2] for k, v in ts.items()}
        best = {k: 1e3 * min(v) for k, v in ts.items()}
        step = (med[5] - med[1]) / 4
        out[th] = dict(first_ms=round(1e3 * first, 2), prompt_tokens=P, draft1_ms=round(med[1], 3), draft3_ms=round(med[3], 3),
                       draft5_ms=round(med[5], 3), step_ms=round(step, 3), fixed_ms=round(med[1] - step, 3),
                       best_draft3_ms=round(best[3], 3), kernel=head.k.kind, screen=head.screen)
        log(f"{th} threads: {out[th]}")
    return out


# ---- replay ----
class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class TableHead:
    """the head's interface from a table of its drafts; its time goes to the clock: fixed + step x guesses made + row x cache
    rows it had to make since its last draft"""

    def __init__(self, clock, fixed, step, row):
        self.clock, self.cost = clock, (fixed, step, row)
        self.steps = self.calls = 0
        self.seconds = 0.0

    def load(self, r):
        self.r, self.P = r, len(r["prompt"])

    def reset(self, prompt):
        self.toks, self.nh, self.made = list(prompt), 0, 0

    def push(self, tok):
        self.toks.append(tok)

    def observe(self, t, rows):
        assert t == self.nh
        self.nh += len(rows)

    def ready(self):
        return len(self.toks) >= 2 and self.nh >= len(self.toks) - 1

    def draft(self, n, stop=None):
        a = len(self.toks) - 1
        i = a - self.P
        if n < 1 or not 0 <= i < len(self.r["tok"]):
            return [], []
        assert self.toks == (self.r["prompt"] + self.r["answer"])[:a + 1]
        out, ps = [], []
        for j in range(min(n, self.r["tok"].shape[1])):
            out.append(int(self.r["tok"][i][j]))
            ps.append(float(self.r["p"][i][j]))
            if stop is not None and stop(j, ps, out):
                break
        fixed, step, row = self.cost
        dt = (fixed + step * len(out) + row * (a - 1 - self.made)) / 1e3
        self.made = a - 1
        self.clock.t += dt
        self.seconds += dt
        self.steps += len(out)
        self.calls += 1
        return out, ps


class ReplayEngine:
    """says the saved answer; a row after a wrong guess gives -1. Counts passes by rows and advances the clock"""

    def __init__(self, r, clock, times, sizes=(1, 8)):
        self.seq = r["prompt"] + r["answer"] + [-2]
        self.clock, self.times, self.sizes = clock, times, sizes
        self.last, self.passes, self.hidden = None, {}, None

    def _run(self, toks, t):
        size = min(s for s in self.sizes if s >= len(toks))
        t1, t8, to1, to8 = self.times
        ms = (t1 if size == 1 else t8) + (0 if self.last in (None, size) else to1 if size == 1 else to8)
        self.clock.t += ms / 1e3
        self.last = size
        self.passes[len(toks)] = self.passes.get(len(toks), 0) + 1
        self.hidden = [None] * len(toks)
        out, ok = [], True
        for i, x in enumerate(toks):
            ok = ok and x == self.seq[t + i]
            out.append(self.seq[t + i + 1] if ok else -1)
        return out

    def step(self, tok, t):
        return self._run([tok], t)[0]

    def verify_k(self, tok, drafts, t):
        return self._run([tok, *drafts], t)


def replay(S, make, times, k=8, head_cost=(0.3, 2.4, 0.1)):
    """make(head) -> a draft source with start(prompt), or None for LookupK as ngpu.bench uses it. Totals over the streams S"""
    clock = Clock()
    head = TableHead(clock, *head_cost)
    src = make(head)
    tot = dict(tokens=0, passes=0, steps=0, verifies=0, accepted=0, head_calls=0, head_steps=0, seconds=0.0, head_s=0.0)
    for r in S:
        if len(r["answer"]) < 2:
            continue
        head.load(r)
        eng, st = ReplayEngine(r, clock, times), {}
        P = len(r["prompt"])
        if src is None:
            look, hidden = LookupK(r["prompt"], 4, 2), None
        else:
            src.start(r["prompt"])
            src.observe(0, [None] * P)
            look, hidden = src, (lambda: eng.hidden)
        t0, h0 = clock.t, head.seconds
        out = spec_generate_k(eng.step, eng.verify_k, r["answer"][0], P, len(r["answer"]), lambda lg: lg, look, k, stats=st,
                              hidden=hidden)
        assert out == r["answer"]
        tot["tokens"] += len(out) - 1
        tot["seconds"] += clock.t - t0
        tot["head_s"] += head.seconds - h0
        for key in ("steps", "verifies", "accepted"):
            tot[key] += st[key]
    tot["passes"] = tot["steps"] + tot["verifies"]
    tot["head_calls"], tot["head_steps"] = head.calls, head.steps
    tot["tok_s"] = tot["tokens"] / tot["seconds"] if tot["seconds"] else 0.0
    tot["per_pass"] = tot["tokens"] / max(1, tot["passes"])
    return tot


POLICIES = [
    ("lookup, today (2 to 4 tokens)", lambda h: None),
    ("lookup 3+, else head x 3 + lookup, always", lambda h: HeadDrafter(h, adaptive=False, clock=h.clock)),
    ("the same, head only while it pays (default)", lambda h: HeadDrafter(h, clock=h.clock)),
]


def report(group, policies=POLICIES, head_cost=(0.3, 2.4, 0.1), log=print):
    S = load_tables(group)
    sets = [s for s in SETS if any(r["set"] == s for r in S)] or sorted({r["set"] for r in S})
    for name, times in TIMES.items():
        log(f"\n### {group}, pass times: {name}: plain {times[0]} ms, 8 rows {times[1]} ms; head {head_cost[0]} + "
            f"{head_cost[1]} ms a guess + {head_cost[2]} ms a cache row\n")
        log("| drafter | " + " | ".join(f"{s}: tokens/pass, accepted per verify pass, head ms/pass, tok/s" for s in sets) + " |")
        log("|---" * (len(sets) + 1) + "|")
        for pname, make in policies:
            cells = []
            for s in sets:
                t = replay([r for r in S if r["set"] == s], make, times, head_cost=head_cost)
                cells.append(f"{t['per_pass']:.2f}, {t['accepted'] / max(1, t['verifies']):.2f}, "
                             f"{1e3 * t['head_s'] / max(1, t['passes']):.1f}, **{t['tok_s']:.1f}**")
            log(f"| {pname} | " + " | ".join(cells) + " |")


def main(argv=None):
    a = (argv if argv is not None else sys.argv[1:]) or ["replay"]
    log = lambda *x: print(*x, flush=True)
    if a[0] == "tables":
        tables(a[1:] or ["ours"], log)
    elif a[0] == "time":
        out = head_time([int(x) for x in a[1:]] or [1, 2, 3, 4], log=log)
        with open(os.path.join(H.WORK, "time.json"), "w") as f:
            json.dump(out, f, indent=1)
    elif a[0] == "replay":
        cost = (0.3, 2.4, 0.1)
        p = os.path.join(H.WORK, "time.json")
        if os.path.exists(p):
            with open(p) as f:
                t = json.load(f).get(str(H.THREADS))
            if t:
                cost = (t["fixed_ms"], t["step_ms"], 0.1)
        for g in a[1:] or ["ours"]:
            report(g, head_cost=cost, log=log)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
