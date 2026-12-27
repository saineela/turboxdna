"""Host work of the k-row engine per pass, measured on the CPU with a stand-in for the NPU (results/host.md). No NPU use.

  scripts\\py.cmd -m ngpu.eval.krow_host_bench replay [SET]     whole answers, first version's settings against the new ones (below)
  scripts\\py.cmd -m ngpu.eval.krow_host_bench [THREADS ..]    torch threads to try; default: torch's own number, then 1

The real program streams, embeddings, LM head rows and screen logits of real positions; the stand-in's run() only sleeps 20 ms, so that
the work after it starts with a sleeping core and a cooled cache as behind a real run. Not in it: the buffer syncs and XRT calls.
"""
import os
import sys

os.environ.setdefault("KMP_BLOCKTIME", "0")  # as ngpu.bench

import time  # noqa: E402
import zlib  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from . import lmhead_2bit as lm2  # noqa: E402
from . import model as m  # noqa: E402

sys.path[:0] = [os.path.join(m.ROOT, "engine")]
import krow_design as kd  # noqa: E402
import krow_engine as ke  # noqa: E402
import krow_host as kh  # noqa: E402

now = time.perf_counter


class FakeNpu:
    """krow_engine.Npu's interface; a run leaves the hidden states and screen logits of real positions in ACT"""

    def __init__(self, L, H, blocks, nap):
        self.L, self.H, self.blocks, self.nap = L, H, blocks, nap
        self.host = [np.zeros(4 * n if i == 3 else 4, np.uint8) for i, n in enumerate(L.words())]
        self.insts = np.zeros(1 << 20, np.uint8)
        self.n, self.slept = 0, 0.0

    def to_device(self, *a):
        pass

    from_device = to_device

    def run(self, k, words, label):
        raw = words.view(np.uint8)
        self.insts[:raw.nbytes] = raw
        L, act = self.L, self.host[3]
        f = act.view(np.uint16)
        s = L.header(2 * L.layers) + 1024
        shares = act.view(np.float32)[s:s + 256].reshape(16, 16)
        shares[:] = 0
        for i in range(k):
            p = (self.n + i) % len(self.H)
            at = 2 * L.act["F"] + i * kd.D
            f[at:at + kd.D] = self.H[p]
            shares[0, i] = 1 - L.eps
            at = L.act["LOG"] + i * L.vocab
            act.view(np.float32)[at:at + self.blocks.shape[1]] = self.blocks[p]  # the padding rows stay 0
        self.n += k
        t0 = now()
        if self.nap:
            time.sleep(self.nap)
        self.t_done = now()
        self.slept += self.t_done - t0
        return self.nap


def screen(H):
    """raw 2-bit screen logits of the hidden states H, in the buffer's block order"""
    x, parts = lm2.int16_act(H), []
    for _, q, s in lm2.lm_parts():
        parts.append((4 * lm2.top2(q) * s.repeat_interleave(128, 1)) @ x.T)
    lg = torch.cat(parts).T.contiguous().numpy()
    return lg.reshape(len(H), -1, 4, 16)[:, :, [0, 2, 1, 3]].reshape(len(H), -1)


def make(nap, positions=64):
    f, spec, _, PL = ke.make_plan(ke.MODEL, 4096)
    L = kd.Layout.of_plan(PL)
    _, streams = ke.prepare(L, (1, 8))
    emb, _ = ke.ge.rows_map(f, spec.global_names()["embed"])
    saved = torch.load(os.path.join(m.ROOT, "cache", "lmhead-2bit", "hidden-final-ref.pt"), weights_only=True)
    H = saved[5]["h"][200:200 + positions]
    assert len(H) == positions
    npu = FakeNpu(L, H.view(torch.int16).numpy().view(np.uint16), screen(H.float()), nap)
    rope = np.zeros((4096, 128), np.uint16)
    return kh.RowEngine(L, streams, npu, emb, np.zeros((2 * L.layers + 1, kd.D), np.uint16), rope, emb, True, spec.V, 64), npu


def pick(lg):
    assert torch.isfinite(lg).all()
    return int(lg.argmax())


def main():
    default = torch.get_num_threads()
    m.setup(2)
    eng, npu = make(0.02)
    for threads in [int(a) for a in sys.argv[1:]] or [default, 1]:
        torch.set_num_threads(threads)
        nap = npu.nap
        eng.nfed = 4000
        rng = np.random.default_rng(0)
        print(f"-- {threads} torch threads; run() sleeps {nap * 1e3:.0f} ms; median ms", flush=True)
        for k, read in ((1, 1), (8, 1), (8, 4), (8, 8)):
            before, after = [], []
            for i in range(60):
                toks, t = rng.integers(0, 128000, k).tolist(), 500 + i
                eng.nfed = 4000
                t0 = now()
                rows = [eng.step(toks[0], t)] if k == 1 else eng.step_verify_k(toks[0], toks[1:], t)
                for j in range(read):
                    pick(rows[j])
                t1 = now()
                after.append(t1 - npu.t_done)
                before.append(t1 - t0)
            print(f"k={k}, {read} rows read: after the run {1e3 * np.median(after):.3f}, before it, with the stand-in's own copies "
                  f"{1e3 * (np.median(np.array(before) - np.array(after)) - nap):.3f}", flush=True)
        t0 = 600
        parts = {
            "stream k=1": lambda i: eng.streams[1].get(t0 + i), "stream k=8": lambda i: eng.streams[8].get(t0 + i),
            "stream k=8, only made": lambda i: eng.streams[8].make(t0 + i),
            "write k=1": lambda i: eng._write([5], t0, 1), "write k=8": lambda i: eng._write(list(range(8)), t0, 8),
        }
        for name, fn in parts.items():
            ts = []
            for i in range(60):
                time.sleep(nap)
                a = now()
                fn(i)
                ts.append(now() - a)
            print(f"  {name}: {1e3 * np.median(ts):.3f}", flush=True)


# ---- whole answers ----
OLD = dict(rows="all", threads=None, pick="torch", streams="make")
CONFIGS, last = {"old": OLD}, OLD   # one more change each; "+ streams table" has them all
for name, value in (("threads", 1), ("pick", "numpy"), ("rows", "lazy"), ("streams", "table")):
    last = CONFIGS[f"+ {name} {value}"] = {**last, name: value}
PASS_MS = {1: 19.5, 8: 22.6}  # medians of the NPU runs of edit k = 8, 2026-12-26


class ReplayNpu(FakeNpu):
    """run() leaves what belongs to positions t .. t + k - 1 of one saved answer: the same data whatever the guesses are"""

    def run(self, k, words, label):
        self.n = min(int(self.host[3].view(np.int32)[self.L.act["PAR"]]) - self.first, len(self.H) - k)
        self.nap = PASS_MS[k] / 1e3
        self.runs[k] = self.runs.get(k, 0) + 1
        self.sum = (self.sum * 31 + zlib.crc32(words)) % 2**61
        return super().run(k, words, label)


def replay(set_name):
    """Accept loop, drafts, row engine and streams as in ngpu.bench --verify-k 8; only the NPU runs are replaced, by sleeps of their
    length and by the hidden states the f32 reference has for the answers (cache/mismatch, ngpu.eval.mismatch ref) with their 2-bit
    screen logits. Tokens, streams and the logits that were read must not depend on the settings"""
    from ngpu.draft import LookupK, spec_generate_k
    from .mismatch import WORK, saved
    import host_work
    default = torch.get_num_threads()
    torch.set_grad_enabled(False)
    d = torch.load(os.path.join(WORK, "hidden.pt"), weights_only=True)
    base = [0]
    for x in d["streams"]:
        base.append(base[-1] + len(x))
    eng, _ = make(0.02)
    t0 = now()
    made = {k: kh.Streams(s.L, k, s.make) for k, s in eng.streams.items()}
    for k, s in eng.streams.items():
        made[k].base, made[k].free = s.base, s.free
        s.tabulate()
    print(f"streams of all positions made in {now() - t0:.1f} s", flush=True)
    tabulated, total = eng.streams, {name: [0, 0.0, 0.0, {}] for name in CONFIGS}
    for r in (r for r in saved() if r["set"] == set_name):
        P, full = len(r["prompt"]), r["prompt"] + r["ours"]
        i = d["streams"].index(full)
        H = d["h"]["f32"][base[i] + P:base[i + 1]].bfloat16()
        blocks = screen(H.float())
        got = {}
        for name, timed in [(c, False) for c in CONFIGS] + [(c, True) for c in reversed(CONFIGS)]:
            cfg = CONFIGS[name]
            torch.set_num_threads(cfg["threads"] or default)
            npu = ReplayNpu(eng.L, H.view(torch.int16).numpy().view(np.uint16), blocks, 0.02)
            npu.first, npu.runs, npu.sum = P, {}, 0
            npu.host[3] = eng.npu.host[3]
            eng.npu, eng.nfed, eng.rows = npu, P, cfg["rows"]
            eng.streams = made if cfg["streams"] == "make" else tabulated
            choose, read = host_work._torch_pick if cfg["pick"] == "torch" else host_work.greedy, []
            first = torch.zeros(m.V)
            first[full[P]] = 1

            def pick(lg):
                read.append(zlib.crc32(lg.numpy()))
                return choose(lg)
            t0 = now()
            toks = spec_generate_k(eng.step, eng.step_verify_k, first, P, len(r["ours"]), choose if timed else pick,
                                   LookupK(r["prompt"], 4, 2), 8, tmax=4096)
            dt = now() - t0
            res = (toks, npu.runs, npu.sum, None if timed else read)
            assert got.setdefault(timed, res) == res and got[False][:3] == res[:3], f"{r['id']}: {name} differs"
            if not timed:
                continue
            n = total[name]
            n[0] += len(toks) - 1
            n[1] += dt
            n[2] += npu.slept
            for k, c in npu.runs.items():
                n[3][k] = n[3].get(k, 0) + c
        print(f"{r['id']}: {len(toks)} tokens, runs {npu.runs}: tokens, streams and all logits read are identical", flush=True)
    for name, (n, dt, slept, runs) in total.items():
        c = sum(runs.values())
        print(f"{name}: {n} tokens {c} runs {runs}, {1e3 * (dt - slept) / c:.2f} ms host work per run, "
              f"{n / dt:.2f} tok/s at these run times", flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["replay"]:
        replay((sys.argv[2:] or ["edit"])[0])
        sys.exit()
    main()
