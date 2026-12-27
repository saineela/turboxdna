"""Can the heads live without a new hidden-state drain? The engine already sends the FINAL hidden state to the host.
Least squares maps what the host would have to each head's fused input fc(h2, h8, h13/14), fitted on the extra int4
streams, tested on the 15 reference streams.   python -m ngpu.eval.features   (after collect ref and collect int4)
  python -m ngpu.eval.features h_final h13   two-fold test on all 83 streams, tables for policies.py"""
import os
import sys

import torch

from . import model as m
from .collect import feats, kept
from .policies import Stream, head, hybrid, totals


def main():
    m.setup()
    load = lambda n: (torch.load(os.path.join(m.WORK, f"hidden-{n}.pt"), weights_only=True),
                      torch.load(os.path.join(m.WORK, f"table-{n}.pt"), weights_only=True))
    (Ot, St), (Oe, Se) = load("int4"), load("ref")
    for name, cls, lay in (("dspark", m.Dspark, (2, 8, 14)), ("eagle3", m.Eagle3, (2, 8, 13))):
        h = cls()
        last = f"h{lay[-1]}"
        for have in (("h_final",), (last,), ("h2", last), ("h8", last)):
            def X(o, r):
                e = h.embed(torch.tensor(r["prompt"] + r["answer"]))
                return torch.cat([o[x].float() for x in have] + [e * 20, torch.ones(len(e), 1)], 1)
            n = m.D * (len(have) + 1) + 1
            A, B = torch.zeros(n, n), torch.zeros(n, m.D)
            rows = 0
            for o, r in zip(Ot, St):
                x, y = X(o, r)[1:], h.fuse(feats(o, lay))[1:]   # position 0 (begin of text) is an outlier
                A += x.T @ x
                B += x.T @ y
                rows += len(x)
            A += torch.eye(n) * A.diagonal().mean() * 1e-3
            W = torch.linalg.solve(A, B)
            err = var = 0.0
            for o, r in zip(Oe, Se):
                y = h.fuse(feats(o, lay))
                g = X(o, r) @ W
                g[0] = y[0]
                err += (g - y)[1:].pow(2).sum().item()
                var += (y[1:] - y[1:].mean(0)).pow(2).sum().item()
                tk, P = torch.tensor(r["prompt"] + r["answer"]), len(r["prompt"])
                r["save"] = r[name]
                r[name] = h.draft(tk, g, torch.arange(P, len(tk) - 1))
            S = [Stream(r) for r in Se]
            line = []
            for x in ("chat", "edit", "repeat"):
                G = [s for s in S if s.set == x]
                line.append(x + " " + ", ".join(f"K{k} {(lambda t: t[0] / t[1])(totals(G, p(name, k))):.2f}{tag}"
                                                for p, tag in ((head, ""), (hybrid, " with lookup")) for k in (3, 7)))
            print(f"{name} from {' + '.join(have)} + embedding ({rows} rows, unexplained {err / var:.2f}): " + "; ".join(line), flush=True)
            for r in Se:
                r[name] = r.pop("save")


def crossfit(have):
    """EAGLE-3 fed from `have` + embedding on all 83 streams, each group predicted by a map that never saw it: the
    extra prompts in two halves, the reference prompts by the map of all extra prompts. Writes
    table-<ref|int4>-from-<have>.pt for policies.py. The map replaces fc: 4096 x 2048 instead of 6144 x 2048."""
    m.setup()
    h, n = m.Eagle3(), 2 * m.D + 1
    X = lambda o, r: torch.cat([o[have].float(), h.embed(torch.tensor(r["prompt"] + r["answer"])) * 20,
                                torch.ones(len(o[have]), 1)], 1)
    data = {x: (torch.load(os.path.join(m.WORK, f"hidden-{x}.pt"), weights_only=True),
                torch.load(os.path.join(m.WORK, f"table-{x}.pt"), weights_only=True)) for x in ("int4", "ref")}
    AB = [[torch.zeros(n, n), torch.zeros(n, m.D)] for _ in range(2)]
    for i, (o, r) in enumerate(zip(*data["int4"])):
        x = X(o, r)[1:]
        AB[i % 2][0] += x.T @ x
        AB[i % 2][1] += x.T @ h.fuse(feats(o, (2, 8, 13)))[1:]

    def solve(A, B):
        return torch.linalg.solve(A + torch.eye(n) * A.diagonal().mean() * 1e-3, B)
    maps = [solve(*AB[1]), solve(*AB[0]), solve(AB[0][0] + AB[1][0], AB[0][1] + AB[1][1])]
    for x, (O, S) in data.items():
        for i, (o, r) in enumerate(zip(O, S)):
            g = X(o, r) @ maps[2 if x == "ref" else i % 2]
            g[0] = h.fuse(feats(o, (2, 8, 13))[:1])[0]  # begin of text: a constant
            tk, P = torch.tensor(r["prompt"] + r["answer"]), len(r["prompt"])
            if len(tk) - 1 > P:
                r["eagle3"] = h.draft(tk, g, torch.arange(P, len(tk) - 1))
        torch.save(S, os.path.join(m.WORK, f"table-{x}-from-{have}.pt"))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for x in sys.argv[1:]:
            crossfit(x)
    else:
        main()
