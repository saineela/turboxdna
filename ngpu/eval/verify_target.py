"""Does the emulated target choose the engine's saved plain-greedy tokens?  python -m ngpu.eval.verify_target"""
import json
import os

import torch

from . import model as m


def refs():
    """[(set, id, prompt ids, answer ids, margins)] of the saved plain runs"""
    out = []
    for s in ("chat", "edit", "repeat"):
        with open(os.path.join(m.ROOT, "results", f"bench-baseline-{s}.json"), encoding="utf-8") as f:
            r = json.load(f)
        out += [(s, p["id"], p["prompt_ids"], t, p["margins"]) for p, t in zip(r["prompts"], r["tokens"])]
    return out


def main():
    m.setup()
    R = refs()
    for int4, bf in ((True, True), (True, False), (False, False)):
        out = m.target_streams([p + t for _, _, p, t, _ in R], capture=(), int4=int4, bf=bf)
        tot = {}
        gaps, dm = [], []
        for (s, i, p, t, mg), o in zip(R, out):
            best = o["top"][len(p) - 1:-1, 0]
            miss = (best != torch.tensor(t)).nonzero()[:, 0].tolist()
            a = tot.setdefault(s, [0, 0])
            a[0] += len(t)
            a[1] += len(miss)
            gaps += [mg[j] for j in miss]
            em = o["margin"][len(p) - 1:-1]
            dm += [abs(float(em[j]) - mg[j]) for j in range(len(t)) if j not in miss]
        d = torch.tensor(dm)
        g = torch.tensor(gaps)
        print(f"int4={int4} bf16 rounding={bf}: " + ", ".join(f"{s} {n - b}/{n}" for s, (n, b) in tot.items())
              + f"; engine margin at the misses: median {g.median() if len(g) else 0:.3f} max {g.max() if len(g) else 0:.3f}"
              f"; margin difference elsewhere: median {d.median():.3f}, 99 % {d.quantile(.99):.3f}")


if __name__ == "__main__":
    main()
