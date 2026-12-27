"""Our heads' acceptance against the published figures, on the full-precision and the int4 target.
python -m ngpu.eval.verify_heads   (after collect full and collect int4)"""
import os

import torch

from . import model as m
from . import policies as p

PUB = {"humaneval": ("4.57", "84 68 56 46 37 28 22 16"), "chat2": ("2.64", "62 39 24 16 10 6 4 3"),
       "math": ("4.44", "84 68 55 44 34 26 19 13")}


def per_position(s, k=8):
    """share of passes whose first 1, 2, .. k guesses were all kept"""
    n, hit, a, end = 0, [0] * k, s.P, s.P + s.ans - 1
    while a < end - 1:
        d, j = s.head["dspark"]["tok"][a - s.P], 0
        while j < k and a + 1 + j < end and d[j] == s.t[a + 1 + j]:
            hit[j] += 1
            j += 1
        a += j + 1
        n += 1
    return n, hit


def main():
    for nm in ("full", "int4"):
        S = [p.Stream(r) for r in torch.load(os.path.join(m.WORK, f"table-{nm}.pt"), weights_only=True)]
        for x in dict.fromkeys(s.set for s in S):
            G = [s for s in S if s.set == x and s.ans > 2]
            t, e = p.totals(G, p.head("dspark", 8)), p.totals(G, p.head("eagle3", 3))
            pp = [per_position(s) for s in G]
            n = sum(a for a, _ in pp)
            print(f"{nm} target, {x} ({len(G)} prompts): DSpark K 8 {t[0] / t[1]:.2f} tokens/pass, by position % "
                  + " ".join(f"{100 * sum(h[i] for _, h in pp) / n:.0f}" for i in range(8))
                  + (f"  [published {PUB[x][0]}: {PUB[x][1]}]" if x in PUB else "") + f"; EAGLE-3 K 3 {e[0] / e[1]:.2f}"
                  + (" [published 2.76 with tree, MT-Bench]" if x == "chat2" else ""))


if __name__ == "__main__":
    main()
