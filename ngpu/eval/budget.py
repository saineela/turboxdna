"""Predicted tok/s for stated pass times, whatever makes up a pass.   python -m ngpu.eval.budget [tables]
A pass time is that of the K-row verify pass with host work, without drafting; head time is added when a head runs."""
import os
import sys

import torch

from . import model as m
from . import policies as p

PASS = (25, 30, 35, 40, 45, 50)


def main():
    for nm in sys.argv[1:] or ["ref", "int4"]:
        S = [p.Stream(r) for r in torch.load(os.path.join(m.WORK, f"table-{nm}.pt"), weights_only=True)]
        print(f"\n### {nm}\n\n| set | method | K | tokens/pass | head ms/pass | pass ms allowed for 80 tok/s | tok/s at a pass of "
              + " / ".join(map(str, PASS)) + " ms |\n|---|---|---|---|---|---|---|")
        for x in dict.fromkeys(s.set for s in S):
            G = [s for s in S if s.set == x and s.ans > 1]
            for name, k, f in (("lookup alone (2+)", 7, p.ngram(7)), ("lookup 3+, else DSpark", 7, p.hybrid("dspark", 7)),
                               ("lookup 3+, else EAGLE-3", 3, p.hybrid("eagle3", 3)),
                               ("lookup 3+, else EAGLE-3 x 3 + lookup", 7, p.extended("eagle3", 7))):
                t, n, h, _, _ = p.totals(G, f)
                print(f"| {x} | {name} | {k} | {t / n:.2f} | {h / n:.1f} | {12.5 * t / n - h / n:.0f} | "
                      + " / ".join(f"{1000 * t / (n * q + h):.0f}" for q in PASS) + " |")


if __name__ == "__main__":
    main()
