"""Choose the combination rule's settings on the extra prompts only (the 15 reference prompts stay a test set).
python -m ngpu.eval.tune"""
import os

import torch

from . import model as m
from . import policies as p


def main():
    S = [p.Stream(r) for r in torch.load(os.path.join(m.WORK, "table-int4.pt"), weights_only=True)]
    G = {x: [s for s in S if s.set == x and s.ans > 1] for x in ("edit2", "chat2", "humaneval")}
    for h in ("dspark", "eagle3"):
        for k in (3, 7):
            rows = []
            for least in (2, 3, 4, 5, 6, 8, 12):
                rows.append((f"lookup {least}+ else head", p.hybrid(h, k, least)))
            for sure in (4, 6, 8, 12, 99):
                for least in (1, 2, 3):
                    for bar in (0.0, 0.3, 0.5):
                        rows.append((f"referee sure={sure} least={least} bar={bar}", p.referee(h, k, sure, least, bar)))
            res = []
            for n, f in rows:
                t = [p.totals(g, f) for g in G.values()]
                res.append((p.speed(t[0], 2.0), n, [(f"{u[0] / u[1]:.2f}", round(p.speed(u, 2.0))) for u in t]))
            print(f"\n{h} K {k}: edit2, chat2, humaneval (tokens/pass, tok/s at 2 ms per row)")
            for r in rows[:7]:
                print("  ", *[x[1:] for x in res if x[1] == r[0]])
            for r in sorted(res, reverse=True)[:5]:
                print("  best", r[1:])


if __name__ == "__main__":
    main()
