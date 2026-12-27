"""Run target and heads once over known token streams and store, for every possible draft position, what each head
would guess. policies.py then replays any drafting policy from these tables in seconds.

  python -m ngpu.eval.collect ref          the 15 saved engine answers (results/bench-baseline-*.json)
  python -m ngpu.eval.collect int4|full    cache/draft-eval/streams-*.json from generate.py
  options: --head-int4 (heads rounded to int4 too)  --probe (try other readings of the head designs first)
Writes cache/draft-eval/table-<name>[-hint4].pt
"""
import argparse
import json
import os
import time

import torch

from . import model as m
from .verify_target import refs


def kept(drafts, tokens, anchors):
    """accepted prefix length at every anchor, and the tokens that follow it in the stream"""
    T, K = len(tokens), drafts.shape[1]
    idx = anchors[:, None] + 1 + torch.arange(K)
    ok = (idx < T) & (drafts == tokens[idx.clamp_max(T - 1)])
    return ok.long().cumprod(1).sum(1)


def feats(o, layers):
    return torch.cat([o[f"h{i}"].float() for i in layers], -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name", choices=["ref", "int4", "full"])
    ap.add_argument("--head-int4", action="store_true")
    ap.add_argument("--probe", action="store_true")
    a = ap.parse_args()
    m.setup()
    if a.name == "ref":
        S = [dict(set=s, id=i, prompt=p, answer=t) for s, i, p, t, _ in refs()]
    else:
        with open(os.path.join(m.WORK, f"streams-{a.name}.json")) as f:
            S = json.load(f)
    full = [r["prompt"] + r["answer"] for r in S]
    cap = (1, 2, 3, 7, 8, 9, 13, 14, 15) if a.probe else (2, 8, 13, 14)
    hid = os.path.join(m.WORK, f"hidden-{a.name}.pt")
    if os.path.exists(hid) and not a.probe:
        O = torch.load(hid, weights_only=True)
    else:
        O = m.target_streams(full, capture=cap, int4=a.name != "full")
        if not a.probe:
            torch.save(O, hid)
    n = miss = 0
    for r, o in zip(S, O):
        P = len(r["prompt"])
        r["top8"] = o["top"][P - 1:-1]
        miss += int((r["top8"][:, 0] != torch.tensor(r["answer"])).sum())
        n += len(r["answer"])
    print(f"{a.name}: {len(S)} streams, {n} answer tokens, emulated target disagrees at {miss}", flush=True)

    for name, cls in (("dspark", m.Dspark), ("eagle3", m.Eagle3)):
        head = cls(a.head_int4)
        t0 = time.time()
        variants = [((2, 8, 14) if name == "dspark" else (2, 8, 13), False)]
        if a.probe:
            variants += [((1, 7, 13), False), ((3, 9, 15), False), ((2, 8, 13), False), ((2, 8, 14), False)]
            if name == "dspark":
                variants += [((2, 8, 14), True)]
        for lay, causal in variants:
            tot = cnt = 0
            for r, o, s in zip(S, O, full):
                tk, P = torch.tensor(s), len(r["prompt"])
                anchors = torch.arange(P, len(s) - 1)  # the first answer token comes from the prompt pass
                if len(anchors) == 0:
                    continue
                kw = dict(causal=causal) if name == "dspark" else {}
                res = head.draft(tk, feats(o, lay), anchors, **kw)
                k = kept(res[0], tk, anchors)
                tot += int(k.sum())
                cnt += len(k)
                if not a.probe:
                    r[name] = res
            print(f"{name} features {lay}{' causal block' if causal else ''}: mean accepted over all positions "
                  f"{tot / cnt:.3f}  ({time.time() - t0:.0f} s)", flush=True)
        del head
    if not a.probe:
        torch.save(S, os.path.join(m.WORK, f"table-{a.name}{'-hint4' if a.head_int4 else ''}.pt"))


if __name__ == "__main__":
    main()
