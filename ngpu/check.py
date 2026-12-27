"""Correctness check: compare the token ids of bench result files with the plain baseline run of the same set.

  python -m ngpu.check                       every results/bench-*.json without a --model against results/bench-baseline-<set>.json;
                                             every set needs a reference and at least one other run
  python -m ngpu.check FILE.json [...]       only these files
  python -m ngpu.check --ref REF.json FILE.json [...]   against another run of the same set: the k-row engine's speculative runs must
                                             be identical to its plain one (-k1), which may differ from upstream's in near ties
Exit code: 0 all identical, 1 a token mismatch or a run that did not repeat its own tokens, 2 something could not be
compared (missing results, different prompts or token limits) or nothing was compared.
"""
import argparse
import glob
import json
import os
import sys

SETS = ("chat", "edit", "repeat")
RESULTS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


def first_mismatch(ref: list[int], got: list[int]) -> int | None:
    """index of the first differing token (the shorter length if one list is a prefix of the other), else None"""
    for i, (a, b) in enumerate(zip(ref, got)):
        if a != b:
            return i
    return None if len(ref) == len(got) else min(len(ref), len(got))


def _load(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def compare(ref, got):
    """one line per differing prompt; returns (lines, number of differing prompts). ValueError: not comparable"""
    if [p["prompt_ids"] for p in ref["prompts"]] != [p["prompt_ids"] for p in got["prompts"]]:
        raise ValueError("the two runs did not use the same prompt tokens")
    if ref["max_new_tokens"] != got["max_new_tokens"]:
        raise ValueError(f"different token limits: reference {ref['max_new_tokens']}, this run {got['max_new_tokens']}")
    for name, run in (("reference", ref), ("this run", got)):
        if len(run["tokens"]) != len(run["prompts"]):
            raise ValueError(f"{name} has {len(run['tokens'])} token lists for {len(run['prompts'])} prompts")
    lines = []
    for p, a, b in zip(ref["prompts"], ref["tokens"], got["tokens"]):
        i = first_mismatch(a, b)
        if i is None:
            continue
        m = p.get("margins")
        near = f", reference top-1 minus top-2 logit there: {m[i]:.4f}" if m and i < len(m) else ""
        lines.append(f"  {p['id']}: first mismatch at token {i} (reference {a[i] if i < len(a) else 'ended'}, got "
                     f"{b[i] if i < len(b) else 'ended'}; lengths {len(a)} and {len(b)}){near}")
    return lines, len(lines)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*")
    ap.add_argument("--ref")
    args = ap.parse_args(argv)
    if args.ref and not args.files:
        ap.error("--ref needs the files to compare")
    files = args.files or sorted(glob.glob(os.path.join(RESULTS, "bench-*.json")))
    compared, bad, failed, unstable = 0, 0, 0, 0
    checked = set()
    for path in files:
        try:
            got = _load(path)
            if got.get("model") and not args.files:
                continue  # made with ngpu.bench --model: its reference is that model's own k1 run (--ref)
            refpath = args.ref or os.path.join(RESULTS, f"bench-baseline-{got['set']}.json")
            if os.path.abspath(path) == os.path.abspath(refpath):
                continue
            ref = _load(refpath)
            if ref["set"] != got["set"]:
                raise ValueError(f"the reference is for the set {ref['set']}, this run for {got['set']}")
            lines, n = compare(ref, got)
        except (OSError, KeyError, ValueError) as e:
            print(f"{os.path.basename(path)}: CANNOT COMPARE: {e}")
            failed += 1
            continue
        compared += 1
        bad += n
        checked.add(got["set"])
        for name, run in (("candidate " + os.path.basename(path), got), ("reference " + os.path.basename(refpath), ref)):
            if run.get("repeatable") is not True:  # tokens of such a run prove nothing, however they compare
                unstable += 1
                print(f"{name}: NOT REPEATABLE (repeatable is {run.get('repeatable')})")
        print(f"{os.path.basename(path)}: {len(got['tokens']) - n}/{len(got['tokens'])} prompts identical to "
              f"{'the reference' if args.ref else 'the plain baseline'}" + ("" if n == 0 else " -> MISMATCH"))
        for line in lines:
            print(line)
    if not args.files:
        for s in SETS:
            if s not in checked:
                print(f"set {s}: NOT CHECKED (no reference run and another run to compare with it)")
                failed += 1
    print(f"{compared} files compared, {bad} prompts differ, {unstable} not repeatable, {failed} not comparable")
    if bad or unstable:
        return 1
    return 2 if failed or not compared else 0


if __name__ == "__main__":
    sys.exit(main())
