"""GO / NO-GO for 80 tokens/s: predicted speed from the measured matrix pass (kernels/probe_krow.py --parts full).

  scripts\\py.cmd -m ngpu.gate          reads results/probe-krow-full-k*.json, prints the tables for results/gate.md

  pass_ms[k] = matrices[k] + k * row cost + residual through RAM + readback + host + (k - 1) * rescoring
  tokens/s   = 1000 * accepted per pass / (pass_ms[k] + drafting ms per pass)

matrices[k] and the readback are measured by the probe. The other terms are explained at the constants below. Every speed
is given as low / middle / high. Two cases differ in the host work only: "today" as upstream does it, "improved" with
rescoring in native code, which Task 6 would have to build.

Exit code 0: verdict given. 2: no verdict, because result files are missing, invalid or do not fit together, or because
the one-row pass is implausibly slow.
"""
import hashlib
import json
import math
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET = 80.0
KS = (1, 2, 4, 8)
BASE_NPU_MS = 25.679   # measured: one-token decode, NPU time (probe_decode base, same session as the full pass, results/gate.md)
READ_GBS = 34.25       # measured: results/limits.md
WEIGHT_MB = 636.9      # what the probe's full pass reads
# (high, middle, low speed): NPU time per row beyond the matrices (attention, norms, KV reads), ms. Independent of our
# probe: row 2 costs 1.6 to 3.7 ms in today's engine (research/npu-kernels.md section 2, derived from step times). The
# middle uses the least value, because the figure also holds row 2's matrix work and rescoring. It is deliberately NOT
# "decode minus matrices[1]": there a slower one-row pass would make the prediction better, k times over
ROW_COST = (1.6, 1.6, 3.7)
# the residual does not fit in the cores: 1.7 % more traffic at k = 8, and the same again to write it back (derived, at
# the peak read rate; the write rate is not measured)
RESIDUAL_SHARE = 0.017
# host work of a pass with one row, ms. improved: step minus NPU time of probe_decode (26.945 - 21.675). today: the
# plain step in use (29.7, research/npu-kernels.md section 2) minus the same NPU time
HOST = dict(improved=5.27, today=8.03)
# host work per extra row (exact rescoring of the best logits), ms. improved: as artlite's native code (0.3, claimed
# there, faster CPU). today: upstream's own figure (1.5 to 2.2, measured there)
RESCORE = dict(improved=0.3, today=2.2)


def _range(mid, lo3, mid3, hi3):
    return mid * lo3 / mid3, mid, mid * hi3 / mid3


# ((low, middle, high) accepted tokens per pass, drafting ms per pass), results/draft-eval.md: lookup of 3+ tokens, else
# EAGLE-3 guesses (k = 8: three, continued by lookup), fed from the final hidden state only: the one state the probe
# returns. That file gives 90 % ranges for three hidden states only; they are scaled to the middle values here. It has no
# final-state values for k = 2: those are the three-state ones, so too good. Drafting times assume an int4 CPU kernel
DRAFT = {1: {s: ((1.0, 1.0, 1.0), 0.0) for s in ("chat", "edit", "repeat")},
         2: dict(chat=((1.67, 1.71, 1.75), 3.5), edit=((1.76, 1.82, 1.89), 1.2), repeat=((1.98, 1.99, 1.99), 0.1)),
         4: dict(chat=(_range(1.88, 2.44, 2.56, 2.74), 9.2), edit=(_range(2.88, 2.79, 3.03, 3.34), 4.8),
                 repeat=(_range(3.93, 3.95, 3.96, 3.97), 0.3)),
         8: dict(chat=(_range(1.90, 2.46, 2.59, 2.77), 9.3), edit=(_range(3.66, 3.33, 3.94, 4.83), 6.1),
                 repeat=(_range(7.61, 7.71, 7.81, 7.91), 0.6))}
INT8_DRAFTING = 17.5 / 9.5  # three EAGLE-3 steps with today's int8 kernel (17 to 18 ms) against the assumed int4 one
CONDITIONS = ("an int4 CPU kernel for the EAGLE-3 head (does not exist; its time is assumed)",
              "the drafter fed from the final hidden state through the fitted linear map",
              "attention, norms, KV cache and residual for k rows on the NPU (not built; their cost is an estimate)")
MAX_APART_S = 3600     # the four files must come from one session


def source_tag():
    """hash of the probe's sources, the same for Windows and Unix line ends; the probe stores it in its results"""
    h = hashlib.sha256()
    for name in ("probe_krow.py", "probe_krow.cc"):
        h.update((ROOT / "kernels" / name).read_bytes().replace(b"\r\n", b"\n"))
    return h.hexdigest()[:12]


def residual_ms(k):
    return 2 * RESIDUAL_SHARE * WEIGHT_MB / READ_GBS * k / 8


def pass_ms(matrices, k, cost, host, row, read):
    return matrices + k * cost + residual_ms(k) + read + host + (k - 1) * row


def matrices_limit(k, name, read, case="improved", which=1):
    """the slowest matrix pass that still meets the target; which: 0 low, 1 middle, 2 high estimate"""
    accepted, draft = DRAFT[k][name]
    return 1000 * accepted[which] / TARGET - draft - pass_ms(0.0, k, ROW_COST[2 - which], HOST[case], RESCORE[case], read)


def room_ms(matrices, k, name, read, case="improved"):
    """what one row may cost beyond the matrices for the target to be met exactly (middle estimate)"""
    return (matrices_limit(k, name, read, case) - matrices) / k + ROW_COST[1]


def predict(matrices, reads):
    """{k: {case: {set: (low, middle, high) tokens/s}}}"""
    return {k: {case: {s: tuple(1000 * accepted[i] / (pass_ms(matrices[k], k, ROW_COST[2 - i], HOST[case], RESCORE[case],
                                                              reads[k]) + ms) for i in range(3))
                       for s, (accepted, ms) in DRAFT[k].items()} for case in HOST} for k in matrices}


def verdict(p):
    """The middle estimate decides: one pass size must reach the target on edit and repeat. The text says when the range
    crosses the target, and what a GO rests on"""
    def best(case, i):
        return max(min(v[case]["edit"][i], v[case]["repeat"][i]) for v in p.values())
    case = next((c for c in ("today", "improved") if best(c, 1) >= TARGET), None)
    if case is None:
        high = best("improved", 2)
        return "NO-GO" + (f": not certain, the high estimate reaches {high:.0f} tokens/s" if high >= TARGET else "")
    low = best(case, 0)
    needs = CONDITIONS + (("rescoring in native code, 0.3 ms per extra row (does not exist)",) if case == "improved" else ())
    return (("GO" if case == "today" else "GO only with the improved host work") + ": " +
            (f"not certain, the low estimate is {low:.0f} tokens/s; " if low < TARGET else "") + "it rests on " + "; ".join(needs))


def refusal(matrices):
    """why these times allow no verdict, or None"""
    left = BASE_NPU_MS - matrices[1]
    if left < min(ROW_COST):
        return (f"the matrices of one row take {matrices[1]:.2f} ms, which leaves {left:.2f} ms of today's whole decode "
                f"({BASE_NPU_MS} ms) for attention and norms; at least {min(ROW_COST)} ms is plausible. Either the machine was "
                "slower than when the decode was measured, or the probe's one-row pass is not comparable with it. Measure "
                "both in one session (kernels/probe_decode.py, variant base) before deciding")
    return None


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def load(folder):
    """({k: result}, problems)"""
    res, bad = {}, []
    tag = source_tag()
    for k in KS:
        path = Path(folder) / f"probe-krow-full-k{k}.json"
        if not path.exists():
            bad.append(f"{path.name} is missing: run kernels/probe_krow.py --parts full first")
            continue
        try:
            r = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(r, dict):
                raise ValueError("not an object")
        except ValueError as e:
            bad.append(f"{path.name} cannot be read: {e}")
            continue
        res[k] = r
        for key, want in dict(k=k, part="full", data_check="ok", npu_power_mode="Default", source=tag).items():
            if r.get(key) != want:
                bad.append(f"{path.name}: {key} is {r.get(key)!r}, expected {want!r}" +
                           (" (made by another version of the probe)" if key == "source" else ""))
        for key in ("median_ms", "host_read_ms", "weight_mb"):
            if not _number(r.get(key)):
                bad.append(f"{path.name}: {key} is {r.get(key)!r}, expected a positive number")
        if _number(r.get("weight_mb")) and abs(r["weight_mb"] - WEIGHT_MB) > 0.2:
            bad.append(f"{path.name}: read {r['weight_mb']} MB of weights, a whole pass reads {WEIGHT_MB}")
        if not _number(r.get("repeats")) or r["repeats"] < 20:
            bad.append(f"{path.name}: {r.get('repeats')!r} repeats, at least 20 expected")
    hashes = {k: r.get("row_hashes") for k, r in res.items()}
    for k, h in hashes.items():
        if not isinstance(h, list) or len(h) != k:
            bad.append(f"k = {k}: row_hashes must hold {k} rows")
        elif isinstance(hashes.get(8), list) and h != hashes[8][:k]:
            bad.append(f"k = {k}: rows differ from those of k = 8")
    try:
        times = [datetime.fromisoformat(r["written"]) for r in res.values()]
        if times and (max(times) - min(times)).total_seconds() > MAX_APART_S:
            bad.append(f"the files were written more than {MAX_APART_S // 60} minutes apart: measure all sizes in one session")
    except (KeyError, TypeError, ValueError):
        bad.append("a file has no valid time in `written`")
    return res, bad


def main(folder=ROOT / "results"):
    res, bad = load(folder)
    if bad:
        print("NO VERDICT:\n  " + "\n  ".join(bad))
        return 2
    m, reads = {k: r["median_ms"] for k, r in res.items()}, {k: r["host_read_ms"] for k, r in res.items()}
    p = predict(m, reads)
    print("Speeds are low / middle / high with the improved host work; in brackets the middle with today's.\n")
    print("| k | matrices, ms (measured) | at most, for 80 on edit | pass_ms on edit, improved (today) | chat tok/s | edit tok/s "
          "| repeat tok/s | room per row on edit, ms |")
    print("|---|---|---|---|---|---|---|---|")
    for k in KS:
        ms = [pass_ms(m[k], k, ROW_COST[1], HOST[c], RESCORE[c], reads[k]) for c in ("improved", "today")]
        print(f"| {k} | {m[k]:.2f} | {matrices_limit(k, 'edit', reads[k]):.2f} | {ms[0]:.1f} ({ms[1]:.1f}) | " +
              " | ".join(" / ".join(f"{x:.0f}" for x in p[k]["improved"][s]) + f" ({p[k]['today'][s][1]:.0f})"
                         for s in ("chat", "edit", "repeat")) + f" | {room_ms(m[k], k, 'edit', reads[k]):.2f} |")
    accepted, draft = DRAFT[8]["edit"]
    slow = 1000 * accepted[1] / (pass_ms(m[8], 8, ROW_COST[1], HOST["improved"], RESCORE["improved"], reads[8]) + draft * INT8_DRAFTING)
    print(f"\nThe room must exceed the independent row cost of {ROW_COST[1]} ms (up to {ROW_COST[2]}). Decode minus matrices "
          f"for one row: {BASE_NPU_MS - m[1]:.2f} ms (a check only). With today's int8 drafting kernel, k = 8 gives {slow:.0f} on edit.")
    why = refusal(m)
    print(f"\nNO VERDICT: {why}." if why else f"\nVerdict: {verdict(p)}")
    return 2 if why else 0


if __name__ == "__main__":
    sys.exit(main())
