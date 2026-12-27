# GO / NO-GO for 80 tokens/s (Task 4)

**Status: open, no verdict.** The whole pass (`full`) was timed on 2026-12-26, but `ngpu/gate.py` refuses a verdict: the
one-row pass is slower than the whole one-token decode measured in the same session. **The gate fix is still under
review**, so the table it prints below is not a GO or a NO-GO. See "Whole pass, measured".

## Accepted tokens per pass

A pass of k rows checks k - 1 guesses. Prompt lookup alone, simulated on the saved reference answers (`python -m ngpu.sim`):

| Set | k = 2 | k = 4 | k = 8 |
|---|---|---|---|
| chat | 1.04 | 1.05 | 1.06 |
| edit | 1.47 | 1.89 | 2.23 |
| repeat | 1.95 | 3.69 | 6.98 |

`results/draft-eval.md` has slightly higher lookup values (edit 2.26 at k = 8) because it matches up to 16 tokens; here
the longest match is 4, as in upstream's class.

The gate uses the recommended drafter from `results/draft-eval.md` (lookup of 3+ tokens, else EAGLE-3 guesses; at k = 8
three guesses continued by lookup), **fed from the final hidden state only**, the one state the probe returns. (Three hidden
states would give 3.94 on edit, but those outputs are neither built nor priced.) Drafting times assume an int4 CPU kernel
that does not exist yet.

| Set | k = 2 | k = 4 | k = 8 | drafting ms per pass, k = 2 / 4 / 8 |
|---|---|---|---|---|
| chat | 1.71 | 1.88 | 1.90 (1.80-2.03) | 3.5 / 9.2 / 9.3 |
| edit | 1.82 | 2.88 | 3.66 (3.09-4.49) | 1.2 / 4.8 / 6.1 |
| repeat | 1.99 | 3.93 | 7.61 (7.51-7.71) | 0.1 / 0.3 / 0.6 |

k = 2 is the three-state value, so slightly too good (no final-state value exists). The ranges are **derived**: the 90 %
ranges for three states, scaled.

## What the probe measures

`kernels/probe_krow.py`, two sizes per k: `layer` (one layer) and `full` (16 layers and the LM head in one NPU run). `full`
reads 637 MB once per pass, as much as the real model, so nothing has to be scaled from one layer; `layer` is the cross-check.

In it: the four int4 matrices of a layer in their real shapes and lanes, SiLU, quantizing the activations, every
matrix's output written to RAM and read back as the next one's input, all k rows, f32 logits of all k rows, the final
hidden state of every row in a host buffer.

| k | `layer`, ms: median (min-max) | `full` = matrices[k], ms | `layer` x 20.3, ms (derived) |
|---|---|---|---|
| 1 | 1.410 (1.248-1.576) | 27.765 (27.343-28.207) | 28.6 |
| 2 | 1.450 (1.213-1.641) | 27.512 (27.129-56.341) | 29.4 |
| 4 | 1.407 (1.250-1.701) | 27.996 (27.165-50.193) | 28.6 |
| 8 | 1.506 (1.380-20.839) | 28.677 (27.365-177.979) | 30.6 |

Last column: `layer` x (16 + 135.2 / 31.4), by weight bytes. It counts the fixed cost of a call (0.04 to 0.17 ms,
`results/limits.md`) about 20 times instead of once, 0.8 to 3.3 ms in all, so it should come out above `full`.

### What the one-layer numbers show, and what they do not

They show:

- The k-row matrix kernels work on the NPU: outputs match numpy, 20 repeats are bit-identical, rows do not depend on k.
- **Extra rows cost little in the matrices.** k = 8 took 0.10 ms (7 %) longer than k = 1 for one layer. k = 1, 2 and 4 do not
  differ beyond the spread of the runs (k = 4 came out fastest).
- The weights arrived at 21 to 22 GB/s, fixed call cost included, not at the 34.25 GB/s peak.

They do not show:

- **The time of a whole pass** (measured later, below). The last column is an extrapolation, without the LM head. One
  `full` run exists: the k = 8 smoke run took 31.4 ms (`results/console/probe-krow-smoke-k8-full.log`), but it is a single
  first run, which the timing excludes; the one-layer first run was 2.3 times its later median.
- Attention, norms, KV cache, the residual through RAM, or any host work: none of it is in the probe.
- Why k = 1 scales to 28.6 ms, more than today's whole one-token decode (21.7 ms). Even without the repeated call cost at
  least 25 ms remain. Fixed cost, a different data path (every result goes through RAM) or the machine's load could each
  explain it; this was not investigated.
- 80 tokens/s, either way. If `full` came out like the last column, k = 8 would give about 64 on edit (42 to 78): NO-GO.

## Whole pass, measured

2026-12-26, one session, 18:11 to 18:16, power mode Default, 20 runs per k after one first run, data correct, rows
identical for every k. Logs: `results/console/*-r2.log`.

| k | `full`, ms: median | min | max | weights (636.9 MB) over the median, GB/s | readback, ms |
|---|---|---|---|---|---|
| 1 | 27.765 | 27.343 | 28.207 | 22.94 | 0.148 |
| 2 | 27.512 | 27.129 | 56.341 | 23.15 | 0.215 |
| 4 | 27.996 | 27.165 | 50.193 | 22.75 | 0.262 |
| 8 | 28.677 | 27.365 | 177.979 | 22.21 | 0.533 |

In the same session:

| Measurement | Result | Earlier |
|---|---|---|
| Pure read, `c4s8`, before the pass | 29.31 GB/s | 34.25 |
| Pure read, `c4s8`, after the pass | 30.46 GB/s | |
| One-token decode, `base`: NPU time, median (min-max) | 25.679 ms (24.833-28.749), weights at 24.93 GB/s | 21.675 ms, 29.54 |
| Same, whole step | 30.325 ms | 26.945 |

The logits of `base` are identical to the earlier run.

CPU load just before each step (three samples, %): compile 28/25/25; read before 24/34/24; smoke k = 1, 2, 4, 8
21/24/21, 27/36/13, 45/28/31, 24/25/20; `full` 16/23/11; read after 15/15/19; decode 15/24/41. Free RAM 6.5 GB. No NPU
context of another program before any step, no build running. A program named `freebuff` (two processes, together 1.5
to 2 cores) ran throughout.

- **The machine was not quiet:** the pure read is 11 to 14 % under its earlier figure and the unchanged decode takes 18 %
  longer.
- **The pass is slower than the read rate explains.** `weight-stream.md` expects 646 / R + 1.0 to 1.5 ms for k = 1 and
  676 / R + 1.0 to 1.5 ms for k = 8: with R = 29.3 to 30.5 that is 22.2-23.5 and 23.2-24.6 ms. Measured: 27.8 and 28.7,
  about 4 ms more. The one-row pass is also 2.1 ms slower than the whole decode, which does attention and norms on top.
  So its "load only" explanation is not confirmed; a cause in the probe is not excluded.

### The gate's output

`BASE_NPU_MS` set to 25.679. Exit code 2. **The gate fix is still under review.** The host and rescoring constants are
unchanged (the `improved` host figure still comes from the earlier decode: 26.945 - 21.675; this session gives 4.65 ms).

Speeds are low / middle / high with the improved host work; in brackets the middle with today's.

| k | matrices, ms (measured) | at most, for 80 on edit | pass_ms on edit, improved (today) | chat tok/s | edit tok/s | repeat tok/s | room per row on edit, ms |
|---|---|---|---|---|---|---|---|
| 1 | 27.77 | 5.40 | 34.9 (37.6) | 27 / 29 / 29 (27) | 27 / 29 / 29 (27) | 27 / 29 / 29 (27) | -20.76 |
| 2 | 27.51 | 12.41 | 36.7 (41.3) | 38 / 43 / 44 (38) | 42 / 48 / 50 (43) | 48 / 54 / 54 (48) | -5.95 |
| 4 | 28.00 | 18.05 | 41.1 (49.6) | 31 / 37 / 40 (32) | 49 / 63 / 69 (53) | 79 / 95 / 95 (79) | -0.89 |
| 8 | 28.68 | 18.31 | 50.0 (66.1) | 24 / 32 / 34 (25) | 42 / 65 / 80 (51) | 111 / 150 / 152 (114) | 0.30 |

The room must exceed the independent row cost of 1.6 ms (up to 3.7). Decode minus matrices for one row: -2.09 ms (a check only). With today's int8 drafting kernel, k = 8 gives 60 on edit.

NO VERDICT: the matrices of one row take 27.77 ms, which leaves -2.09 ms of today's whole decode (25.679 ms) for attention and norms; at least 1.6 ms is plausible. Either the machine was slower than when the decode was measured, or the probe's one-row pass is not comparable with it. Measure both in one session (kernels/probe_decode.py, variant base) before deciding.

## Prediction

```
pass_ms[k] = matrices[k] + k * row cost + residual + readback + host + (k - 1) * rescoring
tokens/s   = 1000 * accepted per pass / (pass_ms[k] + drafting ms per pass)
```

`scripts\py.cmd -m ngpu.gate` computes it from the `full` result files and prints low / middle / high. **GO only if one k
reaches 80 on both `edit` and `repeat` in the middle estimate**; the verdict says so when the range crosses 80, and names
what a GO rests on.

| Term | Value | Where it comes from |
|---|---|---|
| matrices[k] | 27.5 to 28.7 ms (see below) | median of 20 runs of `full` |
| row cost: attention, norms, KV reads, per row | 1.6 ms (low estimate: 3.7) | what row 2 costs in today's engine, derived from step times (`docs/superpowers/research/npu-kernels.md` section 2) |
| residual through RAM | 0.63 ms at k = 8, in proportion to k | derived: 1.7 % more traffic, and the same to write it back, at 34.25 GB/s |
| readback of k hidden states | from the `full` files (`layer`: 0.07 to 0.13 ms) | `host_read_ms` of the probe |
| host, one row | 5.27 ms improved / 8.03 today | step minus NPU time, measured (26.945 - 21.675; 29.7 - 21.675) |
| rescoring, per extra row | 0.3 ms improved / 2.2 today | other projects' measurements; not measured here |

**When the gate gives no verdict** (exit code 2):

- A `full` file is missing or invalid: wrong k or part, `data_check` not ok, power mode not Default, fewer than 20 repeats,
  wrong amount of weights, rows that differ between the k values, files more than an hour apart, or a source tag that is not
  the current probe's.
- matrices[1] is above 20.07 ms. That leaves less than 1.6 ms of today's 21.675 ms decode for attention and norms, so the two
  measurements do not fit together. **The one-layer numbers suggest this will happen.** Then measure `probe_decode.py` (`base`)
  in the same session and update `BASE_NPU_MS`; the table is printed in any case.

**What a GO needs** (all with the improved host work; readback as in `layer`). For comparison: reading the weights alone
takes 18.6 ms at the peak rate.

| k | matrices[k] at most, edit: low / middle / high | repeat: middle |
|---|---|---|
| 2 | 7.6 / 12.6 / 13.4 | 15.8 |
| 4 | 7.0 / 18.2 / 21.9 | 35.9 |
| 8 | none / **18.7** / 29.1 | 73.6 |

So a GO needs matrices[8] of at most 18.7 ms, practically the peak read rate for the whole pass. Above 29.1 ms (and above
21.9 at k = 4) the answer is a plain NO-GO; in between it is NO-GO, "not certain". With today's host work no k can reach 80 on edit
(k = 8 would need 2.7 ms).

Weak points:

- **The row cost decides, and it is an estimate.** It counts 8 times: 0.5 ms of error is 4 ms. It also holds row 2's matrix
  work and rescoring, so it may be too high; the middle estimate therefore uses its lower end. An earlier version used
  "decode minus matrices[1]" instead, which made a slow one-row pass improve the prediction.
- The improved host work, the int4 drafting kernel and the k-row attention do not exist yet. With today's int8 drafting
  kernel a pass takes about 5 ms longer on edit.
- Every pass is charged at size k, though some have fewer guesses and could use a smaller program.
- One more hidden state (entering layer 13) would give 3.90 on edit at k = 8 and allow about 3 ms more per pass, before the
  cost of that output. It is not built and not in the gate.

**Verdict: open** (the gate gives none; its fix is under review).

## Design, as far as it matters for Task 6

- **16 working cores, 60,248 of 65,536 bytes each at k = 8.** Not 8 cores with neighbour memory: the residual moves out of the
  cores and the down projection adds its 4 input slices in place, which frees enough room. That keeps twice the arithmetic.
- **int8 x int4 instruction** with int16 activations split in two bytes; the packed weight format is unchanged. Rows are
  handled in pairs by one code path, so a row's result does not depend on k (checked bit for bit offline; the probe checks it
  again on the NPU).
- Kernel code is 6.5 KB (whole core program 7.8 KB) of 16 KB. Attention, norms and residual still have to fit in the rest.
- Read off the compiled code, k = 8 needs about 1,900 cycles per weight object, and one arrives every 1.97 us at 34.25 GB/s.
  The core clock is not known; at 1.5 GHz the cores would be about 65 % busy, near 85 % in gate|up with SiLU.

## What was checked without the NPU

`tests/test_krow_kernel.py` executes the compiled instruction stream on the CPU: transfers from the stream's own
descriptors, the kernel source through a small stand-in for `aie_api`. All outputs match numpy for k = 1, 2, 4, 8 (`layer`)
and k = 1, 8 (`full`), and rows are identical between the k values. It does not test speed, timing, the FIFO hardware or the
compiler's code generation.
