# Probes E and D on the NPU, 2026-12-26

`kernels/probe_att.py` (E) and `kernels/probe_lm2.py` (D), power mode Default, code unchanged. Every step exited 0 and
every output passed its check against numpy. Values are measured unless marked derived or estimated. Times are medians of
20 repeats of one NPU run, start to completion. Logs: `results/console/ed-*.log`.

## E: attention, for random scores

All times are **for random scores**. Rising scores, which take the longer path in the kernel more often, were not run
(review I2; up to about 50 % more compute if every block took it, estimated).

One pass computes k token rows. ms, at 500 / 508 cached positions:

| k | one layer | 16 layers (`full`) | `full` per row (derived, position 500) |
|---|---|---|---|
| 1 | 0.198 / 0.201 | 1.440 / 1.385 | 1.44 |
| 2 | 0.208 / 0.229 | 1.732 / 1.764 | 0.87 |
| 4 | 0.290 / 0.303 | 2.633 / 2.642 | 0.66 |
| 8 | 0.393 / 0.393 | 4.410 / 4.469 | 0.55 |

- Rows were bit for bit the same for every k, in `layer` and `full`.
- Smallest share of outputs equal to numpy's rounding: `layer` 0.9951, `full` 0.9839.
- `full` reads 19.5 MB (20.5 MB for k = 8 at position 508).
- This is attention alone, without the matrices around it (review M6).

## D: 2-bit LM head, k = 8

LM head alone (one run of each, same process sequence, not alternated):

| Part | Weights | ms, median (min) | GB/s |
|---|---|---|---|
| `lm` (2-bit) | 69.7 MB | 3.100 (2.714) | 22.5 |
| `lm4` (int4) | 135.2 MB | 5.380 (4.969) | 25.13 |

`lm` is 2.28 ms faster than `lm4` (derived).

Whole pass, run in the order krow, lm2, krow, lm2 (review I1):

| Pair | krow `full` (int4 LM head) | lm2 `full` (2-bit LM head) | difference (derived) |
|---|---|---|---|
| a | 26.652 | 24.165 | 2.487 |
| b | 26.682 | 24.015 | 2.667 |

Mean difference 2.58 ms, 9.7 % of the krow pass (derived). The lm2 `full` run before these (step 7) gave 24.153 ms.
The differences between repeats of the same program (0.03 ms krow, 0.15 ms lm2) are far smaller than the gain.

Result files: `probe-krow-full-k8-ed-a.json`, `-ed-b.json`, `probe-lm2-full-k8-ed-a.json`, `-ed-b.json`,
`probe-lm2-full-k8-step7.json`. `probe-krow-full-k8.json` was restored to the gate's measurement
(copy: `probe-krow-full-k8-gate.json`). `probe-lm2-full-k8.json` holds pair b.

## Conditions

CPU load before each step, one reading each: compile 25 and 36 %; steps 1-3: 24, 26, 29 %; step 4: 24 (layer),
24 % (full); steps 5-7: 23, 22, 23 %; alternated runs: 31, 32, 26, 27 %. Free RAM 6.27 to 6.38 GB. No cargo or rustc.
No hardware context on the NPU before any step.

Step 4 was run as `--parts layer` and then `--parts full`, to keep each command under the tool's time limit. The NPU runs
are the same as for the single command.

## Odd

- In every lm2 result the first timed repeat is far slower than the rest: `full` 179 to 184 ms against about 24, `lm` 27
  against 3, `lm4` 38 against 5. krow `full` shows a maximum of 179 to 180 ms too. It follows the numpy check, during
  which the NPU is idle; an idle wake-up cost is the likely cause (estimated, not tested). Medians are hardly affected.
  `probe_att.py` discards that repeat and shows no such outlier at this size.
- krow `full` k = 8 gave 26.65 to 26.68 ms here and 28.68 ms in the gate's run at 18:14 the same day, same program.
  Compare D only within the alternated runs.
