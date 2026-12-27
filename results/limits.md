# Limits of the NPU (Task 3)

Measured 2026-12-26 on this laptop (Phoenix / XDNA1), probes at commit `a0bec2c`, NPU power mode Default. Values marked
**derived** or **estimate** are computed from measurements, not measured. Raw data: `results/probe-*.json`, console
output: `results/console/probe-*.log`.

## Headline values

| Name | Value | Source |
|---|---|---|
| `mac_tput`, int16 x int4 -> int8 (our engine's inner loop), one core | **46.27 GMAC/s** | `probe-mac.json`, format `w4` |
| int16 x int8, one core | 33.12 GMAC/s | format `w8` |
| `read_gbs`, 4 columns, engine path (8 streams) | **34.25 GB/s** | `c4s8` |
| `read_gbs`, 5 columns | not measured | `c5s6w5` is excluded (`kernels/README.md`) |
| One-token decode, NPU time, median | **21.7 ms** | decode `base`, first pass |

- MAC: all sums matched numpy exactly. One repeat of `w4` is 8192 MACs in 177.036 ns. MAC/cycle is **not measured** (the
  core clock is not known). Each instruction computes two rows and plain decoding uses one, so its useful rate is half,
  23.1 GMAC/s per core (**derived**).

## Read speed

| Configuration | Streams | GB/s total | per stream | fixed cost per call, ms |
|---|---|---|---|---|
| `c4s8` through the memory tiles (engine's path) | 8 | 34.25 | 4.28 | 0.085 |
| `c4s8d` straight into the cores | 8 | 31.87 | 3.98 | 0.040 |
| `c4s1` | 1 | 7.09 | 7.09 | 0.123 |
| `c5s6w4` (normal 4-column partition) | 6 | 32.69 | 5.45 | 0.173 |

Rates are the slope of time against bytes; every record matched. Upstream reports 25-27 GB/s. The `weight_gbs` of the
decode probe is not read bandwidth and is not used here.

## Decode variants

NPU ms per token (start to completion), median of 56 timed tokens (minimum in brackets).

| Variant | First pass | Repeat (machine under more load) |
|---|---|---|
| `base` | 21.675 (21.372) | 27.282 (26.366) |
| `nomath` | 20.293 (19.844) | 26.422 (25.483) |
| `mac2` | 20.381 (19.862) | 25.943 (25.294) |
| `tile2` | 20.348 (19.817) | 25.469 (23.636) |

- **`tile2` and `mac2` are bit-identical to `base`** (logits of all 64 positions, in both passes).
- Doubling the arithmetic (`tile2`: the work of four rows, without their transfers) did not make decode slower.
- What the arithmetic itself costs is **not resolved**. `base - nomath` is 1.38 ms (0.86 ms in the repeat), but `mac2` and
  `tile2` do more arithmetic than `base` and were also faster than it, so that difference is not the arithmetic. `base`
  ran first in both passes; whether run order or other load causes it is not known.
- Most of the time is there without any weight arithmetic (`nomath`): transfers and the other phases.
- Step time including host work, first pass: `base` 26.9 ms (prefetch off, so longer than in normal use).

## Pass time for 1, 3 and 7 extra guesses

**These measurements cannot answer it.** No pass with more than one token was run, so whether an 8-row verify pass takes
about 40 ms or less (`results/draft-eval.md`) is still open. Extra rows also move activations and add attention, norm and
LM head work, none of which was measured.

What can be said, all **derived or estimate**:

- One token reads 640 MB of weights (measured transfer size). At 34.25 GB/s that is 18.7 ms (**derived**), close to the
  20.3 ms of `nomath`. Weights are read once per pass, whatever the number of rows.
- Weight arithmetic alone, **estimate**: 2 MACs per weight byte and row, 16 cores each at the 46.27 GMAC/s measured on
  one: about 3.5 ms for 2 rows (1 guess), 6.9 ms for 4 rows (3 guesses), 13.8 ms for 8 rows (7 guesses). It assumes all
  cores are busy all the time and ignores per-row data movement, so it is a lower bound on compute, not a pass time.
- So weight compute does not by itself rule out 40 ms for 8 rows. The `pass_ms[k]` measurement of Task 4 has to decide.

## Run record

| Step | Result |
|---|---|
| `xrt-smi validate` (health check after the fault) | passed: latency 83.0 us, throughput 27062 op/s |
| `probe_mac.py --smoke` | exit 0, `SMOKE OK`, 0.208 ms, data exact |
| `probe_mac.py` | exit 0 |
| `probe_read.py` (`c4s8`, `c4s8d`, `c4s1`) | exit 0 |
| `probe_read.py --configs c5s6w4` | exit 0 |
| `probe_decode.py`, first pass (16:56:19 to 16:58:31) | exit 0 |
| `probe_decode.py`, repeat attempt 1 (16:58:54) | exit 3, RAM guard (2.49 GB free) while compiling `tile2`; no NPU run |
| `probe_decode.py`, repeat attempt 2 (17:03:45 to 17:06:52) | exit 0 |

**Other load.** No `cargo` or `rustc` was seen during any probe (process list sampled while each timed probe ran). CPU load
just before: 4-9 % for the first pass of each probe, 25 % before the repeat. Two `llama-server` processes started at
16:59:53, after the first pass had ended, and were gone before the repeat that completed; other applications were running
during it. All first-pass numbers are single runs of each probe.

**Power mode.** Default, read by each probe before running and by `xrt-smi examine -r platform`. We did not change it.
`xrt-smi validate` reports Performance mode during its own test; it read Default again afterwards.

## The earlier fault

The first `probe_mac.py` run (16:48, before these) timed out with exit 4; output in
`results/console/probe-mac-fault.log`. The kernel read the core's timer with `read_tm`, which stalls the core because its
processor bus is off after a reset. Fixed in `f8ca657`; the runs above confirm the MAC probe now completes.
