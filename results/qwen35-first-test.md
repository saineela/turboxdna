# Qwen3.5-4B (Q4_K_M): first test on the NPU, 2026-12-27

**This is a kernel test, not the model talking.** There is no Qwen NPU engine yet. What ran is one kernel, the Q4_K matrix pass with
2560 inputs, in the matrix sizes of this model. The weights were random with the format's extremes, not the model's own.

**Taken under load:** another session was running GPU benchmarks (CPU load 34, 34 and 59 % and 4.9 to 5.0 GB free before the three
NPU commands). Timings may be slower than on a quiet machine. NPU power mode: Default.

## Safety review of the probe, before the first run

| Check | Result |
|---|---|
| Transfers pending per channel | at most 2 (limit 4) |
| Words sent and received per lane | equal to what the core loops take and give, all 12 designs |
| Program memory, k = 8 | 6,240 of 16,384 bytes |
| Stack, k = 8 | deepest call path 1,344 of 2,048 bytes |
| Data memory, k = 8 | buffers and stack do not overlap, all inside 64 KB |
| Core register accesses | none |
| Compiler warning "descriptor reused without completion guarantee" | read as harmless: the last output of a group is made only after the cores took all its input |
| `--smoke` | one run, no retry |
| Changed | the probe now takes the project's NPU lock before it opens the NPU |

## Measured

Compile, emulation, smoke k = 1, smoke k = 8 and the full run all ended with exit code 0. No NPU fault. Every output of each first run
matched numpy within the rounding tolerance, all 20 repeats were bit-identical, and rows did not depend on k.

Median ms of 20 runs (min - max), and weight read rate:

| Part | k = 1 | k = 2 | k = 4 | k = 8 |
|---|---|---|---|---|
| gate, 6.1 MB | 0.337 (0.297-0.398), 17.97 GB/s | 0.336 (0.316-0.425), 18.02 | 0.342 (0.308-0.494), 17.72 | 0.455 (0.397-0.577), 13.33 |
| layer, 33.3 MB | 1.197 (1.133-1.337), 27.86 GB/s | 1.231 (1.168-1.393), 27.08 | 1.341 (1.233-1.402), 24.85 | 1.468 (1.439-1.582), 22.71 |
| deep, 533.5 MB | 16.665 (16.012-17.547), 32.01 GB/s | 16.637 (16.026-17.355), 32.07 | 16.650 (15.958-17.761), 32.04 | 20.044 (19.991-20.126), 26.62 |

Up to 4 rows cost the same as one; 8 rows cost 20 % more (deep).

## Estimated whole-model speed [estimate, not measured]

Assumes all 2760 MB per token (docs/superpowers/research/qwen35.md) stream at the rate measured here. Only the Q4_K part with 2560
inputs was tested; the Q5_K and Q6_K kernels and the wider matrices do not exist yet and may be slower.

| Case | ms per pass | tok/s |
|---|---|---|
| Matrices only, one long NPU run (32.01 GB/s) | 86 | 11.6, an upper limit at this rate |
| The same plus 5 to 10 ms assumed for GDN state and host | 91-96 | **10.4-11.0** |
| Matrices only, at the rate of `layer` calls (27.86 GB/s) | 99 | 10.1 |
| k = 8 pass, matrices only (26.62 GB/s) | 104 | 9.6 passes/s; tok/s depends on accepted drafts, not measured for Qwen |

## CPU reference: skipped

`engine/qwen35/ref.py` was not run. It needed 5 GB free. At the one moment there was enough (5.3 GB) the command had a quoting mistake and
stopped before loading the model; after that, about 6 minutes of checks never found 5 GB again (3.0 GB at the last one). So there is no
output text and no CPU tok/s yet. When RAM is free:

    scripts\py.cmd engine\qwen35\ref.py --chat "Name three colours." --tokens 12 --threads 4
