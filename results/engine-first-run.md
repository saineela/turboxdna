# k-row engine: first run on the NPU

Measured 2026-12-26 (21:16 to 21:26) on branch `npu-llm-v1`, code unchanged. Laptop as in `baseline.md`, NPU power mode
Default. One run of each command. Logs: `results/console/engine-*.log`, per-run NPU logs `logs/krow-20261226-21*.log`.

**Outcome: no NPU fault, speculative (k=8) and plain (k=1) tokens of this engine are identical on all 15 prompts, but the
k=1 tokens differ from the upstream baseline on 5 of 15 prompts (`ngpu.check` exit 1). The `NPU_WAIT=poll` runs were
therefore not made.**

## Steps

| Step | Command | Exit | Result |
|---|---|---|---|
| 1 | `krow_engine.py --compile-only` | 0 | static check ok for 1 and 8 rows, at most 4 transfers queued, 512 KB of instructions |
| 2 | `--smoke` | 0 | one run of 8 rows, 51.195 ms, data correct |
| 3 | `--smoke --sizes 1` | 0 | one run of 1 row, 23.321 ms, data correct |
| 4 | `--check` | 0 | passes at positions 0 to 64 bit for bit the single steps; wrong guesses ok; 64 speculative tokens equal plain |
| 5 | `--time` | 0 | below |
| 6 | `ngpu.bench --engine ours --verify-k 1` and `8`, edit, repeat, chat | 0 (all six) | below |
| 7 | `ngpu.check`, k=8 against k=1 | 0, 0, 0 | 5/5, 5/5, 5/5 identical |
| 7 | `ngpu.check`, k=1 against baseline | edit **1**, repeat 0, chat **1** | 3/5, 5/5, 2/5 identical |

The edit k=1 against baseline check was the first non-zero exit; it came after all benchmarks had run. The repeat and
chat comparisons were run after it: they only read saved result files.

## Pass time (500 cached positions, median of 20, `results/krow-pass.json`)

| k | NPU pass_ms | With host work | Range of pass_ms |
|---|---|---|---|
| 1 | 19.314 | 20.866 | 19.17 to 20.16 |
| 8 | 23.241 | 28.405 | 23.05 to 24.11 |

k = 2 and 4 were not run.

## Decode speed (tokens/s, prompt excluded)

| Set | Ours k=1 | Ours k=8 | Baseline plain | Baseline spec (2-token) | 80 tok/s |
|---|---|---|---|---|---|
| edit | 39.71 | 79.71 | 35.50 | 51.36 | **not reached** (0.29 short) |
| repeat | 40.73 | 206.37 | 28.50 | 55.92 | **reached** |
| chat | 41.57 | 44.31 | 33.95 | 33.57 | not reached (not a target set) |

edit k=8 per prompt: hints 71.67, rename 73.75, validate 123.77, comments 56.87, fix 96.92.
repeat k=8 per prompt: 185.33 to 223.77.

The baseline figures are from a much busier machine (CPU 34 to 82 % busy, ours 6 to 15 %), so part of the difference
to the baseline is load, not the engine. On edit and chat the tokens also differ from the baseline's on some prompts.

## Speculation at k=8

| Set | Plain passes | Verify passes | Accepted drafts | Accepted per verify pass | Tokens per pass | Decode ms per pass |
|---|---|---|---|---|---|---|
| edit | 455 | 310 | 942 | 3.04 | 2.231 | 27.99 |
| repeat | 5 | 79 | 504 | 6.38 | 6.976 | 33.81 |
| chat | 552 | 57 | 26 | 0.46 | 1.043 | 23.53 |

## Mismatches against the baseline (k=1; k=8 gives the same tokens)

| Set | Prompt | First differing token | Baseline top-1 minus top-2 there | Ours k=1 margin there |
|---|---|---|---|---|
| edit | hints (lengths 179 / 176) | 30 | 0.0179 | 0.0678 |
| edit | rename (365 / 384) | 17 | **0.1321** | 0.0259 |
| chat | bread | 36 | 0.0117 | 0.0411 |
| chat | tides | 0 | 0.0258 | 0.0492 |
| chat | trip | 18 | 0.0459 | 0.0915 |

The two engines picked different best tokens where each had a small margin. The baseline's own 2-token step also
diverged from its plain decoding at margins of 0.004 to 0.044, with logit differences up to 0.58 (`baseline.md`), so
differences of rounding can explain this. **It is not proven:** the 2-bit LM-head screen leaving out the right token
(review finding M4) would look the same, both k values use the screen, and the saved results cannot tell the two apart.
Comparing full int4 logits with the screen's candidates at these five positions would.

## Prompt speed, power, load, memory

| Run | Prompt tok/s | APU W (samples) | CPU busy | Lowest free RAM |
|---|---|---|---|---|
| edit k=1 / k=8 | 48.8 / 344.0 | 20.39 (75) / 24.11 (37) | 14.6 / 8.1 % | 6.16 / 5.99 GB |
| repeat k=1 / k=8 | 49.1 / 348.2 | 18.91 (22) / 21.0 (**2**) | 6.2 / 7.2 % | 6.09 / 6.06 GB |
| chat k=1 / k=8 | 49.1 / 338.4 | 19.08 (24) / 18.88 (24) | 6.4 / 6.1 % | 6.41 / 6.34 GB |

Baseline prompt speed: chat 217.2, edit 480.5, repeat 326.0 tok/s.

## Odd or worth noting

- With `--verify-k 1` only the 1-row program is loaded, so the prompt goes one token per pass (about 49 tok/s). At k=8
  it goes 8 per pass, 338 to 348 tok/s, which on edit is below the baseline's 480.5.
- The first run of the 8-row program took 51 ms; the median later is 23 ms.
- Every benchmark repeated its own tokens in its second pass.
- repeat k=8 decodes for under 3 s, so its power figure (2 samples) means little.
- Another program's `llama-server` (about 1 GB) was running throughout; it was left alone. No cargo or rustc.

## Not done

`NPU_WAIT=poll` runs of edit k=8 and repeat k=8.
