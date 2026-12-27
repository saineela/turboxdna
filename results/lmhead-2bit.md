# LM head as a 2-bit screen (weight-stream.md, step 1)

CPU only, no NPU run. Script: `ngpu/eval/lmhead_2bit.py` (`python -m ngpu.eval.lmhead_2bit`, then `... time`).

## Result

**Plain top 2 bits of the int4 values are enough.** With N = 32 or more, the greedy token was the same as with the current
method (int4 screen, top 64 recomputed from the bf16 rows) at all 2,927 generated positions of the chat, edit and repeat
prompts, and at all 5,599 positions when prompt positions are counted too. **Recommended N = 64**: the same candidate count
as today, so no extra host time, and three times the worst rank seen.

The stream drops from 135.4 to 69.8 MB (65.7 MB, 1.9 ms per pass at 34.25 GB/s [derived]).

## Agreement with the current method, generated positions (2,927: chat 640, edit 1,696, repeat 591)

Positions where the greedy token differs:

| Screen | N = 16 | 32 | 64 | 128 | 256 | Worst rank of the true token (generated / all) |
|---|---|---|---|---|---|---|
| int4, as today (reference) | 0 | 0 | 0 (itself) | 0 | 0 | 3 / 5 |
| top 2 bits, plain | 0 | 0 | 0 | 0 | 0 | 12 / 21 |

Every cell is 100 % agreement, in each of the three sets. Over all 5,599 positions the plain 2-bit screen differed at 2
positions at N = 16 and at none from N = 32. The current method itself never differed from the exact argmax over all bf16
rows, so "differs from current" and "differs from exact" are the same numbers.

Zero in 2,927 means the rate is below about 0.1 % (95 %, if positions were independent, which tokens of one answer are not
quite). It does not mean zero.

**Rank of the true token in the plain 2-bit ranking:** median 1, 99th percentile 3, 99.9th percentile 6, worst 12 generated
and 21 over all positions.

## Other encodings

Tried although the plain one already passes. None changes the recommendation. "Error" is the standard deviation of
(screen logit - exact logit) over the vocabulary. All had 0 differences from N = 32.

| Encoding | Bytes per half panel (int4: 2,112) | Error | Differences at N = 16, all positions | Worst rank (generated / all) |
|---|---|---|---|---|
| int4 (current) | 2,112 | 0.24 | 0 | 3 / 5 |
| top 2 bits, plain (levels -8, -4, 0, 4) | 1,088 | 0.94 | 2 | 12 / 21 |
| top 2 bits, bucket midpoint (+1.5) | 1,088 | 0.92 | 2 | 11 / 21 |
| top 2 bits, scale refit per 128 | 1,088 | 0.85 | 1 | 8 / 29 |
| own 2-bit quantizer from bf16 (levels -3, -1, 1, 3) | 1,088 | 0.75 | 2 | 7 / 22 |
| same, mean row removed first | 1,088 | 0.68 | 1 | 8 / 19 |
| two fitted levels per group, mean removed | 1,152 | 0.67 | 1 | 8 / 18 |
| own quantizer, groups of 64, mean removed | 1,152 | 0.67 | 2 | 7 / 25 |

The plain form needs no new packing idea: it is each int4 value with its two low bits cleared, with the same scales. If a
later model or data set needs more headroom, "mean row removed" lowers the error by about 28 % at no extra bytes (a shift
common to all rows does not change the ranking).

## Host rescoring time

Measured single-threaded numpy (gather N random bf16 rows from RAM, widen to f32, dot with the hidden state, argmax).
**This is not the final kernel**, and the laptop was in use.

| N | 1 row, median ms (p90) | 8 rows, median ms (p90) |
|---|---|---|
| 16 | 0.09 (0.13) | 0.42 (0.69) |
| 32 | 0.15 (0.23) | 0.80 (1.14) |
| **64** | **0.24 (0.38)** | **1.68 (2.18)** |
| 128 | 0.94 (1.30) | 7.89 (11.91) |
| 256 | 2.09 (2.83) | 16.12 (18.14) |

- The engine already rescores 64 rows per token today (`gen_engine.Engine.rescore`), and `gate.md` already counts rescoring
  per extra row (0.3 ms improved). So N = 64 adds nothing new. The 1.68 ms measured here for 8 rows is about 0.2 ms a row.
- N = 32 also had no differences and would save about 0.9 ms per 8-row pass, with less margin (worst rank 21).
- N of 128 or more is too slow this way, and is not needed.

## Method and limits

- Hidden states: the int4 target emulated on the CPU over the 15 saved prompts and answers (`results/bench-baseline-*.json`),
  cached in `cache/lmhead-2bit/`. Its exact argmax equals the engine's saved token at 99.69 % of generated positions.
- int4 LM head codes and scales: read from the engine's packed file in `cache/packed/`. Activations are quantized to int16
  per 128 values as in `gen_kern.cc`. The NPU's rounding while accumulating the screen logits is not emulated.
- One model (Llama 3.2 1B Instruct), 15 prompts, greedy decoding only. With sampling, logits below the top N would be the
  2-bit ones, which are about four times as noisy as today's.
- The 8 rows of a k-row pass are positions like any other here; rows that follow a wrong draft token were not tested.
