# Why 5 of 15 prompts differ from the upstream baseline at k = 1

CPU only, no NPU run. `scripts\py.cmd -m ngpu.eval.mismatch ref`, then `... mismatch krow`.

**All five are near ties; no error was found.** At each position the two engines' tokens are the two best of the reference, at most 0.078
apart, and both lie in the first 4 places of the 2-bit screen (64 are rescored). Our engine agrees with the f32 reference on 3 of the
5, the baseline on 2. Over all saved tokens both engines are equally good.

## The five positions

Reference: the packed int4 weights in f32 without any rounding between the operations ("f32"), and the same with the values between the
operations rounded to bf16, as on the NPU ("bf16"). Logits over the whole vocabulary with the checkpoint's bf16 LM head rows, so no screen
is involved.

| Prompt, token | Baseline's token | Ours | Exact best, f32 (lead over the other) | Exact best, bf16 (lead) | f32 agrees with | Rank in the 2-bit screen: baseline's, ours |
|---|---|---|---|---|---|---|
| chat bread 36 | 11363 | 4382 | 11363 (0.0014) | 11363 (0.0465) | baseline | 1, 2 |
| chat tides 0 | 791 | 97283 | 97283 (0.0324) | 791 (0.0334) | ours | 1, 3 |
| chat trip 18 | 45152 | 93198 | 93198 (0.0028) | 93198 (0.0299) | ours | 1, 2 |
| edit hints 30 | 18161 | 13831 | 13831 (0.0778) | 13831 (0.0355) | ours | 2, 4 |
| edit rename 17 | 279 | 7482 | 279 (0.0392) | 7482 (0.0098) | baseline | 2, 1 |

(Screen ranks are from the f32 hidden states.) At `tides` and `rename` the reference itself changes its choice when bf16 rounding is
added. The baseline's margin of 0.1321 at `rename` looked large, but the exact lead is 0.039, or 0.010 the other way; an error of about 0.1 is
within the noise of both engines (next table).

## Both engines against the reference, all saved tokens

Every saved token, each engine on its own text. "Margin error": the engine's saved top-1 minus top-2 logit, minus the same in the reference.

| | Baseline | Ours, k = 1 |
|---|---|---|
| Tokens | 2,927 | 2,943 |
| Not the f32 reference's best | 10 (0.34 %) | 9 (0.31 %) |
| Not the bf16 reference's best | 11 | 9 |
| Most the f32 reference prefers its own token by | 0.078 | 0.112 |
| Same, bf16 reference | 0.152 | 0.152 |
| Margin error, f32: mean / standard deviation | -0.015 / 0.072 | -0.003 / 0.066 |
| Margin error, f32: 99 % / largest | 0.23 / 0.64 | 0.22 / 0.43 |

- The two references differ from each other at 15 of 3,871 positions, more often than either engine differs from one of them. 94 positions
  have an f32 lead under 0.15; that is where rounding can decide.
- The saved margin is the best token's lead, so a flip needs an error larger than the lead; both engines' errors (about 0.07 typical, 0.2 at
  1 in 100) are of the size needed at all five positions.

## Suspects

| Suspect | Finding |
|---|---|
| The 2-bit screen leaves out the true token (review M4) | No. Worst rank of the exact best token over all 3,871 positions: 12 (either reference); 64 are rescored |
| Shift and cap of the logits that are not rescored | No: they are capped at the lowest exact logit; both tokens were rescored at all five positions |
| Residual and norm change | No bias visible: our margin errors are no larger than the baseline's |

## The same positions on our engine's own core code

`krow` runs the prompt and the common answer through the k-row engine with its real core code compiled for the CPU (`tests/aie_emu`), then
compares its choice with the exact product of that hidden state with all 128,256 LM head rows.

| Prompt, token | Exact best over all rows (lead) | Core code + screen + rescoring gives | Our NPU run gave (margin) | Raw screen rank: exact best, baseline's, ours |
|---|---|---|---|---|
| chat bread 36 | 11363 (0.0266) | 11363 | 4382 (0.0411) | 1, 1, 2 |
| chat tides 0 | 97283 (0.0579) | 97283 | 97283 (0.0492) | 3, 1, 3 |
| chat trip 18 | 93198 (0.0900) | 93198 | 93198 (0.0915) | 2, 1, 2 |
| edit hints 30 | 13831 (0.0674) | 13831 | 13831 (0.0678) | 4, 2, 4 |
| edit rename 17 | 279 (0.0286) | 279 | 7482 (0.0259) | 2, 2, 1 |

- Screen, shift, cap and rescoring gave the exact best token all five times, and both tokens were among the 64 candidates.
- **The emulated cores do not reproduce the NPU at `bread` and `rename`:** the NPU's margin is 0.068 and 0.055 away from theirs, and the sign
  turns. That difference arises before the LM head. The emulation does not model the rounding of the real accumulator, which is the
  likely cause (not shown). Its size is that of the usual margin error above. At the other three they agree within 0.009.

## Limits

- The reference is an emulation of the arithmetic, not a run of the engines; the final hidden states of the NPU runs were not saved.
- One model, 15 prompts, greedy decoding.
- 10 of our 15 answers are the baseline's texts, so the two columns above share most of their positions.
