# Qwen2.5-0.5B int4: rounding quality, not a bug (CPU only, 2026-12-27)

**The NPU result is what int4 rounding gives.** The weights were read back from the packed cache file, put into Transformers' own
model and run on the CPU, with the top 64 logits rescored as the engine does:

| Qwen2.5-0.5B, 64 sky-prompt positions, against float | argmax | cosine mean / worst | KL mean / max |
|---|---|---|---|
| int4 rtn_v1, NPU | 44/64 | 0.858 / 0.358 | 0.885 / 10.35 |
| int4 rtn_v1, CPU | 43/64 | 0.858 / 0.358 | 0.909 / 10.18 |
| int8, NPU | 59/64 | 0.998 / 0.946 | 0.013 / 0.43 |
| int8, CPU emulation | 60/64 | 0.999 / 0.985 | 0.009 / 0.17 |

Packing: the decoded layer matrices equal a separate rounding of the checkpoint exactly, the q/k/v biases are exact, and everything
in the padding (896 to 1024 channels, 14 to 16 heads) is zero. The LM head was decoded and used, not compared separately.

## Recipes, and Llama the same way

Text: the first 1,000 tokens of the English part of `engine/qual_text.txt` (not calibration text). "Loss" is the rise in mean
negative log-likelihood over float.

| model | weights | argmax, text | KL, text | loss, text | argmax, sky prompt | KL, sky prompt |
|---|---|---|---|---|---|---|
| Qwen2.5-0.5B | int8 | 970/1000 | 0.002 | 0.00 | 60/64 | 0.009 |
| | int4 rtn_v1 | 681/1000 | 0.375 | 0.34 | 43/64 | 0.909 |
| | int4 awq_v1 | 720/1000 | 0.240 | 0.24 | 39/64 | 0.700 |
| | int4 gptq_v1 | 782/1000 | 0.147 | 0.12 | 44/64 | 0.696 |
| Llama 3.2 1B | int8 | 980/1000 | 0.002 | 0.00 | 64/70 | 0.006 |
| | int4 rtn_v1 | 705/1000 | 0.269 | 0.23 | 53/70 | 1.065 |

Llama's int4 loses a similar amount, somewhat less on the text. So plain rounding (rtn_v1) is the weak point for both models.

## Rule in `ngpu.models`

A model whose int4 weights would be under 0.5 GB runs with int8 on `rows2` or `plain`. That covers Qwen2.5-0.5B: 45 instead of 71 tok/s.
The 0.5 GB limit is a judgement between two measured models (0.30 and 0.64 GB). Llama keeps int4: its k-row engine has int4 programs only.

Where int4 is used, `gptq_v1` is the recipe to try first: same size and format, and the engine prefers it when it is in the cache.
`engine\pack_w4.py --model NAME --recipe gptq` took 4 minutes for Qwen on 2 threads. It was not packed or measured for Llama, and it would
change Llama's tokens, so the v1 comparisons would need new references. Nothing was added to the project's packed cache.

Not run: Qwen's int8 weights through `ngpu.bench` or `ngpu.chat` on the NPU. The prompt GEMM still needs its static check.
