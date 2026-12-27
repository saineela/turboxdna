# Any-model engine, stage 1: first other model (Qwen2.5-0.5B-Instruct), 2026-12-27

**Task 5 is partly finished.** NPU runs made 02:59 to 03:07: Llama 3.2 1B regression, and Qwen2.5-0.5B decode (int4 and int8,
without the prompt GEMM). Not done: anything that uses Qwen's prompt GEMM, which has no static check yet. So no
`ngpu.bench` or `ngpu.chat` run of Qwen, and no tokens per pass for it. An earlier attempt (02:00 to 02:50) made no NPU run: too little free RAM.

## Llama 3.2 1B regression (`ngpu.bench --model`, eagle3, k = 8, power mode Default)

| set | run 1 tok/s | run 2 tok/s | v1 median tok/s | tokens vs k1 |
|---|---|---|---|---|
| edit | 97.33 | 107.79 | 106.51 | 5/5 identical, both runs |
| repeat | 182.33 | 253.62 | 245.48 | 5/5 identical, both runs |

Run 1 (about 02:59 to 03:01, the first after the program compile) was slower; the cause is not known. Another session built and
tested an app from 02:51 to 02:58; no benchmark ran in that time, but treat run 1 as possibly taken under load. Run 2 matches v1.
The result JSON files hold run 2.

## Qwen2.5-0.5B on the NPU (`engine/gen_run.py --no-prefill`, rows2 engine, one row per pass)

Static check of the w8 decode and batch-2 programs first: 0 problems, at most 4 transfers pending.

| weights | argmax equal to CPU reference | logit cosine mean / worst | KL mean / max | decode tok/s (64 steps) |
|---|---|---|---|---|
| int4 (RTN) | 44/64 | 0.858 / 0.358 | 0.885 / 10.34 | 71.47 |
| int8 (RTN) | 59/64 | 0.998 / 0.946 | 0.013 / 0.43 | 45.35 |

The reference is float, so some difference is expected. int8 is close. int4 is far off because of plain 4-bit rounding, not a
fault: a CPU run of the same packed weights gives the same scores (`int4-quality.md`). `ngpu.models` now picks int8 for this model.

## Done

| Step | Result |
|---|---|
| Download | from Qwen/Qwen2.5-0.5B-Instruct, no token; weights 988,097,824 bytes, sha256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`, equal to the hash Hugging Face publishes; 40 GB free on C: afterwards |
| Engine chosen | `rows2`, at most 2 rows per pass (vocabulary 151936 is above the k-row engine's limit of 130560); weights 0.30 GB, KV cache 0.05 GB, 4.6 GB free needed |
| CPU reference | `ref-qwen2.5-0.5b.npz`: prompt 40 tokens, 64 positions in 4.6 s (generation and one full forward, under load) |
| Static check of the NPU programs (no NPU) | w4 decode and batch-2: 0 problems, at most 4 transfers pending (limit 4), 18 positions each, no core register access. The prompt GEMM and w8 were not checked |
| Tests | 516 passed, 5 skipped (`tests/test_probe_speed.py`, not committed, left out) |

CPU continuation: "The sky appears blue because it reflects sunlight and other colors of light from the Earth's surface. The scattering of these
colors" (to "Explain in three sentences why the sky is blue.").

The compiler warns "reuses buffer descriptor ... no completion guarantee" for the LM head transfers of these upstream designs.

## Still to run

First a static check (no NPU) of the prompt GEMM for Qwen's shapes. Then:

    scripts\py.cmd engine\gen_run.py --model qwen2.5-0.5b --w4 --tune batch=2 --tune shared_kv=1 --spec-test 64
    scripts\py.cmd -m ngpu.bench --model qwen2.5-0.5b --set edit               (repeat, chat; each also with --plain; then ngpu.check)
    scripts\py.cmd -m ngpu.chat --model qwen2.5-0.5b

The Qwen3.5-4B CPU reference (`qwen35-first-test.md`) was not run either.
