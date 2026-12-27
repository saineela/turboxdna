# Baseline: upstream phoenix-npu-llm on this laptop

Measured 2026-12-26. Llama 3.2 1B Instruct, int4 weights (W4A16, `rtn_v1` packing), upstream commit `564aea5`,
code unchanged. One run of each command.

## Machine

- Acer Nitro ANV16-42, AMD Ryzen 5 240 (Radeon 760M), NPU Phoenix (XDNA1), 15.3 GB usable RAM, Windows 11 Home.
- NPU driver 32.0.20102.4480, firmware 1.5.5.391, XRT 2.21.0.
- NPU power mode Default (not changed). Windows power plan "High performance", on AC, battery 100 %.
- `xrt-smi validate`: **passes** (latency 99.0 us, throughput 25654 op/s; xrt-smi reports Performance mode for the
  duration of its own test, and Default again afterwards).
- mlir-aie `programming_examples/basic/passthrough_kernel`: **PASS**.

## Plain decoding (`gen_run.py --model llama-3.2-1b-instruct --w4 --gen`, 32 new tokens)

| Prompt | Prompt tokens | Decode tokens/s |
|---|---|---|
| English (sky) | 46 | 32.17 |
| Korean (capital) | 58 | 32.68 |

Text was readable in both, e.g. "The sky appears blue because of a phenomenon called Rayleigh scatterin...".
Free RAM: 4.53 GB at start (the log's "available physical memory at start"), lowest 3.91 GB. Start-up 88.5 s (compile 51.0 s, packing 27.4 s).

## Speculative 2-token verify (`--w4 --tune batch=2 --tune shared_kv=1 --spec-test 64`)

Greedy, prompt-lookup drafts (n-gram 2:4), up to 128 new tokens. Rates are decode only.

| Prompt set | Tokens | Plain tok/s | Speculative tok/s | Speed-up | Drafts kept | Output vs plain |
|---|---|---|---|---|---|---|
| repeat | 128 | 33.70 | **58.00** | 1.72x | 62/63 (98.4 %) | identical |
| edit | 128 | 33.75 | **37.46** | 1.11x | 14/26 (53.8 %) | identical |
| rag | 28 | 34.27 | 43.38 | 1.27x | 7/8 (87.5 %) | identical |
| chat | 79 | 34.04 | 34.68 | 1.02x | 1/3 (33.3 %) | identical |

Parity of the 2-token step against 1-token steps (positions 0..64):

| Pass | Same top token | Lowest cosine | Largest logit difference |
|---|---|---|---|
| keep_even | 63/64 | 0.999599 | 0.5775 |
| keep_odd | 64/65 | 0.999656 | 0.5503 |
| reject | 63/64 | 0.999599 | 0.5775 |
| mixed | 64/64 | 0.999903 | 0.5051 |

All four pass upstream's cosine threshold (0.999), but the logits are **not bit-identical** to 1-token steps and the
top token differs at one position in three of the passes. The generated outputs above were identical anyway.

Free RAM: 4.81 GB at start (from the log), lowest 3.95 GB. Compile 87.7 s; packed weights 0.59 GB, state 128 MiB.

## Against the target

80 tokens/s on `edit` and `repeat` is **not met**. Latest figures (benchmark harness section below: `edit` at 384 new
tokens, `repeat` at 128), speculative mode on the unchanged baseline engine:

| Set | Plain tok/s | Speculative tok/s | Still needed to reach 80 | Speculative output identical to plain |
|---|---|---|---|---|
| edit | 35.50 | 51.36 | 1.56x | 2/5 prompts |
| repeat | 28.50 | 55.92 | 1.43x | 5/5 prompts |

Single runs on a machine in use. `repeat` plain ran at 80.8 % CPU load, so its figure is probably low. The figures in
the speculative 2-token section above are the first run's, on other prompts and lengths.

## Environment and deviations from upstream docs/setup.md

- Versions: Python 3.13.0, mlir_aie 1.4.6.dev66+ga1fd967, llvm-aie 22.0.0.2026102001+4f5df13d, XRT SDK 2.21.75
  (SHA-256 checked), torch 2.15.0+cpu, transformers 5.24.0, numpy 2.5.5, ml_dtypes 0.7.0.
- MSVC 14.44 from the installed Visual Studio 2022 Community; nothing was installed system-wide.
- mlir-aie submodules were not cloned: the setup installs wheels and the runs here did not need them. The
  mlir_aie wheel for commit a1fd967 was passed with `--wheelhouse`, because an untagged checkout would otherwise get
  the newest rolling wheel.
- **The project path has spaces**, and the AIE linker script does not quote paths, so the NPU compile cache is in
  `C:\ngpu-cache` (set in `scripts\env.cmd`). Short (8.3) names do not help. Packed weights stay in `cache\packed`.
- Upstream's build fingerprints include the kernel sources (`gen_design.py` `kern_fp` / `build_fp`,
  `prefill_gemm.py` `_obj_fp` and the design fingerprint), so an edited `gen_kern.cc` or prefill `.cc` is rebuilt.
  Only a new source or header that is missing from those lists would leave a stale build; add it to the list, or use
  an empty `NPU_CACHE_HOME`. (The note in upstream `docs/setup.md` that the cache ignores the source does not match
  this code.)
- `results\gen_results.json` keeps one entry per model and format, so the second command replaced the first one's
  entry; the plain `--gen` figures above come from its console log.

## Disk

| What | Size |
|---|---|
| `tools\mlir-aie` (includes `ironenv`, 2.42 GB) | 2.71 GB |
| `tools\xrt` | 0.26 GB |
| `models\llama-3.2-1b-instruct` | 2.32 GB |
| `cache\packed` | 0.59 GB |
| `C:\ngpu-cache` (after both runs) | 0.08 GB |

About 6.0 GB in total. C: free: 55.6 GB at the start, 49.0 GB at the end.

## Benchmark harness runs (Task 2, `ngpu.bench`, 5 prompts per set)

Run with `scripts\py.cmd -m ngpu.bench --engine baseline --set <set> [--spec]`, then `-m ngpu.check`. New tokens per
prompt: chat 128, edit 384, repeat 128. Speeds are decode only, from a pass without the power sampler (it slows the
decode beside it); watts come from a second pass with it. Single runs on a machine in use: the CPU load differed a lot
between runs, so do not read small differences, or the exact plain-to-spec ratio, as real.

| Set | Mode | Decode tok/s | Prompt tok/s | APU W (samples) | CPU busy | Prompts identical to plain |
|---|---|---|---|---|---|---|
| chat | plain | 33.95 | 217.2 | 29.17 (35) | 81.8 % | reference |
| chat | spec | 33.57 | 214.4 | 29.48 (31) | 77.7 % | **2/5** |
| edit | plain | 35.50 | 480.5 | 27.49 (86) | 56.3 % | reference |
| edit | spec | 51.36 | 544.1 | 28.06 (68) | 34.4 % | **2/5** |
| repeat | plain | 28.50 | 326.0 | 31.45 (31) | 80.8 % | reference |
| repeat | spec | 55.92 | 316.8 | 30.76 (17) | 69.0 % | 5/5 |

- A `cargo` build of another project started at 14:31:42, while the `repeat` spec run (14:31:23 to 14:32:05) was in
  progress: it probably overlapped the end of the timed pass and did overlap the power pass, so that row's speed may
  be low and its watts include other load.
- The memory guard (free RAM under 2.5 GB, exit 3) stopped three earlier attempts: `repeat` plain twice and `edit`
  plain once, when a build started 3 s after it (`results/console/bench-baseline-edit-guardstop.log`).
- NPU power mode was Default in the `edit` and `repeat` runs (recorded in their result files); the chat files predate
  that field.
- **Speculative output often differs from plain decoding** (`results/console/check-baseline.log`): 6 of 15 prompts
  (3 chat, 3 edit, no repeat). At the first mismatch the reference's top-1 minus top-2 logit is 0.004 to 0.044 (near ties), inside
  the 2-token step's measured logit differences (up to 0.58, above). After it the texts go their own way: the `edit`
  `hints` answer ended at 179 tokens in plain mode and ran to 384 speculatively.
- Every run with a result file repeated its own tokens in its second pass.
