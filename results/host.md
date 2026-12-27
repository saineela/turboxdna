# Host work between NPU passes

CPU only, no NPU run. Code: `engine/` (copy of upstream `src/` at `564aea52874b870c9d2e24121dc256abd5492701`).
Measured with `scripts\py.cmd -m ngpu.eval.host_bench` (at most 2 threads), on real final hidden states of 5,599
positions, the checkpoint's LM head rows memory mapped, and screen logits from an int4 LM head emulated on the CPU.
The laptop was in use; times are medians and move by some tens of percent with the thread count and load.

## The costs, per step

| Cost | Where | Measured on the CPU | Changed | Needs an NPU run |
|---|---|---|---|---|
| Rescoring: candidate selection (`torch.topk`, 64 of 128,256) | `rescore` | **0.82 to 0.87 ms per row** | `host_work.top_ids`: 0.10 to 0.11 ms | step time |
| Rescoring: read 64 rows | `rescore` | 0.03 to 0.04 ms; 0.19 ms if the pages are not mapped yet | switch `batch` reads them once per run | |
| Rescoring: bf16 to f32 | `rescore` | 0.03 to 0.05 ms | switch `batch` converts them once per run | |
| Rescoring: 64 dot products, write back | `rescore` | 0.05 ms | no | |
| Logits reorder | `logits` | 0.12 ms | `unpack_logits`: 0.055 ms | time from the NPU buffer's memory |
| Sync and read logits (513 KB per row), sync hidden state (4 KB per row) | `logits`, `rescore` | not measurable | no | yes |
| Waiting for the run (late wake-up) | `step`, `_run2` | not measurable | polling wait, off by default | yes |
| Instruction stream generation | `prepare`, `prepare2` | not measured (needs the compiled design and XRT) | no; already made while the NPU runs | yes (`Engine.t_insts`) |
| Argument setup (`handle`, `set_arg`), `start` | `step`, `_run2` | not measurable (XRT) | no | yes |
| Input row and position words | `write_token` | 0.011 ms without the sync | no | the sync |
| Sampling, greedy | `gen_server.sample` | 0.038 ms (plain argmax 0.038 ms) | no | |
| Finite check of the logits | `gen_server.after` | 0.040 ms | no | |

So on the CPU side the candidate selection was almost all of the rescoring: over 0.8 of about 1.2 ms per row.

## Changes

### Rescoring (`engine/host_work.py`, switch `NPU_RESCORE`)

| `NPU_RESCORE` | Candidates | Rows |
|---|---|---|
| `fast` (default) | `top_ids` | one at a time |
| `batch` | `top_ids` | the k rows of a run share one read and conversion of the LM head rows |
| `upstream` | `torch.topk` | one at a time |

All three give bit-identical logits. At all 5,599 positions: `top_ids` returned the same 64 ids as `torch.topk`, and
batched rescoring for k = 2, 4, 8 differed from the per-row method in no row (bits or chosen token).

ms per pass, median of 200 passes, the variants in shuffled order:

| threads | k | upstream | fast | batch | one matrix product |
|---|---|---|---|---|---|
| 1 | 1 | 1.35 | 0.33 | 0.32 | 1.43 |
| 1 | 2 | 2.97 | 0.69 | 0.84 | 3.12 |
| 1 | 4 | 4.88 | 1.13 | 1.27 | 4.87 |
| 1 | 8 | 9.87 | 2.44 | 2.95 | 10.05 |
| 2 | 1 | 1.19 | 0.36 | 0.36 | 1.33 |
| 2 | 2 | 2.51 | 0.63 | 0.77 | 2.58 |
| 2 | 4 | 4.94 | 1.38 | 1.36 | 4.74 |
| 2 | 8 | 10.33 | 3.07 | 3.34 | 9.74 |

- **Batching the rows does not pay.** Of k x 64 candidate rows 121 / 223 / 400 are distinct at k = 2 / 4 / 8 (of 128 /
  256 / 512): consecutive positions share about a fifth at k = 8, and picking each row's own 64 out of the shared block
  costs about as much as that saves. Hence `fast` is the default.
- **One matrix-matrix product** over the shared rows (with `torch.topk`, so compare it with `upstream`): 99.9 % of rows
  differ in bits, by at most 3.8e-5, the chosen token never; not faster.
- **`top_ids`**: a threshold from every 16th logit, then the k-th largest among the values that reach it. A NaN, a tie
  at the k-th value or too few values go to `torch.topk` (tests with ties, NaN, infinities and peaks on and off the
  sample). Such a fallback costs the old 0.8 ms plus 0.1 ms; how often the NPU's logits tie there was not seen on the
  emulated ones.

### Logits reorder

`unpack_logits` copies the buffer once and swaps two blocks. Same values; 0.12 -> 0.055 ms in ordinary memory.

### Polling wait (`host_work.Waiter`, switch `NPU_WAIT`)

`NPU_WAIT=block` (default, upstream's `run.wait(30000)`) or `poll`. Poll: sleep until 2 ms before the shortest of the
last 8 run times, poll `run.state()` until 4 ms past it, then make the one `run.wait()` with the time left. That wait's
answer is the result; there is no second start. A run that does not complete raises `NPUFault` as before, and the 30 s
limit holds (tested with a fake run and clock for `step` and the two-row run). If `state()` misses 3 runs in a row that
`wait()` then reports at once, polling turns itself off.

`time.sleep(26 ms)` woke 0.25 to 0.42 ms late (median) in four runs; worst of 50 per run 0.65 to 5.5 ms. The 2 ms lead
covers this except for such outliers.

The 1.3 to 1.5 ms saving per pass is another project's claim (`npu-kernels.md` 3.4). Unconfirmed here.

## What an NPU run still has to show

1. Both waits on the same prompts: identical tokens, step time, and power. Whether `run.state()` changes without
   `wait()` on the Windows driver, and whether `wait()` on a finished run returns at once.
2. `NPU_RESCORE=fast` against `upstream`: identical tokens, step time. The NPU buffer memory may be slower to read than
   the ordinary memory used here (logits reorder).
3. Sync times, argument setup and instruction stream generation (`Engine.t_insts`), which give the remaining part of the
   host time in `results/gate.md` (5.27 ms improved, 8.03 ms today: step minus NPU time).

## For the gate

`results/gate.md` takes rescoring per extra row as 2.2 ms today and 0.3 ms improved (other projects' figures). Measured
here: 1.2 to 1.35 ms per row today, **0.3 to 0.4 ms per row** with `fast` (k = 8: 2.4 to 3.1 ms in all). The gate's
constants are not changed; these are CPU times without the two buffer syncs.

## Notes

- `scripts\run.cmd` now runs from `engine/` (it prefers `engine\gen_run.py`). The upstream scripts look for `data/` next
  to their source folder, which is `NGPU\data` for `engine/` and does not exist: the modes of `gen_run.py`,
  `gen_energy.py` and `gen_server_test.py` that read `sample_sentences.json` will not find it.
- `engine/` is not yet run on the NPU. `ngpu.bench --engine baseline` still uses `upstream/`.

# k-row engine: host work per pass (after the first NPU run)

CPU only, the NPU replaced by sleeps. `scripts\\py.cmd -m ngpu.eval.krow_host_bench replay edit`: the five edit answers through the
real accept loop, drafts, row engine, programs' instruction streams and LM head rows; run times 19.5 ms (1 row) and 22.6 ms (8 rows).

**Where the time went.** In the first NPU run edit k = 8 took 28.0 ms per pass, of which about 21.5 ms were NPU time (run log): about
6.5 ms of host work per pass, against the 1.6 ms (1 row) that `--time` shows. The difference lies outside `--time`: `ngpu.bench`
picked the token with `torch.isfinite` and `torch.argmax` (0.8 ms per row on one thread), and woke torch's 6 threads for every small step.

Each line adds one change to the line before (one timed replay each):

| Setting | Switch (new default, old) | Host work per pass, ms | edit tok/s in the replay |
|---|---|---|---|
| first version | | 8.11 | 75.9 |
| one torch thread | `NPU_HOST_THREADS` (1, `0`) | 7.38 | 77.8 |
| token picked with numpy, same finite check | `NPU_PICK` (`numpy`, `torch`) | 5.04 | 84.8 |
| logits fetched and rescored when the accept loop reads the row | `NPU_ROWS` (`lazy`, `all`) | 3.78 | 89.1 |
| instruction streams made once at the start | `NPU_STREAMS` (`table`, `make`) | **2.79** | **92.7** |

- **5.3 ms less per pass in the replay (66 %).** The replay's first version costs more than the real one did (8.1 against about 6.5 ms), so
  scale it: about 4.3 ms per pass, edit near 94 tok/s. Even with half of the saving it would be 88. Both are estimates, not NPU results.
- **Same tokens:** in the replay the tokens, the checksums of all instruction streams sent and of all logits read are identical for all
  five settings. On the emulated cores a row read lazily has the bits of the row read at once and of the single step. The same check passed for 4 of the 5 repeat answers
  (prose, code, list, email); it was stopped there to free the laptop, and chat was not replayed.
- A row that is not read before the next pass is lost; reading it then raises an error (its buffer has been overwritten).
- `NPU_STREAMS=table`: each position's stream still comes from the same generator and passes the same comparison with the checked ones,
  before the NPU is opened. Costs 3 to 4 s at the start. The streams are the same words.
- `NPU_PICK` takes effect through `ngpu/bench.py` (`pick = host_work.pick_from_env()` for `--verify-k`); the other three in the engine.
- Not switchable: the embedding rows of a pass are now read and scaled together (same bits, tested against the first version).
- The replay has no buffer syncs and no XRT calls, and the stand-in's own copies of the logits (about 0.5 MB a row) are in its figures.
- Changing to the other program costs NPU time: a 1-row run takes 21.2 ms after an 8-row run (19.5 otherwise), an 8-row run 25.3 ms after a
  1-row run (22.6 otherwise) (medians of the run log). Not changed here.
