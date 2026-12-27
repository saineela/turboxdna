# Probes for Task 3: what limits the NPU?

They follow `docs/superpowers/research/npu-kernels.md` section 3.2. **Status: `probe_mac.py` timed out on
its first use (2026-12-26, `results/limits.md`); fixed, compiled and checked since, not yet run again. The others have
not run on the NPU.** Probe 1 (power mode) is skipped on purpose: it would change the NPU power mode, which stays Default.
The probes refuse to run in any other mode.

## Commands

From the project root, one at a time, nothing else using the NPU. Run them in this order.

| Step | Command | Limit per process |
|---|---|---|
| Build and check everything, no NPU runs | `scripts\py.cmd kernels\probe_mac.py --compile-only`, same for `probe_read.py` and `probe_decode.py` | 10 min |
| **First: one single NPU run** (int4, one repeat), then stop | `scripts\py.cmd kernels\probe_mac.py --smoke` | 120 s |
| MAC speed of one core | `scripts\py.cmd kernels\probe_mac.py` | 120 s |
| Read speed, 4 columns | `scripts\py.cmd kernels\probe_read.py` | 180 s per configuration |
| Decode without / with doubled arithmetic | `scripts\py.cmd kernels\probe_decode.py` | 300 s per variant |
| Read speed, 6 streams (last; `c5s6w5` left out, see below) | `scripts\py.cmd kernels\probe_read.py --configs c5s6w4` | 180 s per configuration |

Exit codes: 0 done, 1 wrong data or failed static check, 2 setup, 3 free RAM below 2.5 GB, **4 an NPU run did not
complete: stop everything and report, do not retry.** Each script stops at the first failure.

RAM: about 0.2 GB for the read probe, about 1 GB for the decode probe (weights and KV cache). Compiling needs more
for a short time: with other builds running, the 2.5 GB guard stopped a compile (exit 3). Start with 5 GB free.

## Output

One line per result, plus a JSON file in `results/` (`probe-mac.json`, `probe-read-<config>.json`,
`probe-decode-<variant>.json`):

```
RESULT mac int16xint4->int8: <x> GMAC/s per core, <x> ns per repeat, data exact
RESULT read c4s8: <x> GB/s total, <x> per stream, fixed cost <x> ms per call, data exact
RESULT decode nomath: NPU <x> ms median (<x> min) per token, step <x> ms, weights at <x> GB/s
```

For `results/limits.md`: `read_gbs` (4 columns) is `gbs` of `c4s8`; 5 columns: not measured, see "Five columns";
`mac_tput` is `gmacs_per_core` of format `w4`. MAC/cycle is not measured: it is GMAC/s divided by the core clock in GHz.

How to read the numbers:

- **mac**: `w4` is our engine's inner loop (int4 unpacked to int8), `w8` the same without unpacking. Each instruction
  computes two rows; plain decoding uses only one of them, so its useful rate is half. The compiled inner loop takes 2
  cycles per instruction in the probe and in the engine, so about half of the 128 MAC/cycle peak is the most to expect.
- **read**: GB/s is the slope of time against bytes (26-208 MB for 8 streams), without the fixed cost of a call.
- **decode**: NPU time is start to completion only; the engine runs with `prefetch=0`, so building the next instruction
  stream is not in it (it is in the step time, which is therefore longer than in normal use). `nomath` is what the
  transfers and the other phases (attention, norms) cost. `base - nomath` is what the
  weight arithmetic adds. If `tile2` is no slower than `base`, the cores have room for the arithmetic of 4 rows;
  `mac2` doubles only the MAC loop. `mac2` and `tile2` must report `identical to base: True`.

## Task 4: k rows per pass

`probe_krow.py` + `probe_krow.cc`; method and prediction in `results/gate.md`. **Smoke runs and
`--parts layer` are done; `--parts full` is not** (NPU runs are on hold). Run in this order,
stop at the first exit code that is not 0:

| Step | Command | Limit per process |
|---|---|---|
| Build and check, no NPU runs | `scripts\py.cmd kernels\probe_krow.py --compile-only` | about 1 min |
| **First: one single NPU run** (k = 1, one layer) | `scripts\py.cmd kernels\probe_krow.py --smoke` | 180 s |
| One single run, k = 8, one layer | `scripts\py.cmd kernels\probe_krow.py --smoke --ks 8` | 180 s |
| One single run, k = 8, whole pass | `scripts\py.cmd kernels\probe_krow.py --smoke --ks 8 --parts full` | 180 s |
| One layer, every k | `scripts\py.cmd kernels\probe_krow.py --parts layer` | 180 s per k |
| Whole pass, every k | `scripts\py.cmd kernels\probe_krow.py --parts full` | 180 s per k |
| Prediction and verdict | `scripts\py.cmd -m ngpu.gate` | no NPU |

`--smoke` exits 0 only with correct data. Results: `results/probe-krow-<part>-k<k>.json`. RAM: about 0.5 GB.

## Measurements E and D: attention for 8 rows, 2-bit LM head

`probe_att.py` (E) and `probe_lm2.py` (D) of `docs/superpowers/research/pass-time.md`, first pieces of Task 6. **Built and
checked on the host only; neither has run on the NPU.** Both include `probe_krow.cc` unchanged (its hash ties the gate to the
measured results). Run in this order, stop at the first exit code that is not 0:

| Step | Command | NPU runs |
|---|---|---|
| Build and check | `scripts\py.cmd kernels\probe_att.py --compile-only`, same for `probe_lm2.py` | none |
| **First: one run**, k = 1, one layer | `scripts\py.cmd kernels\probe_att.py --smoke` | 1 |
| One run, k = 8, one layer | `scripts\py.cmd kernels\probe_att.py --smoke --ks 8` | 1 |
| One run, k = 8, 16 layers | `scripts\py.cmd kernels\probe_att.py --smoke --ks 8 --parts full` | 1 |
| E: every k, 500 and 508 cached positions | `scripts\py.cmd kernels\probe_att.py` | 396 |
| One run, 2-bit LM head | `scripts\py.cmd kernels\probe_lm2.py --smoke` | 1 |
| One run, whole pass | `scripts\py.cmd kernels\probe_lm2.py --smoke --parts full` | 1 |
| D: LM head 2-bit, int4, whole pass | `scripts\py.cmd kernels\probe_lm2.py` | 63 |
| The pass D's `full` is compared with, same session | `scripts\py.cmd kernels\probe_krow.py --parts full --ks 8` (overwrites its k = 8 result) | 21 |

Limits: 180 s per process, 5 s per run. Results: `results/probe-att-<part>-k<k>.json`, `results/probe-lm2-<part>-k<k>.json`, with
every single run time.

What to expect, from counted instructions without memory stalls, at an assumed 1.8 GHz [estimate]:

- **E, `full`, k = 8:** about 1,400 cycles per row and 16 positions, 3 to 5 ms. Reading the cache alone needs 0.6 ms, so compute sets
  the time. If it is well above 5 ms, use the short exp next (item 3 of pass-time.md).
- **D, `lm`:** 69.7 MB, 2.4 ms at 29 GB/s; `lm4` 135.2 MB, 4.7 ms. An object needs about 3,400 cycles and arrives every 4,200, so the
  cores are about 80 % busy; below about 1.45 GHz compute takes over and `lm` gains less than its bytes promise.

Compiled sizes: attention adds about 5.4 KB of code to the 9.1 KB of the pass with both LM formats. That leaves about 1.8 of
16 KB for norms, residual and the larger core loop in Task 6: tight. Data memory: 1,120 bytes free with D's scale store, which can
share the residual's place; attention lives in the activation buffer.

What the host tests do not cover (`tests/test_att_kernel.py`, `test_lm2_kernel.py`, `test_probe_child.py`): the real rounding of the
AIE2 accumulator (the emulation uses IEEE single precision), timing, stalls and FIFO back-pressure, and compiler errors, as the kernels
are compiled with MSVC there. "Rows do not depend on k" is shown bit for bit in the emulation; the NPU run has to confirm it.

## Task 6: the k-row engine

`engine/krow_engine.py` (+ `krow_kern.cc`, `krow_design.py`, `krow_host.py`): the probes' kernels as a complete decode program for
1, 2, 4 or 8 rows. **Built and checked on the host only; it has not run on the NPU.** Run in this order, stop at the first exit
code that is not 0:

| Step | Command | NPU runs |
|---|---|---|
| Build and check | `scripts\py.cmd engine\krow_engine.py --compile-only` | none |
| **First: one run**, 8 rows, against the emulated cores' result | `scripts\py.cmd engine\krow_engine.py --smoke` | 1 |
| One run, 1 row | `scripts\py.cmd engine\krow_engine.py --smoke --sizes 1` | 1 |
| Rows equal single steps, wrong guesses, 64 speculative tokens | `scripts\py.cmd engine\krow_engine.py --check` | about 300 |
| `pass_ms[k]` -> `results/krow-pass.json` | `scripts\py.cmd engine\krow_engine.py --time` | about 170 |
| Plain, then speculative, per set | `scripts\py.cmd -m ngpu.bench --engine ours --verify-k 1 --set edit`, then `--verify-k 8` | thousands |
| Same tokens? | `scripts\py.cmd -m ngpu.check --ref results\bench-ours-edit-k1.json results\bench-ours-edit-k8.json` | none |

Every run is announced in `logs/krow-*.log` before it starts. Limits: 5 s per run, 180 s (`--smoke`) or 420 s per process; `ngpu.bench`
has no process limit, only the 5 s and the watchdog (20 s). Compiled size at 8 rows: 16,240 of 16,384 bytes of program memory, 704
bytes of data memory free.

**RAM: at least 5 GB available.** Below that the process that would open the NPU refuses to start (exit 3); the NPU is not opened.
While it runs, the guard still ends it below 2.5 GB, also with a run in flight. An error while opening the device exits 4.

`--smoke` compares every row's hidden state with the emulated cores' (cosine at least 0.999). It demands their best token where their
two highest logits are more than 0.3 apart, and accepts either of the two where not (rows 0 and 2: 0.03 and 0.016).

`--verify-k` is for greedy decoding only: apart from the recomputed candidates the logits are the 2-bit screen's, shifted and capped.
**Do not press Ctrl+C during a run:** it is not caught and kills the process in the middle of the run.

Why the cores should not wait forever: the loop counts come from the phase number, as in the probes, and the number of cache objects
from the position, which the host writes from the same variable the stream is made from. The words per channel must equal what the
cores take and give; at most 4 transfers are queued per channel (layer 0's first phase reaches 4). A stream sent later must equal the
checked ones except in the words that depend on the position. The emulated cores took and gave exactly the objects of every phase.
New against the probes, so first seen on hardware in the smoke run: a second output transfer behind o and down, the down
projection's weights read 8 objects out of every 32, and two programs (1 and 8 rows) loaded at once (from `--check` on).

## Five columns

All DMA channels to RAM are in hardware columns 1-4, so a fifth column cannot add read channels. The compiler supports
4 columns only; in a 5-column partition its columns move one to the left and one column with DMA is lost. So `c5s6w5`
has 6 streams. It shows whether the wider partition and the cores of column 0 change the rate per stream compared with
`c5s6w4`, the same program in a normal partition. AMD does not support this partition; another project ran it on Windows
without a hang, on a different driver version.

**Do not run `c5s6w5`.** How our driver handles this partition is untested, a hang can take Windows down, and the
result could not raise the read limit, because the fifth column has no DMA to RAM. The code stays, so that it can be
built and checked; it only runs when named.

## Why these should not hang the NPU

This is a static argument, not a proof; the hardware has the last word.

Checked by `probe_common.check_stream` on the compiled instruction stream before every first run (and by
`--compile-only`); a violation ends the script before anything is sent:

- At most 4 transfers pending per DMA channel (the queue's size; a fifth can be lost and hang the NPU). The check
  counts pessimistically: a transfer is finished only when all completion tokens so far have been waited for.
- Every completion token is waited for, and no wait lacks its token.
- Every transfer stays inside its buffer.
- The hand-written code linked into the cores has no `lda.tm` / `st.tm` instruction (`check_cores`). These access the
  tile's registers through the core's processor bus, which is off after a reset; the core then stalls forever.

Every run is announced in the log (`RUN ...`) before it starts, so after a hang the last line names the run.

| Probe | Pending (limit 4) | Why the cores cannot wait forever |
|---|---|---|
| mac | 1 | One object in, one out, checked word for word. The repeat count is capped in the kernel (2^18), so a bad header cannot loop on. The longest run should take well under a second. The first version also read the core's timer register, which this argument missed |
| read | 1 | The words sent and collected per channel are checked against what the cores take and give: 384 blocks in, 1 record out, repeated. Drains start before fills. Cores do nothing that depends on the data |
| decode | 3 | Only the inside of `d_tile` changes. It touches no FIFO, and its only effect on control flow, the counter `st[S_K]`, moves on as before. The transfers of every position must equal the unpatched design's, which has run here for thousands of tokens. All loop counts come from the phase number, not from the data |
| krow | 4 | All loop counts come from the phase number (`kr_phase`), never from data. The words sent and collected per channel must equal what the cores take and give. The compiled stream was also executed on the CPU with the kernel code (`tests/test_krow_kernel.py`): every phase got exactly its input. Both cores of a lane take and give the same number of objects, drains start before fills, and no output is pending when the next phase starts. New here: the down projection's first half ends with a wait on a *read* transfer (upstream has this only in its 4-slice variant), and 4 transfers per channel is exactly the limit |
| att | 3 | One loop count comes from the host: the core computes the number of cache objects from the position in the parameter object, and a different number would stall it. The host builds the stream with the same formula, `prepare` checks the words of every stream against it, and the position is compared again before each run. Everything else is fixed by the program. A new running maximum takes a longer path, but touches no FIFO. The cores send only after taking all input |
| lm2 | 4 | As krow. The LM head's loop counts come from the phase and panel number. The words per channel must equal what the cores take: 1,032 objects per lane, 32 of them with scales. In the emulation every phase got exactly its input |
| read, `c5s6w5` | 1 | Same program as `c5s6w4`, only the partition entry of the xclbin differs. The untested part is the driver's handling of it |

The compiler warns that the decode design reuses descriptors "that had no completion guarantee". That is upstream's
design: the cores send a phase's output only after taking all of its input, which the compiler cannot see.

If a run hangs anyway: waits end after 5 s (10 s per token in decode) and the process ends with exit code 4. The
decode engine's very first run has no such limit of its own (it is started by upstream code through IRON), so there the
process limit in the table applies. Killing a process does not guarantee that the driver recovers.

## Files and origins

- `probe_common.py`: static check, runner with timeouts, watchdog. `probe_read.py`, `probe_mac.py` + `probe_mac.cc`,
  `probe_decode.py`: the probes. Origins and licenses of borrowed parts are named at the top of each file.
- `probe_decode.py` patches copies of the upstream sources in `cache/probe_decode/`; `upstream/` is only read.
