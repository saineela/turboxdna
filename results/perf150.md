# Towards 150 tok/s on edit (2026-12-27, branch perf-150)

NPU, k-row engine, `--verify-k 8 --drafter eagle3`, NPU power mode untouched (Default). No kernel was changed: the core
programs, the weights and the instruction streams are those of v1. All changes are on the host and in the drafter.

**150 tok/s on `edit` is not reached. Reached: 127.0 (3-run median), from 106.5 in `v1.md`.**

| set | v1 (`v1.md`) | old code, same day | now, 3-run median | tokens vs k = 1 |
|---|---|---|---|---|
| edit | 106.5 | 110.8 and 109.9 (profiling loop, quiet machine) | **127.0** | 15/15 answers identical |
| repeat | 245.5 | not measured | **289.0** | 15/15 identical |
| chat | 63.7 (one run) | not measured | **67.3** | 15/15 identical |

The v1 figures were taken with 15 to 50 % of the CPU busy with other programs, today's with 5 to 9 %. On `edit` the old
code ran at about 110 tok/s on the quiet machine, so the gain from the changes is about 15 %, not 19 %. For `repeat` and
`chat` the old code was not run again.

## Runs

| set | run | tok/s | tokens per pass | pass ms | head ms per pass | prompt tok/s | CPU busy % | min free GB | APU W (samples) | repeatable |
|---|---|---|---|---|---|---|---|---|---|---|
| edit | 1 | 126.14 | 3.69 | 29.3 | 3.5 | 326.5 | 9.2 | 7.11 | 24.14 (22) | 5/5 |
| edit | 2 | 127.0 | 3.69 | 29.1 | 3.3 | 325.4 | 8.0 | 7.21 | 20.91 (22) | 5/5 |
| edit | 3 | 127.7 | 3.69 | 28.9 | 3.4 | 327.8 | 5.6 | 7.46 | 19.1 (21) | 5/5 |
| repeat | 1 | 213.12 | 7.33 | 34.4 | 0.4 | 329.7 | 7.6 | 7.48 | none (0) | 5/5 |
| repeat | 2 | 289.0 | 7.33 | 25.4 | 0.5 | 333.1 | 5.5 | 7.49 | none (0) | 5/5 |
| repeat | 3 | 289.48 | 7.33 | 25.3 | 0.5 | 333.2 | 7.2 | 7.45 | none (0) | 5/5 |
| chat | 1 | 63.36 | 1.88 | 29.6 | 5.0 | 325.5 | 7.9 | 7.53 | 19.93 (15) | 5/5 |
| chat | 2 | 67.34 | 1.88 | 27.9 | 4.7 | 326.0 | 7.8 | 7.49 | 19.8 (15) | 5/5 |
| chat | 3 | 67.52 | 1.88 | 27.8 | 4.7 | 325.7 | 7.4 | 7.49 | 19.73 (15) | 5/5 |

- Files: `results/perf150-<set>-eagle3-run<n>.json`. Tokens checked with `ngpu.check --ref results/bench-ours-<set>-k1.json`.
- Run 1 of `repeat` and `chat` is slow because the checkpoint's LM head rows were not in the file cache: a Rust build and a
  virtual machine of another session had used the RAM just before (free RAM had fallen to 3.75 GB). The first prompts of
  `repeat` took 33 to 41 ms per pass, the last ones 30. Runs 2 and 3 are with a warm cache. The medians are of all three runs.
- `edit` per prompt, run 2: hints 134.5, rename 116.5, validate 205.8, comments 91.9, fix 135.6 tok/s.
- Prompt processing is 2 to 3 % slower than in v1 (326 against 334 tok/s on `edit`): the draft head now reads the prompt
  during the prompt's passes, see below. tok/s is decode speed, as before.
- Pass time on the NPU drifted during the day, 23.5 ms per pass on `edit` in the first hour after a restart and 23.8 to
  25.1 ms later, with the same code. Numbers taken hours apart differ by up to 5 % for that reason alone.

## Where the time was (old code, `edit`, quiet machine, ms per pass, 483 passes)

| part | ms | share |
|---|---|---|
| NPU run (start to completion) | 23.45 | 73.6 % |
| draft head | 5.65 | 17.7 % |
| logits of the rows read: fetch, reorder, 64 candidates, rescoring | 1.65 | 5.2 % |
| the rest of a pass on the host: inputs, instruction stream, syncs, run log | 0.77 | 2.4 % |
| token choice, drafter bookkeeping, loop | 0.3 | 1 % |
| all | 31.9 | 110 tok/s at 3.53 tokens per pass |

So with no host work at all and the same drafts, `edit` would be at 150.4 tok/s: the target is the NPU's own time.

## What changed

| change | effect on `edit` | files |
|---|---|---|
| The greedy token of a row is found without building its rescored logits: candidates from the LM head's output in buffer order, exact rescoring of the 64, the full vector only where the short way cannot be sure (ties, values that are not finite). The candidate search also exists in the AVX-512 kernel (`NPU_TOP`, default native). Same tokens | rows: 1.65 to 0.85 ms per pass | `engine/host_work.py`, `engine/krow_host.py`, `ngpu/head_kern.cc` |
| Draft head: attention in the AVX-512 kernel instead of torch, cheaper norm and rotary tables | a 3-guess draft 8.5 to 6.0 ms | `ngpu/head.py`, `ngpu/head_kern.cc` |
| A further head guess must pay: it is made only while the product of the head's probabilities is above (seconds per head step) x (tokens per second of all passes), both measured while running | head steps 921 to 750 at the same tokens per pass | `ngpu/draft.py` |
| Rows without a guess are filled: after the head's guesses, copying continues after a match of one token (was four). The 8-row program computes every row anyway | tokens per pass 3.53 to 3.60 | `ngpu/draft.py` |
| After a copied guess failed (the text replaced one token of what it repeats), copying resumes behind that token if the head's first guess is the token there | tokens per pass 3.60 to 3.69; 7 uses in the 5 answers | `ngpu/draft.py` |
| The head reads the prompt while the NPU runs the prompt's passes (another thread), instead of all at once before the first guess | about 0.3 s of 13.8 s on `edit`; more on short answers (`repeat`) | `engine/krow_host.py`, `ngpu/head.py`, `ngpu/draft.py`, `ngpu/bench.py`, `ngpu/chat.py` |

After these, `edit` per pass (462 passes): NPU 23.8 ms (82 %), head 3.5, rows 0.85, rest of the pass 0.7, other 0.1: 29.1 ms.

None of the drafter rules has a constant fitted to the benchmark answers: the stopping rule uses rates measured while
decoding, the other two have no number to choose. The saved head guesses for the 15 answers (`ngpu.head_eval replay`) were
used to see whether each rule helps before it went to the NPU.

## Tried and dropped

| idea | finding |
|---|---|
| `NPU_WAIT=poll` (polling instead of the blocking wait) | NPU time per pass 23.52 against 23.45 ms: no gain. First NPU measurement of that switch |
| Head steps on another thread while the NPU runs, to have the next pass's guesses ready | Replay: the pass's guesses are all right and the next token is the head's next guess in only 22 of 307 head passes, no gain. Measured on the NPU: the matrix work of four head steps during a pass took 29 ms instead of about 6.5 (it shares the RAM's bandwidth with the weight stream) and cost the pass 0.3 ms |
| Start the pass after one head guess, make the others meanwhile | Replay: 105.6 against 112.9 tok/s, passes carry too few guesses |
| More head threads | 3, 4 and 6 threads give the same draft time: the head is bound by memory traffic (28 MB a step) |
| Resume a failed copy without asking the head | Replay: right in 21 of 522 cases |
| A 4-row program for passes with 3 guesses | Not built: the saving in attention (about 1.5 ms) is the cost of changing programs (1.7 ms) |

## What remains

- **The NPU run is 82 % of a pass.** Its time is 20.4 ms plus 0.57 ms per 100 cached positions (fit over 483 passes). The
  second term is the attention of 8 rows and is compute; `pass-time.md` 5 item 3 and `round2.md` 2.3 are the known ideas, and
  both need core code in a program memory that has 144 bytes left.
- Host work left: about 5.3 ms per pass. Head step in one kernel call (about 0.4 ms), LM head rows gathered and converted
  in the kernel (0.3 ms), pass set-up (0.2 ms): together about 3 %, 131 tok/s.
- Tokens per pass: the head's input map is fitted on 31,728 positions and explains 75 % of its target there but 57 % on
  unseen text. More fitting data should help, mostly `chat` (estimate: 1 % on `edit`, 5 % on `chat`). Not done: about an hour of
  CPU time per try.
- A second RAM module (`round2.md` 2.2) is still the largest single step that needs no kernel work: every pass is bound by
  the read rate, and so is the head.
