# Source review: upstream/phoenix-npu-llm

Commit `564aea52874b870c9d2e24121dc256abd5492701`, reviewed 2026-12-26 before anything from it was run.

**Verdict: safe to run for Task 1.** Nothing unexpected was found.

## Method

- mlir-aie `utils/iron_setup.py` (commit `a1fd967`) was also read in full before it was run.
- Read in full: `model_download.py`, `gen_run.py`, `scripts/*.cmd`, `requirements.txt`, `docs/setup.md`.
- Read in part: `gen_engine.py` (lines 1-820: imports, file readers, packing, the pack cache and its deletion code).
- Read around each hit only: `pack_w4.py`, `gen_fit.py`, `gen_energy.py`, `gguf_download.py`.
- All other `.py` files: AST scan of every import and of calls that reach processes, files, sockets, ctypes,
  dynamic import or model loading, plus searches for URLs, obfuscation and writes. They were not read line by line.
- `.cc` kernels: searched for includes and system calls; they were not read line by line. They include only AIE API,
  mlir-aie kernel headers and `stdint.h`.

## Findings

| Area | Finding |
|---|---|
| Network | `model_download.py` and `gguf_download.py` talk to `huggingface.co` only. A token is sent only if `HF_TOKEN` is set, and is dropped on redirect to another host. All other URLs are loopback (`127.0.0.1`) server tests or example strings. |
| File deletion | `gen_engine.py` removes its own temporary and old packed-weight files in the pack cache folder. `pack_w4.py` removes its scratch files. `gen_energy.py` removes its `stop` / `hot` marker files. No recursive deletion anywhere. |
| Processes | `gen_fit.py` runs `llvm-size`; `gen_energy.py`, `gen_tune.py` and the server tests start the repository's own scripts. No shell strings. |
| Code loading | No `eval` / `exec` of data, no `torch.load` or pickle, `np.load` with pickle off, `trust_remote_code` not enabled, downloaded `.py` files are skipped. `importlib` loads only fixed module names and Transformers model classes. |
| ctypes | Windows memory counters, console mode, and (`hw_sampler.py`, not run here) AMD ADL and PDH power counters. |
| Server | `gen_server.py` (not run in this task) listens on 127.0.0.1 by default and has an optional API key. |

Notes: `model_download.py` takes the repository's current revision (not pinned); LFS files are checked against their
SHA-256. `ref_stream.py` (not run here) trims its own process working set.
