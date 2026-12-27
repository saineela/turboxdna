"""The k-row decode engine on the NPU: Llama 3.2 1B, int4, up to 8 token rows per pass on one KV cache.

  eng = Engine(model_dir)                          # programs for 1 and 8 rows; no NPU run yet
  lg = eng.feed(prompt_ids)                        # the prompt, 8 tokens per pass, through the same program
  lg = eng.step(token, t)                          # plain decoding
  rows = eng.step_verify_k(token, guesses, t)      # 1 to 7 guesses: len(guesses) + 1 logits, bit for bit those of single steps
  eng.hidden                                       # the final normed hidden states of the last call's rows, [rows][2048] f32
The engine of gen_engine.py (upstream's programs) is unchanged and stays the reference; ngpu.bench takes either (--verify-k).

From the command line, through scripts\\py.cmd, one at a time, nothing else using the NPU:
  engine\\krow_engine.py --compile-only [--sizes 1,8]   build and check the programs, no NPU use
  engine\\krow_engine.py --smoke [--sizes 8]            ONE NPU run: the first 8 tokens of a prompt, compared with the emulated cores
  engine\\krow_engine.py --check                        Task 6's checks (ngpu/verify_check.py), about 300 runs
  engine\\krow_engine.py --time [--repeats 20]          pass times per size at 500 cached positions -> results/krow-pass.json
Exit codes: 0 done, 1 wrong data or a failed static check, 2 setup, 3 free RAM below 5 GB at the start or 2.5 GB while running, 4 opening the NPU
failed or a run did not complete: stop and report, do not retry.

Before a program is loaded its cores and instruction streams pass the static check (Streams.check, probe_common.check_cores). Every
run is logged before it starts (logs/krow-*.log), ends after 5 s at the latest, and after a fault the engine refuses any other run.
A watchdog ends the process if even that does not return. Weights come from gen_engine's pack cache file.
"""
import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(p) for p in (HERE, ROOT / "kernels", ROOT) if str(p) not in sys.path]
import gen_engine as ge  # noqa: E402
import gen_family as gf  # noqa: E402
import gen_spec as gs  # noqa: E402
import host_work  # noqa: E402
import krow_accept  # noqa: E402
import krow_design as kd  # noqa: E402
import krow_host as kh  # noqa: E402
import probe_common as pc  # noqa: E402
from gen_spec import NPUFault  # noqa: E402
from ml_dtypes import bfloat16  # noqa: E402

MODEL = ROOT / "models" / "llama-3.2-1b-instruct"
SMOKE_REF = ROOT / "tests" / "data" / "krow-smoke.npz"
RUN_MS = 5000       # a pass takes 20 to 40 ms; the first after an idle time about 200
HANG_S = 20         # the watchdog: start() or wait() did not return
# the child needs this much to start: buffers about 0.7 GB, plus torch and loading, above the 2.5 GB of the running guard
START_FREE_GB = 5.0
# --smoke demands the reference's best token where its two highest logits are further apart than this. The reference's
# margins are 0.03 and 0.016 in rows 0 and 2, which other rounding can turn over, and 0.33 or more in the other rows
CLEAR_MARGIN = 0.3


class RunLog:
    """one line before every NPU run and one after it. The first runs are forced to the disk, so that they survive a crash"""

    def __init__(self, path=None):
        path = path or ROOT / "logs" / time.strftime(f"krow-%Y%m%d-%H%M%S-{os.getpid()}.log")
        path.parent.mkdir(exist_ok=True)
        self.path, self.n, self.f = path, 0, open(path, "a", encoding="utf-8")

    def line(self, text):
        self.f.write(f"{time.strftime('%H:%M:%S')} {text}\n")
        self.f.flush()
        if self.n <= 20:
            os.fsync(self.f.fileno())


class Npu:
    """the programs in their hardware contexts, and the five buffers they share. Words are 32-bit"""

    def __init__(self, L, xclbins, runlog=None):
        import pyxrt
        self.x, self.L = pyxrt, L
        self.runlog = runlog or RunLog()
        self.runlog.line(f"open: programs for {sorted(xclbins)} rows")
        self.dead, self.deadline = None, None
        threading.Thread(target=self._watch, daemon=True).start()
        try:
            self._open(xclbins)
        except Exception as e:
            self.runlog.line(f"FAULT while opening the device: {type(e).__name__}: {e}")
            raise NPUFault(f"opening the NPU failed: {type(e).__name__}: {e}. Do not retry.") from e

    def _open(self, xclbins):
        """device, hardware contexts, buffers and runs; no NPU run"""
        pyxrt, L = self.x, self.L
        self.dev = pyxrt.device(0)
        self.progs = {}
        for k, path in xclbins.items():
            xclbin = pyxrt.xclbin(str(path))
            self.dev.register_xclbin(xclbin)
            ctx = pyxrt.hw_context(self.dev, xclbin.get_uuid())
            self.progs[k] = dict(ctx=ctx, kernel=pyxrt.kernel(ctx, "MLIR_AIE"))
        first = next(iter(self.progs.values()))["kernel"]
        self.bos = [pyxrt.bo(self.dev, 4 * n, pyxrt.bo.host_only, first.group_id(3 + i)) for i, n in enumerate(L.words())]
        self.host = [np.frombuffer(b.map(), dtype=np.uint8) for b in self.bos]
        done = pyxrt.ert_cmd_state.ERT_CMD_STATE_COMPLETED
        for p in self.progs.values():
            p["insts"], p["room"] = None, 0
            p["run"], p["waiter"] = pyxrt.run(p["kernel"]), host_work.Waiter(done)
            p["run"].set_arg(0, 3)
            for i, b in enumerate(self.bos):
                p["run"].set_arg(3 + i, b)
        self.done = done

    def _watch(self):
        while True:
            time.sleep(0.5)
            d = self.deadline
            if d is not None and time.perf_counter() > d:
                self.runlog.line("WATCHDOG: the run did not return")
                pc.stop(4, f"WATCHDOG: an NPU run did not return after {HANG_S} s, see {self.runlog.path}. Do not retry.")

    def to_device(self, i, at=0, n=None):
        n = self.L.words()[i] - at if n is None else n
        self.bos[i].sync(self.x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, 4 * n, 4 * at)

    def from_device(self, i, at=0, n=None):
        n = self.L.words()[i] - at if n is None else n
        self.bos[i].sync(self.x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE, 4 * n, 4 * at)

    def run(self, k, words, label):
        """one run of the k-row program; seconds from start to completion. NPUFault if it does not complete, and from then on"""
        if self.dead:
            raise NPUFault(f"refused: an earlier run did not complete ({self.dead})")
        p, raw = self.progs[k], words.view(np.uint8)
        if p["room"] < raw.nbytes:
            p["room"] = raw.nbytes + 65536
            p["insts"] = self.x.bo(self.dev, p["room"], self.x.bo.cacheable, p["kernel"].group_id(1))
            p["map"] = np.frombuffer(p["insts"].map(), dtype=np.uint8)
            p["run"].set_arg(1, p["insts"])
        p["map"][:raw.nbytes] = raw
        p["insts"].sync(self.x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE, raw.nbytes, 0)
        p["run"].set_arg(2, raw.nbytes)
        self.runlog.n += 1
        self.runlog.line(f"RUN {self.runlog.n}: {label}")
        self.deadline = time.perf_counter() + HANG_S
        t0 = time.perf_counter()
        try:
            p["run"].start()
            st = p["waiter"].wait(p["run"], RUN_MS, t0)
        except Exception as e:
            self.dead = f"{label}: {type(e).__name__}: {e}"
        else:
            if st != self.done:
                self.dead = f"{label}: ended {st}"
        dt = time.perf_counter() - t0
        self.deadline = None
        if self.dead:
            self.runlog.line(f"FAULT after {dt:.2f} s: {self.dead}")
            raise NPUFault(f"NPU run {self.runlog.n} did not complete: {self.dead}. Do not retry.")
        self.runlog.line(f"  done {dt * 1e3:.3f} ms")
        return dt


class _Buf:
    """a buffer as gen_engine's packing code expects it: .data and .buffer_object().sync(direction, bytes, offset)"""

    def __init__(self, raw, sync=None):
        self.data, self._sync = raw.view(bfloat16), sync

    def buffer_object(self):
        return self

    def sync(self, _direction, nbytes=None, offset=0):
        if self._sync:
            self._sync(offset // 4, None if nbytes is None else nbytes // 4)


class _Weights(ge.Engine):
    """gen_engine's weight loading (pack cache, or packing here) into given buffers, without its programs"""

    def __init__(self, f, spec, PL, tune, wab, log):
        self.spec, self.PL, self.tune, self.log, self.wab, self.small = spec, PL, tune, log, wab, {}
        self.lm = _Buf(np.zeros(2 * PL.W_SIZE_LM, np.uint8))
        self.rot = gf.Rotary(spec.dir, spec)
        self.pack = self._load_or_pack(f, None)


def make_plan(model_dir, tmax):
    spec_files = ge.STReader(str(model_dir))
    spec = gs.Spec(str(model_dir), spec_files.keys())
    tune = gs.Tune(w4=1, w8=1, tmax=tmax)
    return spec_files, spec, tune, gs.Plan(spec, tune)


def prepare(L, sizes, extra=(), log=print):
    """build and check the programs, no NPU use: ({k: xclbin path}, {k: checked streams}). ValueError: a check failed"""
    paths, streams = {}, {}
    for k in sizes:
        kernel = kd.build(L, k)
        bad = pc.check_cores(kernel)
        s = kh.Streams(L, k, lambda t, kernel=kernel, k=k: kd.stream(kernel, k, t))
        more, pending = s.check(extra)
        if bad + more:
            raise ValueError(f"STATIC CHECK FAILED (k={k}), nothing was sent to the NPU:\n  " + "\n  ".join((bad + more)[:10]))
        log(f"program for {k} rows: static check ok, at most {pending} transfers queued per channel, "
            f"{len(s.base) * 4 // 1024} KB of instructions")
        paths[k], streams[k] = kernel.xclbin_path, s
    return paths, streams


class Engine(kh.RowEngine):
    def __init__(self, model_dir=MODEL, sizes=(1, 8), tmax=4096, log=print, npu=Npu, topk=64, extra=()):
        """npu: a class with Npu's interface (tests: the emulated cores)"""
        f, spec, tune, PL = make_plan(model_dir, tmax)
        L = krow_accept.layout(PL)
        paths, streams = prepare(L, sizes, extra, log)
        if kh.streams_from_env() == "table":  # before the NPU is opened
            t0 = time.perf_counter()
            for s in streams.values():
                s.tabulate()
            log(f"instruction streams of all positions made in {time.perf_counter() - t0:.1f} s")
        dev = npu(L, paths)
        w = _Weights(f, spec, PL, tune, [_Buf(dev.host[i], lambda at, n, i=i: dev.to_device(i, at, n)) for i in (0, 1)], log)
        lm = w.lm.data.view(np.int32)[PL.W_LM // 2:]
        per = L.panels * 8 * kd.OBJ
        dev.host[2].view(np.int32)[:] = np.concatenate([_pack2(lm[l * per:(l + 1) * per]) for l in range(kd.LANES)])
        dev.to_device(2)
        norms = [w.small[i][n] for i in range(spec.NL) for n in ("in_norm", "mlp_norm")] + [w.final_norm]
        norms = np.stack([n.contiguous().view(ge.torch.int16).numpy().view(np.uint16) for n in norms])
        names = spec.global_names()
        emb, emb_bf16 = ge.rows_map(f, names["embed"])
        if not emb_bf16:
            raise ValueError("the checkpoint's embeddings are not bf16")
        lm_rows, lm_bf16 = (emb, True) if spec.tied else ge.rows_map(f, names["lm_head"])
        rope = w.rope_table(tmax, "full")
        f.close()
        self.tmax, self.pack = tmax, w.pack
        super().__init__(L, streams, dev, emb, norms, rope, lm_rows, lm_bf16, spec.V, topk)
        host_work.set_host_threads()
        self.top = host_work.native_top(log)
        log(f"k-row engine ready: programs for {sorted(sizes)} rows, weights {w.pack['cache']} ({w.pack['recipe']}), "
            f"available memory {ge.avail_gb():.2f} GB")


def _pack2(w):
    import probe_lm2
    return probe_lm2.pack2(w)


# ---------------------------------------------------------------------------------------------------------------

def prompt_ids(n):
    """the first n tokens of a saved benchmark prompt"""
    with open(ROOT / "results" / "bench-baseline-edit.json", encoding="utf-8") as f:
        d = json.load(f)
    i = max(range(len(d["prompts"])), key=lambda j: len(d["prompts"][j]["prompt_ids"]))
    ids = d["prompts"][i]["prompt_ids"] + d["tokens"][i]
    assert len(ids) >= n
    return ids[:n]


def compare_smoke(hidden, logits):
    """problems of an 8-row pass over prompt_ids(8), against the same pass on the emulated cores. Where the reference's two
    highest logits are within CLEAR_MARGIN of each other, either of their tokens is accepted"""
    r, bad = np.load(SMOKE_REF), []
    assert r["ids"].tolist() == prompt_ids(8), "the reference is for other tokens"
    want = r["hidden"].astype(np.float32)
    for i, lg in enumerate(logits):
        got = hidden[i].numpy()
        cos = float(got @ want[i] / np.sqrt((got @ got) * (want[i] @ want[i])))
        near = r["top2_logit"][i][0] - r["top2_logit"][i][1] <= CLEAR_MARGIN
        ok = r["top2"][i].tolist() if near else [int(r["best"][i])]
        if not np.isfinite(lg.numpy()).all() or not cos >= 0.999 or int(lg.argmax()) not in ok:
            bad.append(f"row {i}: cosine of the hidden state {cos:.6f}, best token {int(lg.argmax())} instead of "
                       f"{' or '.join(map(str, ok))}")
    return bad


def child(a, sizes):
    free = pc.avail_gb()
    if free < START_FREE_GB:
        pc.stop(3, f"NOT STARTED, the NPU was not opened: {free:.2f} GB of RAM available, {START_FREE_GB:g} GB needed. "
                   "Close programs and run again.")
    from ngpu import npu_lock
    try:
        npu_lock.acquire()  # before anything opens the NPU
    except npu_lock.NPUBusy as e:
        pc.stop(2, str(e))
    pc.memory_guard()
    pc.require_default_mode()
    ids = prompt_ids(560)
    try:
        eng = Engine(sizes=sizes, log=pc.log)
        pc.log(f"run log: {eng.npu.runlog.path}")
        if a.smoke:
            k = sizes[0]
            lgs = eng.step_verify_k(ids[0], ids[1:k], 0)
            bad = compare_smoke(eng.hidden, lgs)
            ms = eng.passes[0][3] * 1e3
            pc.stop(1 if bad else 0, "WRONG DATA:\n  " + "\n  ".join(bad) if bad else
                    f"SMOKE OK: one run of {k} rows completed in {ms:.3f} ms, data correct")
        if a.check:
            from ngpu import verify_check as vc
            plain = vc.rows_equal_steps(eng, ids)
            pc.log("CHECK ok: rows of passes at positions 0 to 64 are bit for bit the single steps")
            for at in (1, 4, 7):
                vc.wrong_guess(eng, ids, 29, plain, at)
            pc.log("CHECK ok: decoding after a wrong guess is bit for bit plain decoding")
            out, st = vc.speculative_equals_plain(eng, ids[:148], 64)
            pc.log(f"CHECK ok: {len(out)} speculative tokens equal the plain ones ({st})")
        if a.time:
            res = dict(position=500, repeats=a.repeats, pass_ms={}, step_ms={}, times_ms={})
            for k in sizes:
                eng.reset()
                eng.feed(ids[:500])
                eng.passes.clear()
                for _ in range(a.repeats + 1):
                    eng._pass(ids[500:500 + k], 500, k, range(k))
                p = eng.passes[1:]
                res["times_ms"][k] = [round(x[3] * 1e3, 3) for x in p]
                res["pass_ms"][k] = round(float(np.median([x[3] for x in p])) * 1e3, 3)
                res["step_ms"][k] = round(float(np.median([x[4] for x in p])) * 1e3, 3)
                pc.log(f"RESULT pass of {k} rows at position 500: NPU {res['pass_ms'][k]} ms median, with host work "
                       f"{res['step_ms'][k]} ms ({a.repeats} repeats)")
            pc.write_result("krow-pass.json", dict(res, written=time.strftime("%Y-%m-%dT%H:%M:%S")))
    except NPUFault as e:
        pc.stop(4, f"NPU FAULT: {e}")
    except (AssertionError, ValueError, RuntimeError) as e:
        pc.stop(1, f"FAILED: {type(e).__name__}: {e}")
    pc.stop(0, "done")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group(required=True)
    for m, h in (("compile-only", "build and check, no NPU use"), ("smoke", "one single NPU run"), ("check", "Task 6's checks"),
                 ("time", "pass times")):
        mode.add_argument(f"--{m}", action="store_true", help=h)
    ap.add_argument("--sizes", help="rows of the programs (default 1,8; --smoke: 8)")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    sizes = [int(k) for k in (a.sizes or ("8" if a.smoke else "1,8")).split(",")]
    if set(sizes) - set(kd.KS) or a.repeats < 1 or (a.smoke and len(sizes) != 1):
        ap.error(f"--sizes from {kd.KS} (--smoke: one), --repeats at least 1")
    if a.child:
        child(a, sizes)
    f, _, _, PL = make_plan(MODEL, 4096)
    f.close()
    try:
        prepare(krow_accept.layout(PL), sizes, log=pc.log)  # compiled and checked before the NPU is opened
    except ValueError as e:
        pc.log(e)
        return 1
    if a.compile_only:
        return 0
    m = "--smoke" if a.smoke else "--check" if a.check else "--time"
    return pc.supervise(__file__, ["--child", m, "--sizes", ",".join(map(str, sizes)), "--repeats", str(a.repeats)],
                        180 if a.smoke else 420)


if __name__ == "__main__":
    sys.exit(main())
