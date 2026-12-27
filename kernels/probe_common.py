"""Shared parts of the Task 3 probes: static stream check, XRT runner with timeouts, process supervision.

Nothing here touches the NPU until Npu() is created. Exit codes (same as ngpu.bench):
  0 done, 1 wrong data or a failed static check, 2 setup problem, 3 free RAM below 2.5 GB,
  4 an NPU run did not complete: stop, do not retry.

The queue-depth rule in check_stream follows the idea of AbhiramJayasankar/ryzenai-npu-lab, experiments/pk_engine.py
(MIT); the code is our own and works on the compiled instruction stream instead of the design's Python objects.
"""
import ctypes
import hashlib
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ngpu.bench import MIN_FREE_GB, npu_power_mode  # noqa: E402

QUEUE_DEPTH = 4  # tasks a shim DMA channel's queue holds on AIE2; a push onto a full queue is lost


def log(*a):
    print(*a, flush=True)


def stop(code, msg):
    """End the process at once: tearing down XRT objects after a fault can hang."""
    log(msg)
    sys.stdout.flush()
    os._exit(code)


def fault(e):
    """An NPU run that raised counts as a run that did not complete."""
    stop(4, f"NPU FAULT: {type(e).__name__}: {e}. Stop here and report; do not retry.")


def avail_gb():
    class MS(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"v{i}", ctypes.c_ulonglong) for i in range(7)]

    m = MS()
    m.n = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.v1 / 2**30


def memory_guard():
    def watch():
        while True:
            a = avail_gb()
            if a < MIN_FREE_GB:
                stop(3, f"MEMORY GUARD: available {a:.2f} GB < {MIN_FREE_GB} GB -> stopping")
            time.sleep(0.25)

    threading.Thread(target=watch, daemon=True).start()


def source_tag(*files):
    """Hash of the probe's sources: part of the design's cache key, so an edited probe is always rebuilt."""
    h = hashlib.sha256()
    for f in files:
        h.update(Path(f).read_bytes())
    return h.hexdigest()[:12]


def supervise(script, args, seconds):
    """Run `script args` as a child process with a hard time limit. Returns its exit code (4 when it was killed)."""
    p = subprocess.Popen([sys.executable, str(script), *args], cwd=str(ROOT))
    try:
        return p.wait(seconds)
    except subprocess.TimeoutExpired:
        p.kill()
        log(f"WATCHDOG: no end after {seconds} s, child process killed. Stop here and report; do not retry.")
        return 4
    except BaseException:
        p.kill()
        raise


def require_default_mode():
    mode = npu_power_mode()
    log(f"NPU power mode: {mode}")
    if mode != "Default":
        stop(2, "the probes only run in power mode Default (they never change it)")
    return mode


# ---------------------------------------------------------------------------------------------------------------
# Static check of a compiled instruction stream (no NPU needed)

def _extent_words(bd):
    """Highest 32-bit word offset (relative to its address) a shim transfer touches, iterations included."""
    left, last, inner = bd.length, 0, 1
    for wrap, stride in bd.dims:
        n = min(wrap, -(-left // inner))
        last += (n - 1) * stride
        inner *= wrap
    last += (-(-left // inner) - 1) * bd.outer_stride
    return last


def check_stream(words, arg_bytes, max_pending=QUEUE_DEPTH):
    """Check one instruction stream; returns (problems, info).

    - Queue: at most max_pending transfers started on a channel and not known to be finished. Transfers count as
      finished only when every completion token issued so far has been waited for. (In these designs the cores send
      their output after taking all input of the group, so finished drains imply finished fills.) The compiler's own
      queue polls get no credit. A repeated transfer is one queue entry.
    - Tokens: every token that is issued is waited for, no wait lacks a token, nothing is left open at the end.
    - Bounds: every transfer stays inside its host buffer (arg_bytes: bytes per argument).
    info: per-channel word counts and the largest number of pending transfers.
    """
    from aie.utils import txn_trace
    problems, pending, tokens, moved = [], {}, {}, {}
    arg_words = {}
    worst = 0
    for i, e in enumerate(txn_trace.trace(words)):
        key = (e.col, e.direction, e.channel)
        if e.kind == "push":
            if e.row != 0:
                problems.append(f"event {i}: push on tile ({e.col},{e.row}), expected shim tiles only")
                continue
            if not any(tokens.values()):
                if any(tokens.get(k) is not None for k in tokens):
                    pending, tokens = {}, {}
            pending[key] = pending.get(key, 0) + 1
            worst = max(worst, pending[key])
            if pending[key] > max_pending:
                problems.append(f"event {i}: {pending[key]} transfers pending on {key}, limit {max_pending}")
            if e.issue_token:
                tokens[key] = tokens.get(key, 0) + 1
            if e.chain or e.chain_loop is not None:
                problems.append(f"event {i}: chained descriptors are not expected here")
            n = e.repeat + 1
            moved[key] = moved.get(key, 0) + e.bd.length * n
            kind, *where = e.bd.address
            if kind != "arg":
                problems.append(f"event {i}: transfer to a fixed address")
                continue
            arg, off = where
            arg_words[(arg, e.direction)] = arg_words.get((arg, e.direction), 0) + e.bd.length * n
            last = _extent_words(e.bd) + e.repeat * e.bd.iteration[1] if e.repeat else _extent_words(e.bd)
            if arg >= len(arg_bytes) or off + 4 * (last + 1) > arg_bytes[arg]:
                problems.append(f"event {i}: transfer ends at byte {off + 4 * (last + 1)} of argument {arg}, "
                                f"buffers {list(arg_bytes)}")
        elif e.kind == "wait":
            for c in range(e.col, e.col + max(1, e.raw[0])):
                k = (c, e.direction, e.channel)
                if tokens.get(k, 0) < 1:
                    problems.append(f"event {i}: wait on {k} without an open token")
                else:
                    tokens[k] -= 1
    left = {k: n for k, n in tokens.items() if n}
    if left:
        problems.append(f"tokens never waited for: {left}")
    if not tokens:
        problems.append("the stream ends with transfers nobody waits for")
    return problems, dict(max_pending=worst, words=moved, arg_words=arg_words)


def require_words(info, direction, per_channel, channels):
    """Exact flow check: every one of `channels` channels moves per_channel words in `direction`, no other does."""
    got = [n for (_, d, _), n in info["words"].items() if d == direction]
    if sorted(got) != [per_channel] * channels:
        return [f"{direction}: words per channel {sorted(got)}, the cores expect {channels} x {per_channel}"]
    return []


def enforce(problems, what):
    if problems:
        stop(1, f"STATIC CHECK FAILED ({what}), nothing was sent to the NPU:\n  " + "\n  ".join(problems[:10]))


def disassemble(path):
    exe = Path(os.environ["PEANO_INSTALL_DIR"]) / "bin" / "llvm-objdump.exe"
    r = subprocess.run([str(exe), "-d", str(path)], capture_output=True, text=True)
    if r.returncode or "Disassembly of section" not in r.stdout:
        stop(2, f"llvm-objdump failed on {path}:\n{r.stderr}")
    return r.stdout


def register_accesses(disassembly):
    """The instructions with which a core reads or writes its tile's registers (lda.tm, st.tm)."""
    return [s.strip() for s in disassembly.splitlines() if re.search(r"\b(lda|st)\.tm\b", s)]


def check_cores(kernel):
    """Problems in the compiled code linked into the cores: it must not access the tile's registers.

    Such an access (read_tm, write_tm) goes through the core's processor bus, which is off after a reset. With the bus
    off the core stalls forever, so the run times out. None of the probes' designs turns it on.
    """
    folder = Path(kernel.xclbin_path).parent
    lists = re.findall(r"link_files = \[([^\]]*)\]", (folder / "input_with_addresses.mlir").read_text(encoding="utf-8"))
    problems = []
    for name in sorted({n for names in lists for n in re.findall(r'"([^"]+)"', names)}):
        if not (folder / name).exists():
            problems.append(f"{name}: object file not found, its code cannot be checked")
            continue
        problems += [f"{name}: register access without processor bus: {s}" for s in register_accesses(disassemble(folder / name))]
    return problems


def build(design):
    """Compile a specialized IRON design without using the NPU; returns its NPUKernel."""
    return design._compile_and_build_kernel(design.compilable, None, None)


def use_npu1():
    """Bind the 4-column Phoenix device for compiling, without asking the hardware."""
    from aie.iron.device import from_name
    from aie.utils.hostruntime import set_current_device
    set_current_device(from_name("npu", n_cols=4))


# ---------------------------------------------------------------------------------------------------------------
# Running (only the measuring agent gets here)

class Npu:
    """One xclbin in one hardware context, run with a timeout. A run that does not complete ends the process (4)."""

    def __init__(self, xclbin_path, arg_bytes):
        import pyxrt
        self.x = pyxrt
        self.dev = pyxrt.device(0)
        xclbin = pyxrt.xclbin(str(xclbin_path))
        self.dev.register_xclbin(xclbin)
        self.ctx = pyxrt.hw_context(self.dev, xclbin.get_uuid())
        self.kernel = pyxrt.kernel(self.ctx, "MLIR_AIE")
        self.bos = [pyxrt.bo(self.dev, n, pyxrt.bo.host_only, self.kernel.group_id(3 + i))
                    for i, n in enumerate(arg_bytes)]
        self.host = [np.frombuffer(b.map(), dtype=np.uint8) for b in self.bos]
        self.insts = None
        self.runs = 0

    def to_device(self, i):
        self.bos[i].sync(self.x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)

    def from_device(self, i):
        self.bos[i].sync(self.x.xclBOSyncDirection.XCL_BO_SYNC_BO_FROM_DEVICE)

    def load_stream(self, words):
        raw = np.ascontiguousarray(words).view(np.uint8).reshape(-1)
        self.insts = self.x.bo(self.dev, raw.nbytes, self.x.bo.cacheable, self.kernel.group_id(1))
        np.frombuffer(self.insts.map(), dtype=np.uint8)[:raw.nbytes] = raw
        self.insts.sync(self.x.xclBOSyncDirection.XCL_BO_SYNC_BO_TO_DEVICE)
        self.run_ = self.x.run(self.kernel)
        for i, a in enumerate([3, self.insts, raw.nbytes, *self.bos]):
            self.run_.set_arg(i, a)

    def run(self, label, timeout_ms=5000):
        """Seconds from start to completion. The log names each run before it starts, so a hang shows where it is."""
        self.runs += 1
        log(f"RUN {self.runs}: {label}")
        t0 = time.perf_counter()
        try:
            self.run_.start()
            st = self.run_.wait(timeout_ms)
        except Exception as e:
            fault(e)
        dt = time.perf_counter() - t0
        if st != self.x.ert_cmd_state.ERT_CMD_STATE_COMPLETED:
            stop(4, f"NPU FAULT: run {self.runs} ({label}) ended {st} after {dt:.1f} s. Stop here and report; do not retry.")
        return dt


def write_result(name, data):
    path = ROOT / "results" / name
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")
    log(f"wrote {path.relative_to(ROOT)}")
