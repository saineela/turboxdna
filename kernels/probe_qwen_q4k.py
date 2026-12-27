"""Qwen3.5-4B on the NPU, first kernel: time and correctness of a Q4_K matrix pass with k token rows, k = 1, 2, 4, 8.

  scripts\\py.cmd kernels\\probe_qwen_q4k.py [--compile-only | --emulate | --smoke] [--ks 1,2,4,8] [--parts gate,layer,deep]
                                            [--weights random|model] [--repeats 20]

Q4_K holds half of the bytes a token of this model streams, and its matrices with 2560 inputs are 40 %. This probe runs them
with the file's own weights: engine/qwen35/pack.py's layout, no requantizing. int16 activations with one power-of-two scale per 256
inputs. 8 weight streams, 2 cores each, as in probe_krow.py; every weight object is read once and used for all k rows.
  gate   attn_gate: 4096 x 2560 (6 MB)
  layer  attn_gate, then ffn_gate and ffn_up together: 18432 x 2560 (33 MB)
  deep   16 times `layer` in one NPU run, the same weights in RAM each time (533 MB): the rate without the fixed cost of a call
The result of every row goes to RAM as bf16. Not in it: SiLU, norms, Q5_K and Q6_K matrices, matrices with more than 2560 inputs.

--weights random (default) has the format's extremes in it; model takes blk.0 of models/qwen3.5-4b. The activations are random, with
the largest values, a block of zeros and very different sizes per block. Every output of the first run is compared with numpy, which
uses the GGUF bytes and engine/qwen35/gguf.py's dequantizer, not the packed ones. Later runs must repeat it bit for bit, and a
row's result must not depend on k.

--emulate does all this without the NPU: the compiled stream moves the data and the kernel code runs on the CPU through tests/aie_emu.
Every NPU run is written to logs/probe-qwen-q4k-*.log before it starts. Limits: 5 s per run, 180 s per process. Exit codes as in
probe_common.py: 0 done, 1 wrong data or a failed static check, 2 setup, 3 RAM, 4 an NPU run did not complete: stop, do not retry.

Layout and FIFO structure follow phoenix-npu-llm src/gen_design.py (Apache-2.0 WITH LLVM-exception), by way of probe_krow.py.
"""
import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import probe_common as pc
from probe_common import ROOT, log
from ngpu import npu_lock

sys.path.insert(0, str(ROOT / "engine" / "qwen35"))
import gguf  # noqa: E402
import pack  # noqa: E402

HERE = Path(__file__).resolve().parent
SRC, EMU = HERE / "probe_qwen_q4k.cc", HERE / "probe_qwen_q4k_emu.cc"
SOURCES = (Path(__file__).resolve(), SRC, ROOT / "engine" / "qwen35" / "pack.py")
MODEL = ROOT / "models" / "qwen3.5-4b" / "Qwen3.5-4B-Q4_K_M.gguf"
KS, PARTS = (1, 2, 4, 8), ("gate", "layer", "deep")
LANES, OBJ, COLS = 8, 1184, 2560        # weight streams; 32-bit words per object; inputs
UNIT_OBJS = 20                          # objects of a unit: 4 panels of 8 rows per core, 5 objects each
TENSORS = (("blk.0.attn_gate.weight",), ("blk.0.ffn_gate.weight", "blk.0.ffn_up.weight"))
ROWS = (4096, 18432)                    # output rows of the phases
CHUNK = 512                             # rows checked at a time


def shape(k, part):
    """phases, repeats and the word offsets of the two host buffers"""
    rows = ROWS[:1] if part == "gate" else ROWS
    s = dict(k=k, part=part, rows=rows, times=16 if part == "deep" else 1, nin=5 * ((k + 3) // 4))
    s["units"] = [r // (64 * LANES) for r in rows]          # per lane
    s["w_at"] = [LANES * UNIT_OBJS * OBJ * sum(s["units"][:i]) for i in range(len(rows))]
    s["w_words"] = LANES * UNIT_OBJS * OBJ * sum(s["units"])
    region = (k + 3) // 4 * 4 * COLS // 2 + 64              # whole groups of 4 rows, and what the last object reads past a row's end
    s["x_at"] = [i * region for i in range(len(rows))]
    s["y_at"] = [len(rows) * region + k * sum(rows[:i]) // 2 for i in range(len(rows))]
    s["act_words"] = len(rows) * region + k * sum(rows) // 2
    return s


def make_design():
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, CompileTime, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.iron.kernels._common import _make_extern
    from aie.utils import config

    @iron.jit
    def probe_qwen_q4k(W: In, ACT: InOut, *, k: CompileTime[int], part: CompileTime[str], tag: CompileTime[str]):
        s = shape(k, part)
        np_, wn, an = (k + 1) // 2, s["w_words"], s["act_words"]

        def arr(n, t=np.int32):
            return np.ndarray[(n,), np.dtype[t]]

        obj_ty, half_ty, out_ty, st_ty = arr(OBJ), arr(k * 16), arr(k * 32), arr(16)
        types = dict(x=arr(np_ * 10240, np.int8), sv=arr(np_ * 160), xs=arr(np_ * 160), y=arr(np_ * 16, np.float32),
                     c=arr(np_ * 128), stage=arr(k * 16))
        units = [*s["units"], 0][:2]
        flags = [f"-I{config.aie_kernels_dir()}", f"-DQK_K={k}", f"-DQK_U0={units[0]}", f"-DQK_U1={units[1]}"]

        def ext(name, *args):
            return _make_extern(name, SRC, [types.get(a, a) for a in args], compile_flags=flags,
                                object_file_name=f"probe_qwen_q4k_{units[1]}_{k}_{tag}.o")

        kernels = [ext("qk_phase", st_ty), ext("qk_in", obj_ty, "x", "sv", "xs", st_ty),
                   ext("qk_tile", obj_ty, "x", "sv", "xs", "y", "c", st_ty, np.int32), ext("qk_fin", "y", "stage", st_ty),
                   ext("qk_out", "stage", half_ty)]

        def make_core(hh):
            def core(fin, fout, kphase, kin, ktile, kfin, kout, x, sv, xs, y, c, stage, st):
                kphase(st)
                for _ in range_(st[0]):
                    e = fin.acquire(1)
                    kin(e, x, sv, xs, st)
                    fin.release(1)
                for _ in range_(st[1]):
                    for _ in range_(4):
                        for _ in range_(5):
                            e = fin.acquire(1)
                            ktile(e, x, sv, xs, y, c, st, hh)
                            fin.release(1)
                        kfin(y, stage, st)
                    o = fout.acquire(1)
                    kout(stage, o)
                    fout.release(1)
            return core

        prods, conses, workers = [], [], []
        for l in range(LANES):
            col, rows = l // 2, (2, 3) if l % 2 == 0 else (4, 5)
            f = ObjectFifo(obj_ty, name=f"I{l}", depth=4)
            prods.append(f.prod(tile=Tile(col, 0)))
            fw = f.cons().forward(tile=Tile(col, 1), obj_type=obj_ty, name=f"I{l}c", depth=2)
            ins = [fw.cons(), fw.cons()]
            o = ObjectFifo(out_ty, name=f"O{l}", depth=2)
            conses.append(o.cons(tile=Tile(col, 0)))
            halves = o.prod().join([0, k * 16], tile=Tile(col, 1), obj_types=[half_ty, half_ty],
                                   names=[f"O{l}a", f"O{l}b"], depths=[2, 2])
            for hh in range(2):
                bufs = [Buffer(t, name=f"{n}{l}_{hh}") for n, t in types.items()]
                bufs.append(Buffer(st_ty, initial_value=np.zeros(16, dtype=np.int32), name=f"st{l}_{hh}"))
                workers.append(Worker(make_core(hh), [ins[hh], halves[hh].prod(), *kernels, *bufs],
                                      tile=Tile(col, rows[hh]), stack_size=0x800, dynamic_objfifo_lowering=True))

        def seq(W, ACT, prods, conses):
            for _ in range(s["times"]):
                for i, n in enumerate(s["units"]):
                    tg = TaskGroup()
                    for l, c in enumerate(conses):          # units of [core][token row][32 bf16] -> one line per token row
                        c.drain(ACT, tap=TensorAccessPattern((an,), s["y_at"][i] + l * n * 32, [n, 2, k, 16],
                                                             [32, 16, s["rows"][i] // 2, 1]), wait=True, group=tg)
                    for l, p in enumerate(prods):
                        # 4 rows of 512 inputs an object, each followed by 40 words of the next inputs, which the cores ignore
                        p.fill(ACT, tap=TensorAccessPattern((an,), s["x_at"][i], [s["nin"] // 5, 5, 4, 296],
                                                            [2 * COLS, 256, COLS // 2, 1]), group=tg)
                        p.fill(W, tap=TensorAccessPattern((wn,), s["w_at"][i] + l * n * UNIT_OBJS * OBJ,
                                                          [1, n * UNIT_OBJS, 37, 32], [0, OBJ, 32, 1]), group=tg)
                    tg.finish()

        rt = Runtime(seq, [arr(wn), arr(an), prods, conses])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return probe_qwen_q4k


def prepare(k, part):
    """Compile and statically check one design: (xclbin, instruction words, bytes per argument)"""
    pc.use_npu1()
    s, i32 = shape(k, part), np.dtype[np.int32]
    kernel = pc.build(make_design().specialize(W=np.ndarray[(s["w_words"],), i32], ACT=np.ndarray[(s["act_words"],), i32],
                                               k=k, part=part, tag=pc.source_tag(*SOURCES)))
    words, sizes = kernel.instructions(), (s["w_words"] * 4, s["act_words"] * 4)
    bad, info = pc.check_stream(words, sizes)
    # exactly what the cores take and give per lane
    taken = s["times"] * sum(s["nin"] + n * UNIT_OBJS for n in s["units"])
    given = s["times"] * sum(s["units"])
    bad += pc.require_words(info, "MM2S", taken * OBJ, LANES) + pc.require_words(info, "S2MM", given * k * 32, LANES)
    bad += pc.check_cores(kernel)
    pc.enforce(bad, f"qwen q4k k={k} {part}")
    log(f"BUILT qwen q4k k={k} {part}: static check ok, at most {info['max_pending']} transfer(s) pending per channel, "
        f"{len(words) * 4 // 1024} KB of instructions")
    return kernel.xclbin_path, words, sizes


# ---------------------------------------------------------------------------------------------------------------
# Data (no NPU)

def random_q4k(rows, seed):
    """GGUF Q4_K bytes [rows][10 blocks][144], with extremes in rows 0 to 5 of every 64"""
    rng = np.random.default_rng(seed)
    b = np.frombuffer(rng.bytes(rows * 10 * 144), np.uint8).reshape(rows, 10, 144).copy()
    d = np.abs(rng.normal(0, 0.002, (rows, 10, 2)))
    d[..., 1] *= 8                              # minima large enough that weights of both signs occur
    d[2::64] = 3e-6                             # subnormal as f16
    d[3::64, :, 1] = 0
    b[..., 0:4] = d.astype("<f2").view(np.uint8).reshape(rows, 10, 4)
    b[0::64, :, 4:16], b[0::64, :, 16:] = 255, 0        # scales and minima 63, codes 0: the largest sub-block sums
    b[1::64, :, 4:16], b[1::64, :, 16:] = 255, 255      # codes 15
    b[4::64, :, 4:16] = 0
    b[5::64, 1::2, 16:], b[5::64, 0::2, 16:] = 0, 255
    return b


def make_weights(part, source):
    """the GGUF bytes of every phase, [rows][10][144]"""
    rows = shape(1, part)["rows"]
    if source == "random":
        return [random_q4k(r, [7, i]) for i, r in enumerate(rows)]
    if not MODEL.exists():
        pc.stop(2, f"{MODEL} is missing; engine/qwen35/download.py gets it")
    g, out = gguf.Gguf(MODEL), []
    for names, r in zip(TENSORS, rows):
        ts = [g[n] for n in names]
        if any(t.type_name != "Q4_K" or t.shape[1] != COLS for t in ts) or sum(t.shape[0] for t in ts) != r:
            pc.stop(2, f"{names}: not the expected Q4_K matrices")
        out.append(np.concatenate([np.frombuffer(t.data, np.uint8) for t in ts]).reshape(r, 10, 144))
    return out


def objects(raw):
    """GGUF bytes of a matrix [rows][10][144] -> the weight stream, uint8 [lane][unit][panel][object][4736]"""
    if raw[..., [1, 3]].max() > 127:
        raise ValueError("a negative d or dmin: the kernel does not take these")
    rows = len(raw)
    p = pack.pack_q4k(raw, rows, COLS)          # [row group][block][1184]
    p = p.reshape(LANES, rows // 512, 2, 4, 5, 2, 1184).transpose(0, 1, 3, 4, 2, 5, 6)     # lane, unit, panel, object, core, block
    head = p.shape[:4]
    return np.concatenate([p[..., a:b].reshape(*head, -1) for a, b in ((0, 1024), (1024, 1152), (1152, 1184))], -1)


def make_row(seed):
    """2560 bf16 activations: a block at each end of the quantizer's range, a block of zeros, sizes from 2^-9 to 2^6"""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((10, 256)) * np.exp2(rng.integers(-9, 7, (10, 1)))
    x[0], x[1], x[2] = -7.96875, 3.984375, 0    # q = -32640, 32640 (becomes 32639), 0
    x[3, ::2] = 0
    return x.reshape(-1).astype(np.float32).astype(bfloat16)


def quantize(x):
    """what the cores make of bf16 rows [..][2560]: int16 steps of a power of two per 256 values, as float64"""
    g = x.astype(np.float64).reshape(*x.shape[:-1], -1, 256)
    top = np.abs(g).max(-1, keepdims=True)
    step = np.exp2(np.floor(np.log2(np.where(top > 0, top, 1.0))) - 14)
    return np.where(top > 0, np.minimum(np.rint(g / step), 32639) * step, 0).reshape(x.shape)


def make_inputs(s):
    act = np.full(s["act_words"], -1, np.int32)     # NaN everywhere, so that a missing output is seen
    for i, at in enumerate(s["x_at"]):
        n = (s["k"] + 3) // 4 * 4
        act[at:at + n * COLS // 2] = 0
        for t in range(s["k"]):
            act[at + t * COLS // 2:at + (t + 1) * COLS // 2] = make_row([i, t]).view(np.int32)
    return act


def outputs(act, s, i):
    """phase i's results as bf16 [token row][output row of the matrix]"""
    r, at, k = s["rows"][i], s["y_at"][i], s["k"]
    return act[at:at + k * r // 2].view(bfloat16).reshape(k, r)


def verify(raws, act, s):
    """every output against numpy in float64, from the GGUF bytes. Raises ValueError; returns the share of outputs equal to the exact
    result rounded to bf16"""
    share = []
    for i, raw in enumerate(raws):
        x = quantize(act[s["x_at"][i]:][:s["k"] * COLS // 2].view(bfloat16).reshape(s["k"], COLS))
        got = outputs(act, s, i).astype(np.float64)
        for r in range(0, len(raw), CHUNK):
            b = raw[r:r + CHUNK].reshape(-1, 144)
            w = gguf.dequantize(b.reshape(-1), gguf.Q4_K).reshape(-1, COLS).astype(np.float64)
            _, dmin, _, mn, _ = gguf.q4k_fields(b)
            m = np.repeat((dmin[:, None] * mn).astype(np.float64), 32, 1).reshape(-1, COLS)
            want = x @ w.T
            # the core adds d T and -dmin M in f32: a few roundings of 2^-24 of these, which may cancel
            err = np.abs(x) @ (np.abs(w + m) + m).T * 2.0**-20
            ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(want), 1e-30))) - 7)
            g = got[:, r:r + CHUNK]
            bad = ~(np.abs(g - want) <= ulp / 2 + err)
            if bad.any():
                j = tuple(np.argwhere(bad)[0])
                raise ValueError(f"phase {i}, rows {r}+: {bad.sum()} of {bad.size} values wrong, first at {j}: got {g[j]}, want {want[j]}")
            share.append((g == want.astype(np.float32).astype(bfloat16).astype(np.float64)).mean())
    if min(share) < 0.95:
        raise ValueError(f"too many values off by one rounding step: {min(share)}")
    return round(float(np.mean(share)), 5)


def row_hashes(act, s):
    """per token row: hash of its results of all phases"""
    return [hashlib.sha256(b"".join(outputs(act, s, i)[t].tobytes() for i in range(len(s["rows"])))).hexdigest()[:16]
            for t in range(s["k"])]


# ---------------------------------------------------------------------------------------------------------------

class RunLog:
    """logs/probe-qwen-q4k-*.log: every NPU run, flushed to disk before it starts"""

    def __init__(self):
        (ROOT / "logs").mkdir(exist_ok=True)
        self.path = ROOT / "logs" / time.strftime(f"probe-qwen-q4k-%Y%m%d-%H%M%S-{os.getpid()}.log")

    def line(self, text):
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(f"{time.strftime('%H:%M:%S')} {text}\n")
            f.flush()
            os.fsync(f.fileno())


def passes(s, raws, act, run, repeats, smoke):
    """run(label) -> seconds, from inputs in act to outputs in act. Returns (times in ms without the first run, share, row hashes)"""
    name, start = f"qwen q4k k={s['k']} {s['part']}", make_inputs(s)
    act[:] = start
    dt = run(f"{name}, first run")
    try:
        share = verify(raws, act, s)
    except ValueError as e:
        pc.stop(1, f"WRONG DATA {name}: {e}")
    log(f"  data checked against numpy; share of results equal to the exact ones rounded to bf16: {share}")
    first, ts = act.copy(), []
    if smoke:
        pc.stop(0, f"SMOKE OK: one run completed in {dt * 1e3:.3f} ms, data correct")
    for rep in range(repeats):
        act[:] = start
        ts.append(run(f"{name}, timing {rep + 1}/{repeats}") * 1e3)
        if not np.array_equal(act, first):
            pc.stop(1, f"WRONG DATA {name}: repeat {rep + 1} differs from the first run")
    return ts, share, row_hashes(first, s)


def fill_weights(w, raws, s):
    for at, raw in zip(s["w_at"], raws):
        o = objects(raw)
        w[at:at + o.size // 4] = np.ascontiguousarray(o).reshape(-1).view(np.int32)


def child(k, part, weights, repeats, smoke):
    pc.memory_guard()
    mode = pc.require_default_mode()
    xclbin, words, sizes = prepare(k, part)
    s, raws = shape(k, part), make_weights(part, weights)
    try:
        npu_lock.acquire()          # held until this process ends
    except npu_lock.NPUBusy as e:
        pc.stop(2, str(e))
    npu = pc.Npu(xclbin, sizes)
    w, act = (h.view(np.int32) for h in npu.host)
    fill_weights(w, raws, s)
    npu.to_device(0)
    npu.load_stream(words)
    runlog = RunLog()
    log(f"run log: {runlog.path}")

    def run(label):
        npu.to_device(1)
        runlog.line(f"RUN {npu.runs + 1}: {label}, {weights} weights")
        dt = npu.run(label)
        runlog.line(f"  done {dt * 1e3:.3f} ms")
        npu.from_device(1)
        return dt

    ts, share, hashes = passes(s, raws, act, run, repeats, smoke)
    mb = s["times"] * s["w_words"] * 4 / 1e6
    med = float(np.median(ts))
    res = dict(k=k, part=part, weights=weights, npu_power_mode=mode, repeats=repeats, min_ms=round(min(ts), 3), median_ms=round(med, 3),
               max_ms=round(max(ts), 3), times_ms=[round(t, 3) for t in ts], weight_mb=round(mb, 1), weight_gbs=round(mb / med, 2),
               equal_share=share, row_hashes=hashes, data_check="ok", source=pc.source_tag(*SOURCES),
               written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    log(f"RESULT qwen q4k k={k} {part}: {res['median_ms']} ms median ({res['min_ms']} min, {res['max_ms']} max), weights at "
        f"{res['weight_gbs']} GB/s, data correct")
    pc.write_result(f"probe-qwen-q4k-{part}-k{k}.json", res)
    pc.stop(0, f"done qwen q4k k={k} {part}")


def emulate(k, part, weights):
    """the first run and one repeat with the kernel code on the CPU; returns the row hashes"""
    sys.path.insert(0, str(ROOT / "tests" / "aie_emu"))
    import host
    _, words, _ = prepare(k, part)
    s, raws = shape(k, part), make_weights(part, weights)
    w, act = np.empty(s["w_words"], np.int32), np.empty(s["act_words"], np.int32)
    fill_weights(w, raws, s)
    units = [*s["units"], 0][:2]
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:  # Windows keeps the loaded DLL
        lane_run = host.build(Path(tmp), str(EMU), f"qk{k}{units[1]}", QK_K=k, QK_U0=units[0], QK_U1=units[1])

        def run(label):
            host.execute(words, [w, act], lane_run, OBJ, k * 32)
            return 0.0

        _, share, hashes = passes(s, raws, act, run, 1, False)
    log(f"EMULATION ok: k={k} {part}, {weights} weights")
    return hashes


def differing(h):
    """h: {k: row hashes}. A row's results must not depend on k"""
    big = h[max(h)]
    return [f"k={k}: rows differ from k={max(h)}" for k in h if h[k] != big[:k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--parts", default="gate,layer,deep")
    ap.add_argument("--weights", default="random", choices=("random", "model"))
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--compile-only", action="store_true", help="build and check; no NPU use")
    ap.add_argument("--emulate", action="store_true", help="the kernel code on the CPU; no NPU use")
    ap.add_argument("--smoke", action="store_true", help="one single NPU run (first k, first part), then stop")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    ks, parts = [int(k) for k in a.ks.split(",")], a.parts.split(",")
    if set(ks) - set(KS) or set(parts) - set(PARTS) or a.repeats < 1:
        ap.error(f"--ks from {KS}, --parts from {PARTS}, --repeats at least 1")
    if a.child:
        child(ks[0], parts[0], a.weights, a.repeats, a.smoke)
    hashes = {}
    if a.emulate:
        for p in parts:
            hashes[p] = {k: emulate(k, p, a.weights) for k in ks}
    else:
        todo = [(k, p) for p in parts for k in ks][:1 if a.smoke else None]
        for k, p in todo:  # everything is compiled and checked before the first run
            prepare(k, p)
        if a.compile_only:
            return 0
        for k, p in todo:
            rc = pc.supervise(__file__, ["--child", "--ks", str(k), "--parts", p, "--weights", a.weights, "--repeats", str(a.repeats)]
                              + ["--smoke"] * a.smoke, 180)
            if rc:
                log(f"stopped at k={k} {p}, exit {rc}")
                return rc
        if a.smoke:
            return 0
        for k, p in todo:
            r = json.loads((ROOT / "results" / f"probe-qwen-q4k-{p}-k{k}.json").read_text(encoding="utf-8"))
            hashes.setdefault(p, {})[k] = r["row_hashes"]
    for p, h in hashes.items():
        bad = differing(h)
        log(f"rows independent of k ({p}): {'yes' if not bad else 'NO: ' + '; '.join(bad)}")
        if bad:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
