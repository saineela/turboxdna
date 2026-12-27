"""Task 4: time of one matrix pass that checks k rows (tokens) per read of the weights, k = 1, 2, 4, 8.

  scripts\\py.cmd kernels\\probe_krow.py [--compile-only | --smoke] [--ks 1,2,4,8] [--parts layer,full]

Shapes, weight format (int4, one bf16 scale per row and 128 inputs) and lanes are those of Llama 3.2 1B in our engine:
8 weight streams, 2 cores each, every core computes its 32 rows of each 64-row panel for all k token rows.
  layer  one layer: q|k|v (3072 x 2048), o (2048 x 2048), gate|up with SiLU (16384 x 2048), down (2048 x 8192)
  full   16 such layers and the LM head (128,000 of its 128,256 rows) in one NPU run: every weight byte of a real pass
The results of each matrix go to RAM and are read back as the next one's input, as in the engine; the last down
projection's output, the hidden state of every row, ends in a host buffer. Not in it: attention (o reads a fixed host
buffer), residual and norms (q|k|v and gate|up read the previous output as it is), and all host work.

Weights and inputs are random. Two sets of layer weights alternate. After the first run every output of the last two
layers and of the LM head is compared with numpy; every later run must repeat it bit for bit. A row's result must not
depend on k: the parent compares hashes of row 0, 1, .. between the k values.

Layout and FIFO structure follow phoenix-npu-llm src/gen_design.py (Apache-2.0 WITH LLVM-exception). Differences: the
residual stream is not kept in the cores and the down projection adds its 4 input slices in place; that is what makes
room for 8 rows (60,248 of 65,536 bytes per core).
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

import probe_common as pc
from probe_common import ROOT, log
from ngpu.gate import source_tag  # noqa: E402  (ROOT is on the path since probe_common)

SRC = Path(__file__).resolve().with_name("probe_krow.cc")
KS, PARTS = (1, 2, 4, 8), ("layer", "full")
LANES, OBJ = 8, 2112                    # weight streams; 32-bit words per weight object
LM_PANELS = 250                         # LM head panels of 64 rows per lane
PANELS = dict(qkv=6, o=4, w13=32)       # per lane; each panel is 8 objects (2048 inputs)
W2_PANELS, SLICES = 4, 4                # down projection: 4 panels, 4 slices of 2048 inputs
OFF = dict(qkv=0, o=48, w13=80, w2=336)  # first object of each matrix within a lane's 464 objects of a layer
LAYER_OBJS = 464
SETS = 2                                # different layers in RAM; layer i uses set i % 2


def shape(k, part):
    """word offsets and sizes of the two host buffers"""
    rows = 2 * ((k + 1) // 2)           # rows are read in pairs; for k = 1 row 1 stays zero
    s = dict(k=k, rows=rows, layers=16 if part == "full" else 1, lm=part == "full")
    region = (rows + 1) * 1024          # rows x 2048 bf16, plus the padding of the last input object
    at = 0
    for name, size in (("AP", region), ("F", region), ("QKV", rows * 2048), ("O", region),
                       ("M", (SLICES * rows + 1) * 1024)):
        s[name] = (at, size)            # each region but AP exists twice, for even and odd layers
        at += size * (1 if name == "AP" else 2)
    s["LOG"] = (at, 0)
    s["act_words"] = at + (LANES * LM_PANELS * k * 64 if s["lm"] else 0)
    s["sets"] = min(SETS, s["layers"])
    s["lm_at"] = s["sets"] * LANES * LAYER_OBJS * OBJ
    s["w_words"] = s["lm_at"] + (LANES * LM_PANELS * 8 * OBJ if s["lm"] else 0)
    return s


def w_off(layer, lane, matrix):
    return ((layer % SETS) * LANES * LAYER_OBJS + lane * LAYER_OBJS + OFF[matrix]) * OBJ


def make_design():
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, CompileTime, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.iron.kernels._common import _make_extern
    from aie.utils import config

    @iron.jit
    def probe_krow(W: In, ACT: InOut, *, k: CompileTime[int], part: CompileTime[str], tag: CompileTime[str]):
        s = shape(k, part)
        np_, wn, an = s["rows"] // 2, s["w_words"], s["act_words"]

        def arr(n, t=np.int32):
            return np.ndarray[(n,), np.dtype[t]]

        obj_ty, half_ty, out_ty = arr(OBJ), arr(k * 16), arr(k * 32)
        x_ty, sc_ty, part_ty = arr(np_ * 8192, np.int8), arr(np_ * 16), arr(np_ * 256, np.float32)
        c_ty, stage_ty, st_ty = arr(np_ * 128), arr(k * 32), arr(16)
        flags = [f"-I{config.aie_kernels_dir()}", f"-DKR_K={k}", f"-DKR_LAYERS={s['layers']}", f"-DKR_LM={int(s['lm'])}"]

        def ext(name, types):
            return _make_extern(name, SRC, types, compile_flags=flags, object_file_name=f"probe_krow_{part}{k}_{tag}.o")

        kernels = [ext("kr_phase", [st_ty]), ext("kr_in", [obj_ty, x_ty, sc_ty, st_ty]), ext("kr_zero", [part_ty, st_ty]),
                   ext("kr_tile", [obj_ty, x_ty, sc_ty, part_ty, c_ty, st_ty, np.int32]),
                   ext("kr_fin", [part_ty, stage_ty, st_ty]), ext("kr_out", [stage_ty, half_ty, st_ty])]

        def make_core(hh):
            def core(fin, fout, kphase, kin, kzero, ktile, kfin, kout, x, sc, sums, c, stage, st):
                kphase(st)
                for _ in range_(st[0]):
                    e = fin.acquire(1)
                    kin(e, x, sc, st)
                    fin.release(1)
                for _ in range_(st[1]):
                    for _ in range_(st[2]):
                        kzero(sums, st)
                        for _ in range_(8):
                            e = fin.acquire(1)
                            ktile(e, x, sc, sums, c, st, hh)
                            fin.release(1)
                        kfin(sums, stage, st)
                    for _ in range_(st[3]):
                        o = fout.acquire(1)
                        kout(stage, o, st)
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
                bufs = [Buffer(t, name=f"{n}{l}_{hh}") for n, t in
                        (("x", x_ty), ("sc", sc_ty), ("sums", part_ty), ("c", c_ty), ("stage", stage_ty))]
                bufs.append(Buffer(st_ty, initial_value=np.zeros(16, dtype=np.int32), name=f"st{l}_{hh}"))
                workers.append(Worker(make_core(hh), [ins[hh], halves[hh].prod(), *kernels, *bufs],
                                      tile=Tile(col, rows[hh]), stack_size=0x800, dynamic_objfifo_lowering=True))

        def xin(at):            # an input region: pairs of rows, one object each
            return TensorAccessPattern((an,), at, [1, np_, 33, 64], [0, 2048, 64, 1])

        def weights(at, n):     # n consecutive objects
            return TensorAccessPattern((wn,), at, [1, n, 33, 64], [0, OBJ, 64, 1])

        def rows_out(at, units, stride):  # units of [core][row][32 bf16] -> one line per row, `stride` words apart
            return TensorAccessPattern((an,), at, [units, 2, k, 16], [32, 16, stride, 1])

        def seq(W, ACT, prods, conses):
            def at(name, parity=0):
                return s[name][0] + s[name][1] * parity

            def matrix(x_at, w_at, objs, out):
                tg = TaskGroup()
                for l, c in enumerate(conses):
                    c.drain(ACT, tap=out(l), wait=True, group=tg)
                for l, p in enumerate(prods):
                    p.fill(ACT, tap=xin(x_at), group=tg)
                    p.fill(W, tap=weights(w_at(l), objs), group=tg)
                tg.finish()

            for i in range(s["layers"]):
                b = i % 2
                matrix(at("F", b), lambda l: w_off(i, l, "qkv"), 48, lambda l: rows_out(at("QKV", b) + l * 192, 6, 2048))
                matrix(at("AP"), lambda l: w_off(i, l, "o"), 32, lambda l: rows_out(at("O", b) + l * 128, 4, 1024))
                matrix(at("O", b), lambda l: w_off(i, l, "w13"), 256,
                       lambda l: rows_out(at("M", b) + l // 2 * s["rows"] * 1024 + l % 2 * 512, 16, 1024))
                # the down projection: the cores send nothing before the last slice, so the first two slices end with a
                # wait for their weights to be sent (at most 4 transfers per channel are then queued)
                for part2 in range(2):
                    tg = TaskGroup()
                    if part2:
                        for l, c in enumerate(conses):
                            c.drain(ACT, tap=rows_out(at("F", 1 - b) + l * 128, 4, 1024), wait=True, group=tg)
                    for l, p in enumerate(prods):
                        for h in (2 * part2, 2 * part2 + 1):
                            p.fill(ACT, tap=xin(at("M", b) + h * s["rows"] * 1024), group=tg)
                            p.fill(W, tap=weights(w_off(i, l, "w2") + h * 32 * OBJ, 32), wait=h == 1, group=tg)
                    tg.finish()
            if s["lm"]:
                n = LM_PANELS * 8
                matrix(at("F", s["layers"] % 2), lambda l: s["lm_at"] + l * n * OBJ, n,
                       lambda l: TensorAccessPattern((an,), at("LOG") + l * LM_PANELS * k * 64, [1, LM_PANELS, k, 64],
                                                     [0, k * 64, 64, 1]))

        rt = Runtime(seq, [arr(wn), arr(an), prods, conses])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return probe_krow


def prepare(k, part):
    """Compile and statically check one design: (xclbin, instruction words, bytes per argument)"""
    pc.use_npu1()
    s, i32 = shape(k, part), np.dtype[np.int32]
    kernel = pc.build(make_design().specialize(W=np.ndarray[(s["w_words"],), i32], ACT=np.ndarray[(s["act_words"],), i32],
                                               k=k, part=part, tag=pc.source_tag(__file__, SRC)))
    words, sizes = kernel.instructions(), (s["w_words"] * 4, s["act_words"] * 4)
    bad, info = pc.check_stream(words, sizes)
    # exactly what the cores take and give per lane: 464 weight objects and 7 inputs a layer, 30 output units
    taken = s["layers"] * (LAYER_OBJS + 7 * s["rows"] // 2) + s["lm"] * (LM_PANELS * 8 + s["rows"] // 2)
    given = s["layers"] * (6 + 4 + 16 + 4) + s["lm"] * LM_PANELS * 2
    bad += pc.require_words(info, "MM2S", taken * OBJ, LANES) + pc.require_words(info, "S2MM", given * k * 32, LANES)
    bad += pc.check_cores(kernel)
    pc.enforce(bad, f"krow k={k} {part}")
    log(f"BUILT krow k={k} {part}: static check ok, at most {info['max_pending']} transfer(s) pending per channel, "
        f"{len(words) * 4 // 1024} KB of instructions")
    return kernel.xclbin_path, words, sizes


# ---------------------------------------------------------------------------------------------------------------
# Test data and the numpy reference (no NPU; also used by tests/test_krow_kernel.py)

def fill_weights(w, seed):
    """random int4 weights and scales into objects of [2 groups][2 halves][2048 bytes | 32 bf16]"""
    rng = np.random.default_rng(seed)
    o = w.view(np.uint8).reshape(-1, 2112)
    for i in range(0, len(o), 65536):   # in parts: little extra RAM
        p = o[i:i + 65536]
        p[:, :2048] = np.frombuffer(rng.bytes(len(p) * 2048), dtype=np.uint8).reshape(-1, 2048)
        p[:, 2048:] = rng.uniform(0.005, 0.02, (len(p), 32)).astype(np.float32).astype(bfloat16).view(np.uint8)


def make_row(seed, n=2048):
    """one row of bf16 inputs with the quantizer's special cases: the largest mantissa (q = +-32640), a zero group"""
    x = np.random.default_rng(seed).standard_normal(n)
    x[128:256] = 0
    x[300], x[400] = 3.984375, -7.96875
    return x.astype(np.float32).astype(bfloat16)


def decode_weights(objs):
    """[panels][8 objects of 8448 bytes] -> real weights [panels][core][32 rows][2048 inputs], float64"""
    o = objs.reshape(-1, 8, 2, 2, 2112)
    b = o[..., :2048].reshape(*o.shape[:4], 4, 16, 8, 4)                # 8 rows, 8 inputs, input, 2 rows per byte
    nib = np.stack([b & 15, b >> 4], -1).reshape(*b.shape[:-1], 8).astype(np.int8)
    q = np.where(nib > 7, nib - 16, nib)                                # [P][obj][g][hh][nb][kb][k][n]
    sc = o[..., 2048:].copy().view(bfloat16).astype(np.float64)         # [P][obj][g][hh][32]
    q = q.transpose(0, 3, 4, 7, 1, 2, 5, 6).reshape(len(o), 2, 32, 8, 2, 128)
    return (q * sc.transpose(0, 3, 4, 1, 2)[..., None]).reshape(len(o), 2, 32, 2048)


def quantize(x):
    """what the cores make of bf16 rows [..][2048]: int16 steps of a power of two per 128 values"""
    g = x.astype(np.float64).reshape(*x.shape[:-1], -1, 128)
    top = np.abs(g).max(-1, keepdims=True)
    e = np.floor(np.log2(np.where(top > 0, top, 1.0)))
    step = np.exp2(e - 14)
    return np.where(top > 0, np.minimum(np.rint(g / step), 32639) * step, 0).reshape(x.shape)


def row_sums(objs, x):
    """(sums, their error bound) as [token row][panel][core][32]; the cores keep 16 bits of each group's sum"""
    w, q = decode_weights(objs), quantize(x)
    return np.einsum("phrk,tk->tphr", w, q, optimize=True), np.einsum("phrk,tk->tphr", abs(w), abs(q), optimize=True) * 2.0**-15


def to_bf(v):
    return v.astype(np.float32).astype(bfloat16)


def check_bf(name, got, want, err):
    """got (bf16) must be want rounded to bf16, or its neighbour where err allows. Returns the share of equal values"""
    ulp = np.exp2(np.floor(np.log2(np.maximum(np.abs(want), 1e-30))) - 7)
    bad = ~(np.abs(got.astype(np.float64) - want) <= ulp * 0.5 + err)
    if bad.any():
        i = tuple(np.argwhere(bad)[0])
        raise ValueError(f"{name}: {bad.sum()} of {bad.size} values wrong, first at {i}: got {got[i]}, want {want[i]}")
    return float((got == to_bf(want)).mean())


def silu_want(s, err):
    """gate rows 0-15, up rows 16-31 of each core and panel -> (products, error bound), [t][panel][core][16]"""
    a, b = to_bf(s[..., :16]).astype(np.float64), to_bf(s[..., 16:]).astype(np.float64)
    sg = 1 / (1 + np.exp(-np.maximum(a, -80.0)))
    r = to_bf(a * sg).astype(np.float64) * b
    # the sums' own rounding can move a and b by one step of 2^-7, and silu's relative slope is at most 1 + |a|
    return r, np.abs(r) * 2.0**-7 * (3 + np.abs(a)) + err[..., :16] * np.abs(b) + err[..., 16:] * np.abs(a)


def bf_rows(act, at, k, stride, width):
    return np.stack([act[at + t * stride:at + t * stride + width // 2] for t in range(k)]).view(bfloat16)


def lane_weights(w, at, objs):
    return w[at:at + objs * OBJ].view(np.uint8)


def verify(w, act, s):
    """every output of the last two layers (the last layer only for one) and of the LM head against numpy, each from the
    input the NPU itself read. Raises ValueError; returns {matrix: share of values equal to numpy's rounding}"""
    k, share = s["k"], {}

    def region(name, b, width=2048, stride=1024, slice_=0):
        return bf_rows(act, s[name][0] + s[name][1] * b + slice_ * s["rows"] * 1024, k, stride, width)

    ap = bf_rows(act, s["AP"][0], k, 1024, 2048)
    for i in range(max(0, s["layers"] - 2), s["layers"]):
        b = i % 2
        m = np.concatenate([region("M", b, slice_=h) for h in range(SLICES)], 1)
        got = dict(qkv=region("QKV", b, 3072, 2048), o=region("O", b), w13=m, w2=region("F", 1 - b))
        # the first of the two layers read a hidden state that the second has overwritten since
        for name in ("qkv", "o", "w13", "w2") if i == s["layers"] - 1 else ("o", "w13", "w2"):
            for l in range(LANES):
                at = w_off(i, l, name)
                if name == "w2":
                    parts = [row_sums(lane_weights(w, at + h * 32 * OBJ, 32), m[:, h * 2048:(h + 1) * 2048]) for h in range(SLICES)]
                    v, e = sum(p[0] for p in parts), sum(p[1] for p in parts)
                else:
                    v, e = row_sums(lane_weights(w, at, PANELS[name] * 8), dict(qkv=region("F", b), o=ap, w13=got["o"])[name])
                if name == "w13":  # unit u holds panel 2u's 16 values, then panel 2u + 1's, per core
                    v, e = (z.reshape(k, 16, 2, 2, 16).transpose(0, 1, 3, 2, 4) for z in silu_want(v, e))
                v, e = v.reshape(k, -1), e.reshape(k, -1)
                n = v.shape[1]
                share[name] = min(share.get(name, 1), check_bf(f"layer {i} {name} lane {l}", got[name][:, l * n:(l + 1) * n], v, e))
    if s["lm"]:
        x = region("F", s["layers"] % 2)
        logits = lm_rows(act, s)
        for l in range(LANES):
            for p in range(0, LM_PANELS, 25):
                v, e = row_sums(lane_weights(w, s["lm_at"] + (l * LM_PANELS + p) * 8 * OBJ, 200), x)
                got = logits[:, l, p:p + 25]
                bad = ~(np.abs(got - v) <= e + np.abs(v) * 2.0**-20)
                if bad.any():
                    j = tuple(np.argwhere(bad)[0])
                    raise ValueError(f"LM head lane {l} panel {p}+: {bad.sum()} values wrong, first at {j}: got {got[j]}, want {v[j]}")
        share["lm"] = 1.0
    if min(share.values()) < 0.95:
        raise ValueError(f"too many values off by one rounding step: {share}")
    return {n: round(v, 5) for n, v in share.items()}


def lm_rows(act, s):
    """the LM head's stream -> f32 [token row][lane][panel][core][32]"""
    k = s["k"]
    a = act[s["LOG"][0]:].view(np.float32).reshape(LANES, LM_PANELS, 2, 2, k * 16)
    return a.transpose(0, 1, 3, 2, 4).reshape(LANES, LM_PANELS, 2, k, 32).transpose(3, 0, 1, 2, 4)


def make_inputs(s):
    act = np.full(s["act_words"], -1, dtype=np.int32)  # NaN everywhere, so that a missing output is seen
    for j, name in enumerate(("AP", "F")):
        for t in range(s["rows"]):
            at = s[name][0] + t * 1024
            act[at:at + 1024] = make_row([j, t]).view(np.int32) if t < s["k"] else 0
    if s["k"] == 1:  # the unused second row of every region read as an input
        for name, slices in (("F", 1), ("O", 1), ("M", SLICES)):
            for b in range(2):
                for h in range(slices):
                    at = s[name][0] + s[name][1] * b + (h * 2 + 1) * 1024
                    act[at:at + 1024] = 0
    return act


def row_hashes(act, s):
    """per token row: hash of its final hidden state and logits"""
    f = bf_rows(act, s["F"][0] + s["F"][1] * (s["layers"] % 2), s["k"], 1024, 2048)
    out = []
    for t in range(s["k"]):
        h = hashlib.sha256(f[t].tobytes())
        if s["lm"]:
            h.update(lm_rows(act, s)[t].tobytes())
        out.append(h.hexdigest()[:16])
    return out


# ---------------------------------------------------------------------------------------------------------------

def child(k, part, repeats, smoke):
    pc.memory_guard()
    mode = pc.require_default_mode()
    xclbin, words, sizes = prepare(k, part)
    s = shape(k, part)
    npu = pc.Npu(xclbin, sizes)
    w, act = (h.view(np.int32) for h in npu.host)
    fill_weights(w, 1)
    npu.to_device(0)
    npu.load_stream(words)
    start = make_inputs(s)
    first, ts, reads = None, [], []
    for rep in range(1 if smoke else repeats + 1):
        act[:] = start
        npu.to_device(1)
        dt = npu.run(f"krow k={k} {part}, {'first run' if rep == 0 else f'timing {rep}/{repeats}'}")
        t0 = time.perf_counter()
        npu.from_device(1)
        bf_rows(act, s["F"][0] + s["F"][1] * (s["layers"] % 2), k, 1024, 2048).copy()
        reads.append(time.perf_counter() - t0)
        if first is None:
            first = act.copy()
            try:
                share = verify(w, first, s)
            except ValueError as e:
                pc.stop(1, f"WRONG DATA krow k={k} {part}: {e}")
            log(f"  data checked against numpy; share of bf16 values equal to its rounding: {share}")
        elif not np.array_equal(act, first):
            pc.stop(1, f"WRONG DATA krow k={k} {part}: run {rep} differs from the first run")
        else:
            ts.append(dt)
    if smoke:
        pc.stop(0, f"SMOKE OK: one run completed in {dt * 1e3:.3f} ms, data correct")
    ms = sorted(t * 1e3 for t in ts)
    mb = (s["layers"] * LAYER_OBJS + s["lm"] * LM_PANELS * 8) * LANES * OBJ * 4 / 1e6
    res = dict(k=k, part=part, npu_power_mode=mode, repeats=repeats, min_ms=round(ms[0], 3), median_ms=round(float(np.median(ms)), 3),
               max_ms=round(ms[-1], 3), weight_mb=round(mb, 1), weight_gbs=round(mb / np.median(ms), 2),
               host_read_ms=round(float(np.median(reads)) * 1e3, 3), equal_share=share, row_hashes=row_hashes(first, s), data_check="ok",
               source=source_tag(), written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    log(f"RESULT krow k={k} {part}: {res['median_ms']} ms median ({res['min_ms']} min, {res['max_ms']} max), weights at "
        f"{res['weight_gbs']} GB/s, data correct")
    pc.write_result(f"probe-krow-{part}-k{k}.json", res)
    pc.stop(0, f"done krow k={k} {part}")


def same_rows(ks, part):
    """a row's results must not depend on k"""
    h = {k: json.loads((ROOT / "results" / f"probe-krow-{part}-k{k}.json").read_text())["row_hashes"] for k in ks}
    big = h[max(ks)]
    return [f"k={k}: rows differ from k={max(ks)}" for k in ks if h[k] != big[:k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--parts", default="layer,full")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--compile-only", action="store_true", help="build and check; no NPU use")
    ap.add_argument("--smoke", action="store_true", help="one single NPU run (first k, first part), then stop")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    ks, parts = [int(k) for k in a.ks.split(",")], a.parts.split(",")
    if set(ks) - set(KS) or set(parts) - set(PARTS) or a.repeats < 1:
        ap.error(f"--ks from {KS}, --parts from {PARTS}, --repeats at least 1")
    if a.child:
        child(ks[0], parts[0], a.repeats, a.smoke)
    todo = [(k, p) for p in parts for k in ks][:1 if a.smoke else None]
    for k, p in todo:  # everything is compiled and checked before the first run
        prepare(k, p)
    if a.compile_only:
        return 0
    for k, p in todo:
        rc = pc.supervise(__file__, ["--child", "--ks", str(k), "--parts", p, "--repeats", str(a.repeats)] + ["--smoke"] * a.smoke, 180)
        if rc:
            log(f"stopped at k={k} {p}, exit {rc}")
            return rc
    if a.smoke:
        return 0
    for p in parts:
        bad = same_rows(ks, p)
        log(f"rows independent of k ({p}): {'yes' if not bad else 'NO: ' + '; '.join(bad)}")
        if bad:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
