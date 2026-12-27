"""Measurement E of docs/superpowers/research/pass-time.md: attention for 8 token rows in one phase, the KV cache read once.

  scripts\\py.cmd kernels\\probe_att.py [--compile-only | --smoke] [--ks 1,2,4,8] [--parts layer,full] [--positions 500,508]

Shapes of Llama 3.2 1B: 8 KV heads of 64 (one per lane), 32 query heads (2 per core), 32 cached positions per object, 4,096
positions of cache per layer. The cache, the RoPE table format and the lanes are those of our engine; q|k|v is read and the
output written in the layout of kernels/probe_krow.py, whose o projection takes it as it is.
  layer  the attention of one layer
  full   that of 16 layers, each with its own cache, in one NPU run: all attention of one pass
Not in it: the matrices before and after, and all host work.

Data are random; the cache behind the last position holds NaN, so a wrong mask cannot stay unseen. For each position the 8 rows
behind it are computed k at a time, each pass finding the keys and values of the earlier ones in the cache as in decoding.
Every output is compared with numpy, and the hash of a row must be the same for every k: 8 rows in one pass must give bit for
bit what one row per pass gives. Then the first pass is repeated for the timing; each repeat must give the same bits.

FIFO structure, transfer patterns and cache layout follow phoenix-npu-llm src/gen_design.py (Apache-2.0 WITH LLVM-exception).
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
from probe_krow import LANES, OBJ, check_bf, to_bf

HERE = Path(__file__).resolve().parent
SRC = HERE / "probe_att.cc"
SOURCES = (HERE / "probe_att.py", SRC, HERE / "probe_krow.cc")
KS, PARTS = (1, 2, 4, 8), ("layer", "full")
ROWS = 8            # token rows compared between the k values
TMAX = 4096         # cache positions per layer (gen_spec.Tune tmax)
HD, QH = 64, 4      # head size; query heads per KV head
PAD = 11            # rows an object of q|k|v spans in RAM: 11 x 192 words = one object; the last ones are not used
KV_LAYER = LANES * TMAX * HD   # words: [KV head][position][k 64 | v 64] bf16


def shape(k, part):
    """word offsets and sizes of the two host buffers"""
    n = 16 if part == "full" else 1
    s = dict(k=k, layers=n, PAR=(0, OBJ), QKV=(OBJ, PAD * 2048), AP=(OBJ + n * PAD * 2048, k * 1024))
    s["act_words"] = s["AP"][0] + n * k * 1024
    s["kv_words"] = n * KV_LAYER + OBJ  # the last object's 64 words of padding are read behind the cache
    return s


def objects(t, k):
    """cache objects read for k rows after t positions; ka_in in probe_att.cc computes the same number"""
    return (t + k + 31) // 32


def make_design():
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import Buffer, CompileTime, DispatchTime, In, InOut, ObjectFifo, Program, Runtime, TaskGroup, Worker
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile
    from aie.iron.kernels._common import _make_extern
    from aie.utils import config

    I32 = DispatchTime[np.int32]

    @iron.jit
    def probe_att(ACT: InOut, KV: InOut, *, T: I32, NB: I32, k: CompileTime[int], part: CompileTime[str], tag: CompileTime[str]):
        s = shape(k, part)
        an, kn = s["act_words"], s["kv_words"]

        def arr(n, t=np.int32):
            return np.ndarray[(n,), np.dtype[t]]

        obj_ty, half_ty, out_ty = arr(OBJ), arr(k * 16), arr(k * 32)
        x_ty, st_ty = arr((k + 1) // 2 * 8192, np.int8), arr(16)
        flags = [f"-I{config.aie_kernels_dir()}", f"-I{HERE}", f"-DKR_K={k}", f"-DKR_LAYERS={s['layers']}", "-DKR_LM=0"]

        def ext(name, types):
            return _make_extern(name, SRC, types, compile_flags=flags, object_file_name=f"probe_att_{part}{k}_{tag}.o")

        kernels = [ext("ka_phase", [st_ty]), ext("ka_in", [obj_ty, x_ty, st_ty, np.int32]), ext("ka_blk", [obj_ty, x_ty, st_ty]),
                   ext("ka_end", [x_ty]), ext("ka_out", [x_ty, half_ty, st_ty, np.int32])]

        def make_core(hh):
            def core(fin, fout, kphase, kin, kblk, kend, kout, x, st):
                kphase(st)
                for _ in range_(st[0]):
                    e = fin.acquire(1)
                    kin(e, x, st, hh)
                    fin.release(1)
                for _ in range_(st[14]):
                    e = fin.acquire(1)
                    kblk(e, x, st)
                    fin.release(1)
                kend(x)
                for _ in range_(st[3]):
                    o = fout.acquire(1)
                    kout(x, o, st, hh)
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
                bufs = [Buffer(x_ty, name=f"x{l}_{hh}"),
                        Buffer(st_ty, initial_value=np.zeros(16, dtype=np.int32), name=f"st{l}_{hh}")]
                workers.append(Worker(make_core(hh), [ins[hh], halves[hh].prod(), *kernels, *bufs],
                                      tile=Tile(col, rows[hh]), stack_size=0x800, dynamic_objfifo_lowering=True))

        def seq(ACT, KV, T, NB, prods, conses):
            for i in range(s["layers"]):
                tg = TaskGroup()
                for l in range(LANES):
                    head = i * KV_LAYER + l * TMAX * HD  # the lane's KV head in the cache
                    # units of [core][row][32 bf16]: 4 for the heads' outputs, then 2 for k (core 0) and v (core 1)
                    conses[l].drain(ACT, tap=TensorAccessPattern((an,), s["AP"][0] + i * k * 1024 + l * 128, [4, 2, k, 16],
                                                                 [16, 64, 1024, 1]), wait=True, group=tg)
                    conses[l].drain(KV, tap=TensorAccessPattern((kn,), head + T * HD, [2, 2, k, 16], [16, 32, HD, 1]),
                                    wait=True, group=tg)
                for l in range(LANES):
                    prods[l].fill(ACT, tap=TensorAccessPattern((an,), s["PAR"][0], [1, 1, 33, 64], [0, 0, 64, 1]), group=tg)
                    prods[l].fill(ACT, tap=TensorAccessPattern((an,), s["QKV"][0] + i * PAD * 2048 + l * 192, [1, 1, PAD, 192],
                                                               [0, 0, 2048, 1]), group=tg)
                    prods[l].fill(KV, tap=TensorAccessPattern((kn,), i * KV_LAYER + l * TMAX * HD, [1, NB, 33, 64],
                                                              [0, 32 * HD, 64, 1]), group=tg)
                tg.finish()

        rt = Runtime(seq, [arr(an), arr(kn), T, NB, prods, conses])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return probe_att


def prepare(k, part, positions):
    """Compile one design and check the stream of every position: (xclbin, {position: instruction words}, bytes per argument)"""
    pc.use_npu1()
    s, i32 = shape(k, part), np.dtype[np.int32]
    kernel = pc.build(make_design().specialize(ACT=np.ndarray[(s["act_words"],), i32], KV=np.ndarray[(s["kv_words"],), i32],
                                               k=k, part=part, tag=pc.source_tag(*SOURCES)))
    pc.enforce(pc.check_cores(kernel), f"att k={k} {part} cores")
    sizes, streams, worst = (s["act_words"] * 4, s["kv_words"] * 4), {}, 0
    for t in positions:
        what = f"att k={k} {part} position {t}"
        if not 0 <= t <= TMAX - k:
            pc.stop(2, f"{what}: outside the cache")
        nb = objects(t, k)
        words = streams[t] = kernel.instructions(T=t, NB=nb)
        bad, info = pc.check_stream(words, sizes)
        # what the cores take and give per lane; they compute the number of cache objects from the position they are given
        bad += pc.require_words(info, "MM2S", s["layers"] * (2 + nb) * OBJ, LANES)
        bad += pc.require_words(info, "S2MM", s["layers"] * 6 * k * 32, LANES)
        pc.enforce(bad, what)
        worst = max(worst, info["max_pending"])
    log(f"BUILT att k={k} {part}: static check of {len(streams)} stream(s) ok, at most {worst} transfer(s) pending per channel")
    return kernel.xclbin_path, streams, sizes


# ---------------------------------------------------------------------------------------------------------------
# Test data and the numpy reference (no NPU; also used by tests/test_att_kernel.py)

def rope_table(positions):
    """[positions][cos_hi cos_lo sin_hi sin_lo] of 32 bf16 each, the format of gen_engine.rope_table (no frequency scaling)"""
    a = np.outer(np.asarray(positions, np.float64), 500000.0 ** (-np.arange(0, HD, 2) / HD))
    parts = []
    for v in (np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)):
        hi = v.astype(bfloat16)
        parts += [hi, (v - hi.astype(np.float32)).astype(bfloat16)]
    return np.concatenate(parts, 1)


def make_data(s, t):
    """random q|k|v for ROWS rows [layer][row][KV head][q of 4 heads, k, v][64] and the cache of the t positions before"""
    rng = np.random.default_rng([7, t])
    qkv = rng.standard_normal((s["layers"], ROWS, LANES, QH + 2, HD), np.float32)
    qkv[:, :, :, :QH] *= 2.5  # scores with a standard deviation of 2.5: neither flat nor a single position
    old = rng.standard_normal((s["layers"], LANES, t, 2, HD), np.float32)
    return dict(qkv=qkv.astype(bfloat16), old=old.astype(bfloat16))


def cache(kv, s):
    """the cache as [layer][KV head][position][k, v][64]"""
    return kv[:s["layers"] * KV_LAYER].view(bfloat16).reshape(s["layers"], LANES, TMAX, 2, HD)


def fill_cache(kv, s, data, t):
    kv[:] = -1  # NaN
    cache(kv, s)[:, :, :t] = data["old"]


def fill_act(act, s, data, t, r):
    """the inputs of the pass for the rows r .. r + k - 1 (positions t + r ..)"""
    k = s["k"]
    act[:] = -1
    act[0] = t + r
    act[32:32 + 64 * k] = rope_table(range(t + r, t + r + k)).reshape(-1).view(np.int32)
    at = act[s["QKV"][0]:s["AP"][0]].view(bfloat16).reshape(s["layers"], PAD, 4096)
    at[:, :k, :LANES * (QH + 2) * HD] = data["qkv"][:, r:r + k].reshape(s["layers"], k, -1)


def output(act, s):
    """[layer][row][query head][64]"""
    return act[s["AP"][0]:].view(bfloat16).reshape(s["layers"], s["k"], LANES * QH, HD)


def put_output(act, s, out):
    output(act, s)[:] = to_bf(out)


def rotate(x, positions):
    """RoPE of x [layer][row][head][64] in float64, with the table's own cos and sin"""
    c = rope_table(positions).astype(np.float64).reshape(len(positions), 4, HD // 2)
    cos, sin = (c[:, i] + c[:, i + 1] for i in (0, 2))
    cos, sin = cos[None, :, None], sin[None, :, None]
    a, b = x[..., :HD // 2].astype(np.float64), x[..., HD // 2:].astype(np.float64)
    return np.concatenate([a * cos - b * sin, b * cos + a * sin], -1)


def reference(kv, s, data, t, r, shift=0):
    """(outputs as the cores compute them, exact softmax attention, error bound), each [layer][row][query head][64].

    The cores round a weight to bf16 relative to the maximum of the blocks of 16 so far; the first result does the same, the
    second has no rounding. Either may differ from the cores by the rounding of the weights: 2^-8 of the sum of |weight x
    value|, more where a query element was itself rounded the other way. shift: positions too many in the mask (for tests)."""
    k, nl = s["k"], s["layers"]
    q = to_bf(rotate(data["qkv"][:, r:r + k, :, :QH].reshape(nl, k, LANES * QH, HD), range(t + r, t + r + k))).astype(np.float64)
    q = q.reshape(nl, k, LANES, QH, HD) / 8
    c = cache(kv, s)
    outs, exact, errs = [], [], []
    for i in range(k):
        n = t + r + i + 1 + shift
        ck, cv = (c[:, :, :n, j].astype(np.float64) for j in (0, 1))
        sc = np.einsum("lheo,lhpo->lhep", q[:, i], ck, optimize=True)
        m, den = np.full(sc.shape[:3], -np.inf), np.zeros(sc.shape[:3])
        acc = np.zeros((*sc.shape[:3], HD))
        for g in range(0, n, 16):
            b = sc[..., g:g + 16]
            new = np.maximum(m, b.max(-1))
            f = np.exp(m - new)
            w = to_bf(np.exp(b - new[..., None])).astype(np.float64)
            acc = acc * f[..., None] + np.einsum("lhep,lhpo->lheo", w, cv[:, :, g:g + 16], optimize=True)
            den, m = den * f + w.sum(-1), new
        w = np.exp(sc - sc.max(-1, keepdims=True))
        w /= w.sum(-1, keepdims=True)
        flip = 2.0**-9 * np.abs(q[:, i]).max(-1) * np.abs(ck).max((2, 3))[..., None]
        errs.append(np.einsum("lhep,lhpo->lheo", w, np.abs(cv), optimize=True) * (2.0**-8 + 2 * flip)[..., None])
        outs.append(acc / den[..., None])
        exact.append(np.einsum("lhep,lhpo->lheo", w, cv, optimize=True))
    return tuple(np.stack(v, 1).reshape(nl, k, LANES * QH, HD) for v in (outs, exact, errs))


def verify(act, kv, s, data, t, r):
    """the pass for the rows r .. against numpy: new cache entries, then outputs. Raises ValueError; returns the smallest share,
    over layers and rows, of outputs equal to numpy's rounding"""
    k = s["k"]
    at = range(t + r, t + r + k)
    new = cache(kv, s)[:, :, t + r:t + r + k].transpose(0, 2, 1, 3, 4)  # [layer][row][KV head][k, v][64]
    raw = data["qkv"][:, r:r + k]
    keys = rotate(raw[:, :, :, QH], at)
    check_bf("new keys", new[:, :, :, 0], keys, np.abs(raw[:, :, :, QH].astype(np.float64)).max() * 2.0**-20)
    if not np.array_equal(new[:, :, :, 1].view(np.uint16), raw[:, :, :, QH + 1].view(np.uint16)):
        raise ValueError("new values differ from the input's")
    got = output(act, s)
    want, exact, err = reference(kv, s, data, t, r)
    check_bf("output against exact attention", got, exact, err)
    check_bf("output", got, want, err)
    share = float((got == to_bf(want)).mean((2, 3)).min())
    if share < 0.95:
        raise ValueError(f"only {share:.3f} of a row's outputs equal numpy's rounding")
    return share


def row_hashes(act, kv, s, t):
    """per row of the pass at position t: hash of its outputs, new keys and values"""
    out, new = output(act, s), cache(kv, s)[:, :, t:t + s["k"]]
    return [hashlib.sha256(out[:, i].tobytes() + new[:, :, i].tobytes()).hexdigest()[:16] for i in range(s["k"])]


# ---------------------------------------------------------------------------------------------------------------

def child(k, part, positions, repeats, smoke):
    pc.memory_guard()
    mode = pc.require_default_mode()
    starts = {t: [t] if smoke else list(range(t, t + ROWS, k)) for t in positions}
    xclbin, streams, sizes = prepare(k, part, sorted({p for v in starts.values() for p in v}))
    s = shape(k, part)
    npu = pc.Npu(xclbin, sizes)
    act, kv = (h.view(np.int32) for h in npu.host)

    def one(data, t, p, label):
        """one NPU run for the rows from position p on; the parameters it reads must be those of its stream"""
        fill_act(act, s, data, t, p - t)
        if int(act[0]) != p:
            pc.stop(1, f"the parameters are for position {act[0]}, the stream for {p}: nothing was sent to the NPU")
        npu.to_device(0)
        dt = npu.run(f"att k={k} {part} position {p}, {label}")
        npu.from_device(0)
        npu.from_device(1)
        return dt

    res = dict(k=k, part=part, npu_power_mode=mode, repeats=repeats, tmax=TMAX, positions={})
    for t in positions:
        data = make_data(s, t)
        fill_cache(kv, s, data, t)
        npu.to_device(1)
        hashes, shares = [], []
        for p in starts[t]:
            npu.load_stream(streams[p])
            dt = one(data, t, p, "first run")
            try:
                shares.append(verify(act, kv, s, data, t, p - t))
            except ValueError as e:
                pc.stop(1, f"WRONG DATA att k={k} {part} position {p}: {e}")
            hashes += row_hashes(act, kv, s, p)
        log(f"  data checked against numpy; share of outputs equal to its rounding: at least {min(shares):.4f} in every row")
        if smoke:
            pc.stop(0, f"SMOKE OK: one run completed in {dt * 1e3:.3f} ms, data correct")
        npu.load_stream(streams[t])  # the first k rows again: their slots hold their own values now, the mask hides the rest
        ts = []
        for rep in range(repeats + 1):
            dt = one(data, t, t, f"timing {rep}/{repeats}")
            if row_hashes(act, kv, s, t) != hashes[:k]:
                pc.stop(1, f"WRONG DATA att k={k} {part} position {t}: repeat {rep} differs from the first run")
            if rep:
                ts.append(dt * 1e3)
        mb = s["layers"] * (2 + objects(t, k)) * LANES * OBJ * 4 / 1e6
        res["positions"][str(t)] = dict(median_ms=round(float(np.median(ts)), 3), min_ms=round(min(ts), 3), max_ms=round(max(ts), 3),
                                        times_ms=[round(x, 3) for x in ts], read_mb=round(mb, 2), equal_share=round(min(shares), 5),
                                        row_hashes=hashes)
        log(f"RESULT att k={k} {part} position {t}: {np.median(ts):.3f} ms median ({min(ts):.3f} min, {max(ts):.3f} max), "
            f"{mb:.1f} MB read, data correct")
    res.update(data_check="ok", source=pc.source_tag(*SOURCES), written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    pc.write_result(f"probe-att-{part}-k{k}.json", res)
    pc.stop(0, f"done att k={k} {part}")


def different_rows(ks, part):
    """k values whose rows are not bit for bit those of the largest k"""
    h = {}
    for k in ks:
        r = json.loads((ROOT / "results" / f"probe-att-{part}-k{k}.json").read_text(encoding="utf-8"))
        h[k] = {t: p["row_hashes"] for t, p in r["positions"].items()}
    return [f"k={k}" for k in ks if h[k] != h[max(ks)]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", default="1,2,4,8")
    ap.add_argument("--parts", default="layer,full")
    ap.add_argument("--positions", default="500,508", help="cached positions before the first row; 508: the rows cross an object")
    ap.add_argument("--repeats", type=int, default=20)
    ap.add_argument("--compile-only", action="store_true", help="build and check; no NPU use")
    ap.add_argument("--smoke", action="store_true", help="one single NPU run (first k, part and position), then stop")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    ks, parts, positions = [int(k) for k in a.ks.split(",")], a.parts.split(","), [int(t) for t in a.positions.split(",")]
    if set(ks) - set(KS) or set(parts) - set(PARTS) or a.repeats < 1 or not all(0 <= t <= TMAX - ROWS for t in positions):
        ap.error(f"--ks from {KS}, --parts from {PARTS}, --positions 0 to {TMAX - ROWS}, --repeats at least 1")
    if a.child:
        child(ks[0], parts[0], positions, a.repeats, a.smoke)
    todo = [(k, p) for p in parts for k in ks]
    if a.smoke:
        todo, positions = todo[:1], positions[:1]
    for k, p in todo:  # everything is compiled and checked before the first run
        prepare(k, p, sorted({t + r for t in positions for r in range(0, ROWS, k)}))
    if a.compile_only:
        return 0
    for k, p in todo:
        rc = pc.supervise(__file__, ["--child", "--ks", str(k), "--parts", p, "--positions", ",".join(map(str, positions)),
                                     "--repeats", str(a.repeats)] + ["--smoke"] * a.smoke, 180)
        if rc:
            log(f"stopped at k={k} {p}, exit {rc}")
            return rc
    if a.smoke:
        return 0
    for p in parts:
        bad = different_rows(ks, p)
        log(f"rows independent of k ({p}): {'yes' if not bad else 'NO: ' + ', '.join(bad) + f' differ from k={max(ks)}'}")
        if bad:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
