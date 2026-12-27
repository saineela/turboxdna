"""Measurement D of docs/superpowers/research/pass-time.md: the LM head from 2-bit weights, for 8 token rows.

  scripts\\py.cmd kernels\\probe_lm2.py [--compile-only | --smoke] [--ks 8] [--parts lm,lm4,full]

The LM head reads the top 2 bits of the int4 values and the unchanged scales (results/lmhead-2bit.md): 69.7 instead of 135.2 MB.
  lm    the LM head alone, 2-bit
  lm4   the LM head alone, int4, as in kernels/probe_krow.py: what lm has to be compared with, in the same session
  full  the 16 layers of probe_krow.py --parts full, unchanged, and the 2-bit LM head: compare with that probe's k = 8
  one   one layer and the 2-bit LM head (for the host tests)
Two questions: does the time fall with the bytes (then the cores keep up), and are the logits right. The rescoring of the top 64
is host work and not in it. As in probe_krow.py the head has 250 panels per lane (128,000 rows); Llama 3.2 1B in the engine has 252.

Weights and inputs are random. Every layer matrix is checked as in probe_krow.py and every logit with numpy, computed from the 2-bit
weights in RAM. Repeats must give the same bits. The design is that of probe_krow.py (origins and licenses there); differences: the
core program reads the number of weight objects per panel from st[], and a head object with scales comes before every 8 panels.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

import probe_common as pc
import probe_krow as pk
from probe_common import ROOT, log
from probe_krow import LANES, LAYER_OBJS, LM_PANELS, OBJ, SLICES

HERE = Path(__file__).resolve().parent
SRC = HERE / "probe_lm2.cc"
SOURCES = (HERE / "probe_lm2.py", SRC, HERE / "probe_krow.py", HERE / "probe_krow.cc")
KS, PARTS = (1, 2, 4, 8), ("lm", "lm4", "full", "one")
WS_WORDS = 1024  # the scales a core keeps of a head object


def lm_objects(panels, bits):
    """weight objects of `panels` panels of 64 rows and 2048 inputs"""
    return panels * 8 if bits == 4 else panels * 4 + (panels + 7) // 8


def shape(k, part):
    """word offsets and sizes of the host buffers: probe_krow's, with this part's layers and LM head"""
    s = pk.shape(k, "full")
    n, bits = dict(full=16, one=1).get(part, 0), 4 if part == "lm4" else 2
    s.update(layers=n, bits=bits, sets=min(pk.SETS, n), lm_objs=lm_objects(LM_PANELS, bits))
    s["lm_at"] = s["sets"] * LANES * LAYER_OBJS * OBJ
    s["w_words"] = s["lm_at"] + LANES * s["lm_objs"] * OBJ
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
    def probe_lm2(W: In, ACT: InOut, *, k: CompileTime[int], part: CompileTime[str], tag: CompileTime[str]):
        s = shape(k, part)
        np_, wn, an = s["rows"] // 2, s["w_words"], s["act_words"]

        def arr(n, t=np.int32):
            return np.ndarray[(n,), np.dtype[t]]

        obj_ty, half_ty, out_ty = arr(OBJ), arr(k * 16), arr(k * 32)
        x_ty, sc_ty, ws_ty, part_ty = arr(np_ * 8192, np.int8), arr(np_ * 16), arr(WS_WORDS), arr(np_ * 256, np.float32)
        c_ty, stage_ty, st_ty = arr(np_ * 128), arr(k * 32), arr(32)
        flags = [f"-I{config.aie_kernels_dir()}", f"-I{HERE}", f"-DKR_K={k}", f"-DKR_LAYERS={s['layers']}", "-DKR_LM=1",
                 f"-DKR_LM2={int(s['bits'] == 2)}"]

        def ext(name, types):
            return _make_extern(name, SRC, types, compile_flags=flags, object_file_name=f"probe_lm2_{part}{k}_{tag}.o")

        kernels = [ext("kr2_phase", [st_ty]), ext("kr_in", [obj_ty, x_ty, sc_ty, st_ty]), ext("kr2_zero", [part_ty, st_ty]),
                   ext("kr2_head", [obj_ty, ws_ty, np.int32]),
                   ext("kr2_tile", [obj_ty, x_ty, sc_ty, ws_ty, part_ty, c_ty, st_ty, np.int32]),
                   ext("kr_fin", [part_ty, stage_ty, st_ty]), ext("kr_out", [stage_ty, half_ty, st_ty])]

        def make_core(hh):
            def core(fin, fout, kphase, kin, kzero, khead, ktile, kfin, kout, x, sc, ws, sums, c, stage, st):
                kphase(st)
                for _ in range_(st[0]):
                    e = fin.acquire(1)
                    kin(e, x, sc, st)
                    fin.release(1)
                for _ in range_(st[1]):
                    for _ in range_(st[2]):
                        kzero(sums, st)
                        for _ in range_(st[17]):
                            e = fin.acquire(1)
                            khead(e, ws, hh)
                            fin.release(1)
                        for _ in range_(st[16]):
                            e = fin.acquire(1)
                            ktile(e, x, sc, ws, sums, c, st, hh)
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
                        (("x", x_ty), ("sc", sc_ty), ("ws", ws_ty), ("sums", part_ty), ("c", c_ty), ("stage", stage_ty))]
                bufs.append(Buffer(st_ty, initial_value=np.zeros(32, dtype=np.int32), name=f"st{l}_{hh}"))
                workers.append(Worker(make_core(hh), [ins[hh], halves[hh].prod(), *kernels, *bufs],
                                      tile=Tile(col, rows[hh]), stack_size=0x800, dynamic_objfifo_lowering=True))

        # the transfers of probe_krow.py; only the LM head's weights differ
        def xin(at):
            return TensorAccessPattern((an,), at, [1, np_, 33, 64], [0, 2048, 64, 1])

        def weights(at, n):
            return TensorAccessPattern((wn,), at, [1, n, 33, 64], [0, OBJ, 64, 1])

        def rows_out(at, units, stride):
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
                matrix(at("F", b), lambda l: pk.w_off(i, l, "qkv"), 48, lambda l: rows_out(at("QKV", b) + l * 192, 6, 2048))
                matrix(at("AP"), lambda l: pk.w_off(i, l, "o"), 32, lambda l: rows_out(at("O", b) + l * 128, 4, 1024))
                matrix(at("O", b), lambda l: pk.w_off(i, l, "w13"), 256,
                       lambda l: rows_out(at("M", b) + l // 2 * s["rows"] * 1024 + l % 2 * 512, 16, 1024))
                for part2 in range(2):
                    tg = TaskGroup()
                    if part2:
                        for l, c in enumerate(conses):
                            c.drain(ACT, tap=rows_out(at("F", 1 - b) + l * 128, 4, 1024), wait=True, group=tg)
                    for l, p in enumerate(prods):
                        for h in range(2 * part2, 2 * part2 + SLICES // 2):
                            p.fill(ACT, tap=xin(at("M", b) + h * s["rows"] * 1024), group=tg)
                            p.fill(W, tap=weights(pk.w_off(i, l, "w2") + h * 32 * OBJ, 32), wait=h == 1, group=tg)
                    tg.finish()
            matrix(at("F", s["layers"] % 2), lambda l: s["lm_at"] + l * s["lm_objs"] * OBJ, s["lm_objs"],
                   lambda l: TensorAccessPattern((an,), at("LOG") + l * LM_PANELS * k * 64, [1, LM_PANELS, k, 64],
                                                 [0, k * 64, 64, 1]))

        rt = Runtime(seq, [arr(wn), arr(an), prods, conses])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return probe_lm2


def prepare(k, part):
    """Compile and statically check one design: (xclbin, instruction words, bytes per argument)"""
    pc.use_npu1()
    s, i32 = shape(k, part), np.dtype[np.int32]
    kernel = pc.build(make_design().specialize(W=np.ndarray[(s["w_words"],), i32], ACT=np.ndarray[(s["act_words"],), i32],
                                               k=k, part=part, tag=pc.source_tag(*SOURCES)))
    words, sizes = kernel.instructions(), (s["w_words"] * 4, s["act_words"] * 4)
    bad, info = pc.check_stream(words, sizes)
    taken = s["layers"] * (LAYER_OBJS + 7 * s["rows"] // 2) + s["lm_objs"] + s["rows"] // 2  # objects per lane
    given = s["layers"] * (6 + 4 + 16 + 4) + LM_PANELS * 2
    bad += pc.require_words(info, "MM2S", taken * OBJ, LANES) + pc.require_words(info, "S2MM", given * k * 32, LANES)
    bad += pc.check_cores(kernel)
    pc.enforce(bad, f"lm2 k={k} {part}")
    log(f"BUILT lm2 k={k} {part}: static check ok, at most {info['max_pending']} transfer(s) pending per channel, "
        f"{len(words) * 4 // 1024} KB of instructions")
    return kernel.xclbin_path, words, sizes


# ---------------------------------------------------------------------------------------------------------------
# Weights and the numpy check (no NPU; also used by tests/test_lm2_kernel.py)

def pack2(w):
    """int4 weight objects of whole panels of one lane -> its 2-bit stream (format: probe_lm2.cc)"""
    o = w.view(np.uint8).reshape(-1, 16, 2, 2112)                       # [panel][group][half]
    n = len(o)
    codes = o[..., :2048].reshape(n, 16, 2, 4, 4, 2, 64)                # [8 rows][pair of input blocks][A, B][64 bytes]
    codes = (codes[..., 0, :] & 0xCC) | (codes[..., 1, :] >> 2 & 0x33)
    scales = o[..., 2048:].reshape(n, 4, 4, 2, 64)                      # [panel][object][group][half]
    far = np.zeros(((n + 7) // 8 * 8, 1024), np.uint8)
    far[:n] = scales[:, :, 2:].reshape(n, 1024)
    head = np.pad(far.reshape(-1, 8192), ((0, 0), (0, 256)))
    tiles = np.concatenate([codes.reshape(n, 4, 8192), scales[:, :, :2].reshape(n, 4, 256)], -1)
    parts = [p for j in range(len(head)) for p in (head[j], tiles[8 * j:8 * j + 8].reshape(-1))]
    return np.concatenate(parts).view(np.int32)


def unpack2(w, panels):
    """the inverse of pack2, as int4 objects with the two low bits of every weight zero"""
    o = w.view(np.uint8).reshape(-1, 8448)
    is_head = np.arange(len(o)) % 33 == 0
    head, tiles = o[is_head], o[~is_head].reshape(panels, 4, 8448)
    out = np.empty((panels, 16, 2, 2112), np.uint8)
    c = tiles[..., :8192].reshape(panels, 16, 2, 4, 4, 64)
    out[..., :2048] = np.stack([c & 0xCC, (c & 0x33) << 2], -2).reshape(panels, 16, 2, 2048)
    near = tiles[..., 8192:].reshape(panels, 4, 2, 2, 64)
    far = head[:, :8192].reshape(-1, 4, 2, 2, 64)[:panels]
    out[..., 2048:] = np.concatenate([near, far], 2).reshape(panels, 16, 2, 64)
    return out.reshape(-1).view(np.int32)


def fill(w, s):
    """layers as in probe_krow.py; the LM head from the same random int4 values in both formats"""
    if s["lm_at"]:
        pk.fill_weights(w[:s["lm_at"]], 1)
    n, lane = s["lm_objs"] * OBJ, np.empty(LM_PANELS * 8 * OBJ, np.int32)
    for l in range(LANES):
        pk.fill_weights(lane, [2, l])
        w[s["lm_at"] + l * n:s["lm_at"] + (l + 1) * n] = pack2(lane) if s["bits"] == 2 else lane


def verify(w, act, s):
    """raises ValueError unless the outputs agree with numpy; returns probe_krow.verify's shares and lm = 1"""
    share = pk.verify(w, act, dict(s, lm=False)) if s["layers"] else {}
    x = pk.bf_rows(act, s["F"][0] + s["F"][1] * (s["layers"] % 2), s["k"], 1024, 2048)
    logits, n = pk.lm_rows(act, s), s["lm_objs"] * OBJ
    for l in range(LANES):
        objs = w[s["lm_at"] + l * n:s["lm_at"] + (l + 1) * n]
        objs = (unpack2(objs, LM_PANELS) if s["bits"] == 2 else objs).view(np.uint8).reshape(LM_PANELS, -1)
        for p in range(0, LM_PANELS, 25):
            v, e = pk.row_sums(objs[p:p + 25].reshape(-1), x)
            got = logits[:, l, p:p + 25]
            bad = ~(np.abs(got - v) <= e + np.abs(v) * 2.0**-20)
            if bad.any():
                j = tuple(np.argwhere(bad)[0])
                raise ValueError(f"LM head lane {l} panel {p}+: {bad.sum()} values wrong, first at {j}: got {got[j]}, want {v[j]}")
    return dict(share, lm=1.0)


# ---------------------------------------------------------------------------------------------------------------

def child(k, part, repeats, smoke):
    pc.memory_guard()
    mode = pc.require_default_mode()
    xclbin, words, sizes = prepare(k, part)
    s = shape(k, part)
    npu = pc.Npu(xclbin, sizes)
    w, act = (h.view(np.int32) for h in npu.host)
    fill(w, s)
    npu.to_device(0)
    npu.load_stream(words)
    start, first, ts = pk.make_inputs(s), None, []
    for rep in range(1 if smoke else repeats + 1):
        act[:] = start
        npu.to_device(1)
        dt = npu.run(f"lm2 k={k} {part}, {'first run' if rep == 0 else f'timing {rep}/{repeats}'}")
        npu.from_device(1)
        if first is None:
            first = act.copy()
            try:
                share = verify(w, first, s)
            except ValueError as e:
                pc.stop(1, f"WRONG DATA lm2 k={k} {part}: {e}")
            log(f"  data checked against numpy; share of bf16 values equal to its rounding: {share}")
        elif not np.array_equal(act, first):
            pc.stop(1, f"WRONG DATA lm2 k={k} {part}: run {rep} differs from the first run")
        else:
            ts.append(dt * 1e3)
    if smoke:
        pc.stop(0, f"SMOKE OK: one run completed in {dt * 1e3:.3f} ms, data correct")
    mb = (s["layers"] * LAYER_OBJS + s["lm_objs"]) * LANES * OBJ * 4 / 1e6
    res = dict(k=k, part=part, lm_bits=s["bits"], npu_power_mode=mode, repeats=repeats, min_ms=round(min(ts), 3),
               median_ms=round(float(np.median(ts)), 3), max_ms=round(max(ts), 3), times_ms=[round(t, 3) for t in ts],
               weight_mb=round(mb, 1), weight_gbs=round(mb / float(np.median(ts)), 2), equal_share=share,
               row_hashes=pk.row_hashes(first, s), data_check="ok", source=pc.source_tag(*SOURCES),
               written=time.strftime("%Y-%m-%dT%H:%M:%S"))
    log(f"RESULT lm2 k={k} {part}: {res['median_ms']} ms median ({res['min_ms']} min, {res['max_ms']} max), {mb:.1f} MB of weights "
        f"at {res['weight_gbs']} GB/s, data correct")
    pc.write_result(f"probe-lm2-{part}-k{k}.json", res)
    pc.stop(0, f"done lm2 k={k} {part}")


def different_rows(ks, part):
    """k values whose rows are not bit for bit those of the largest k"""
    h = {k: json.loads((ROOT / "results" / f"probe-lm2-{part}-k{k}.json").read_text(encoding="utf-8"))["row_hashes"] for k in ks}
    return [f"k={k}" for k in ks if h[k] != h[max(ks)][:k]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ks", default="8")
    ap.add_argument("--parts", default="lm,lm4,full")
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
        bad = different_rows(ks, p)
        log(f"rows independent of k ({p}): {'yes' if not bad else 'NO: ' + ', '.join(bad) + f' differ from k={max(ks)}'}")
        if bad:
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
