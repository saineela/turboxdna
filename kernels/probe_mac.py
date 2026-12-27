"""MAC microbenchmark: int16 x int8 on one AIE2 core, weights stored as int4 (unpacked on the core) or int8.

  scripts\\py.cmd kernels\\probe_mac.py [--compile-only | --smoke]

The core multiplies the same block again and again from its own memory, so RAM speed plays no part. It adds the int32
sums of every repeat to its output; the host compares all of them exactly with numpy (mod 2^32), which also proves the
number of repeats. Time is the slope of the host clock over the repeats, so the fixed cost of a call drops out.
--smoke starts one single NPU run (one repeat) and ends: the first step after any change to the kernel.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

import probe_common as pc
from probe_common import log

SRC = Path(__file__).resolve().with_name("probe_mac.cc")
NIN, NOUT = 656, 80
REPS = (20000, 40000, 80000, 160000)
MACS = {"w4": 4 * 16 * 128, "w8": 4 * 8 * 128}  # per repeat: mmul<2,8,8> does 2 * 8 * 8 = 128


def make_design():
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import CompileTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker
    from aie.iron.device import Tile
    from aie.iron.kernels._common import _make_extern
    from aie.utils import config

    @iron.jit
    def probe_mac(A: In, R: Out, *, tag: CompileTime[str]):
        in_ty, out_ty = np.ndarray[(NIN,), np.dtype[np.int32]], np.ndarray[(NOUT,), np.dtype[np.int32]]
        k = _make_extern("probe_mac", SRC, [in_ty, out_ty], compile_flags=[f"-I{config.aie_kernels_dir()}"],
                         object_file_name=f"probe_mac_{tag}.o")
        fin, fout = ObjectFifo(in_ty, name="fin", depth=1), ObjectFifo(out_ty, name="fout", depth=1)

        def core(i, o, k):
            x, y = i.acquire(1), o.acquire(1)
            k(x, y)
            i.release(1)
            o.release(1)

        w = Worker(core, [fin.cons(), fout.prod(), k], tile=Tile(0, 2), stack_size=0x800)

        def seq(A, R, p, c):
            tg = TaskGroup()
            c.drain(R, tap=TensorAccessPattern((NOUT,), 0, [1, 1, 1, NOUT], [0, 0, 0, 1]), wait=True, group=tg)
            p.fill(A, tap=TensorAccessPattern((NIN,), 0, [1, 1, 1, NIN], [0, 0, 0, 1]), group=tg)
            tg.finish()

        rt = Runtime(seq, [in_ty, out_ty, fin.prod(tile=Tile(0, 0)), fout.cons(tile=Tile(0, 0))])
        return Program(iron.get_current_device(), rt, workers=[w]).resolve_program()

    return probe_mac


def prepare():
    pc.use_npu1()
    i32 = np.dtype[np.int32]
    kernel = pc.build(make_design().specialize(A=np.ndarray[(NIN,), i32], R=np.ndarray[(NOUT,), i32],
                                               tag=pc.source_tag(__file__, SRC)))
    words, sizes = kernel.instructions(), (NIN * 4, NOUT * 4)
    bad, info = pc.check_stream(words, sizes)
    bad += pc.require_words(info, "MM2S", NIN, 1) + pc.require_words(info, "S2MM", NOUT, 1)
    bad += pc.check_cores(kernel)
    pc.enforce(bad, "mac")
    log(f"BUILT mac: static check ok, at most {info['max_pending']} transfer(s) pending per channel")
    return kernel.xclbin_path, words, sizes


def make_case(fmt, seed):
    """(input words without the header, exact sums of one repeat); case 0 is the largest possible sum"""
    rng = np.random.default_rng(seed)
    kb = 16 if fmt == "w4" else 8
    lo, hi = (-8, 7) if fmt == "w4" else (-128, 127)
    a = rng.integers(-32640, 32641, (16, 2, 8))
    b = rng.integers(lo, hi + 1, (4, kb, 8, 8))
    if seed == 0:
        a[:], b[:] = -32640, lo
    a16 = a.astype(np.int16).reshape(-1)
    flat = b.reshape(-1)
    if fmt == "w4":  # element 2i in the low nibble of byte i, as gen_engine.q4_into stores it
        wb = ((flat[0::2] & 15) | ((flat[1::2] & 15) << 4)).astype(np.uint8)
    else:
        wb = flat.astype(np.int8).view(np.uint8)
    x = np.zeros(NIN, dtype=np.int32)
    x[1] = fmt == "w4"
    x[16:144] = a16.view(np.int32)
    x[144:656] = wb.view(np.int32)
    return x, np.einsum("kbi,nkir->nbr", a[:kb], b).reshape(-1)  # [block][sequence][row]


def child(repeats, smoke):
    pc.memory_guard()
    mode = pc.require_default_mode()
    xclbin, words, sizes = prepare()
    npu = pc.Npu(xclbin, sizes)
    npu.load_stream(words)
    src, dst = npu.host[0].view(np.int32), npu.host[1].view(np.int32)

    def go(label, x, want, reps):
        src[:] = x
        src[0] = reps
        npu.to_device(0)
        dst[:] = -1
        npu.to_device(1)
        dt = npu.run(f"{label}, {reps} repeats")
        npu.from_device(1)
        exp = ((want.astype(object) * reps) % (1 << 32)).astype(np.uint32).view(np.int32)
        if dst[66] != reps or not np.array_equal(dst[:64], exp):
            pc.stop(1, f"WRONG DATA: repeats {dst[66]} of {reps}, first sums {dst[:8].tolist()}, want {exp[:8].tolist()}")
        return dt

    if smoke:
        dt = go("w4 case 0", *make_case("w4", 0), reps=1)
        pc.stop(0, f"SMOKE OK: one run completed in {dt * 1e3:.3f} ms, data exact")

    res = dict(npu_power_mode=mode, data_check="exact", formats={})
    for fmt in ("w4", "w8"):
        for seed in range(20):  # correctness first: extremes, then random data
            go(f"{fmt} case {seed}", *make_case(fmt, seed), reps=1 + seed % 3)
        x, want = make_case(fmt, 99)
        ts = [min(go(f"{fmt} timing {i + 1}/{repeats}", x, want, reps) for i in range(repeats)) for reps in REPS]
        sec = np.polyfit(np.array(REPS, float), np.array(ts), 1)[0]
        m = MACS[fmt]
        r = res["formats"][fmt] = dict(macs_per_repeat=m, ns_per_repeat=round(sec * 1e9, 3),
                                       gmacs_per_core=round(m / sec / 1e9, 2), host_min_ms=[round(t * 1e3, 3) for t in ts])
        log(f"RESULT mac int16x{'int4->int8' if fmt == 'w4' else 'int8'}: {r['gmacs_per_core']} GMAC/s per core, "
            f"{r['ns_per_repeat']} ns per repeat, data exact")
    pc.write_result("probe-mac.json", res)
    pc.stop(0, "done mac")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--compile-only", action="store_true", help="build and check; no NPU use")
    ap.add_argument("--smoke", action="store_true", help="one single NPU run, then stop")
    ap.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        child(a.repeats, a.smoke)
    prepare()
    return 0 if a.compile_only else pc.supervise(__file__, ["--child", "--repeats", str(a.repeats)] + ["--smoke"] * a.smoke, 120)


if __name__ == "__main__":
    sys.exit(main())
