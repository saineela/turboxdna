"""Probe 2 (npu-kernels.md 3.2): how fast can the NPU read RAM when the cores do nothing with the data?

  scripts\\py.cmd kernels\\probe_read.py [--compile-only] [--configs c4s8,c4s8d,c4s1,c5s6w4,c5s6w5]

Every core takes and releases 8,448-byte blocks (our engine's weight object) and, every CHUNK blocks, sends one small
record: blocks seen, sum of all first words, sum of all last words. The host checks the records, so a rate only counts
if the data arrived. Rate = slope of time against bytes over 26-208 MB, which removes the fixed cost of a call.

Configurations (all shim DMAs of the chip sit in hardware columns 1-4, so 8 streams is the maximum):
  c4s8    8 streams on 4 columns through the memory tiles, 2 cores per stream: our engine's path  -> read_gbs
  c4s8d   8 streams on 4 columns straight into 8 cores
  c4s1    1 stream, engine path
  c5s6w4  6 streams (shims of IRON columns 1-3), cores in IRON columns 0-3, normal 4-column partition
  c5s6w5  the same program in a 5-column partition: IRON column 0 is then the hidden hardware column 0
The compiler only knows 4 columns, so a 5-column partition loses one shim column (6 streams instead of 8). Compare
c5s6w5 with c5s6w4, not with c4s8.

The block loop follows deb0ro/xdna1-llm poc/bench_dma.py, the FIFO layout phoenix-npu-llm src/gen_design.py (both
Apache-2.0 WITH LLVM-exception); the 5-column partition edit follows AbhiramJayasankar/ryzenai-npu-lab
experiments/015_hidden_column.py (MIT).
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

import probe_common as pc
from probe_common import ROOT, log

WORDS = 2112            # 32-bit words per block (8,448 bytes)
CHUNK = 384             # blocks per record
MS = (1, 2, 4, 8)       # records per run: 3.2 .. 26 MB per stream
REC = 8                 # words per record
MAXB = CHUNK * max(MS)  # blocks per stream in the host buffer
CONFIGS = ("c4s8", "c4s8d", "c4s1", "c5s6w4", "c5s6w5")
LANES = {"c4s8": 8, "c4s8d": 8, "c4s1": 1, "c5s6w4": 6, "c5s6w5": 6}


def lane_tiles(layout, i):
    """(shim column, consuming core tiles) of stream i"""
    if layout == "c4s8d":
        return i // 2, [(i // 2, 2 + i % 2)]
    if layout == "c5s6":
        c = 1 + i // 2
        own = [(c, 2), (c, 3)] if i % 2 == 0 else [(c, 4), (c, 5)]
        return c, [own[0], (0, 2 + i)] if i < 4 else own  # streams 0-3 also feed the four cores of column 0
    c = i // 2
    return c, [(c, 2), (c, 3)] if i % 2 == 0 else [(c, 4), (c, 5)]


def make_design():
    import aie.iron as iron
    from aie.helpers.taplib import TensorAccessPattern
    from aie.iron import (Buffer, CompileTime, DispatchTime, In, ObjectFifo, Out, Program, Runtime, TaskGroup, Worker)
    from aie.iron.controlflow import range_
    from aie.iron.device import Tile

    @iron.jit
    def probe_read(W: In, R: Out, *, M: DispatchTime[np.int32], layout: CompileTime[str], lanes: CompileTime[int],
                   tag: CompileTime[str]):
        i32 = np.dtype[np.int32]
        blk_ty, rec_ty = np.ndarray[(WORDS,), i32], np.ndarray[(REC,), i32]
        direct = layout == "c4s8d"
        ncore = 1 if direct else 2
        out_ty = np.ndarray[(REC * ncore,), i32]
        nw, nr = lanes * MAXB * WORDS, lanes * max(MS) * REC * ncore

        def core(fin, fout, st):
            for i in range(4):
                st[i] = 0
            for _ in range_(CHUNK):
                e = fin.acquire(1)
                st[0] = st[0] + 1
                st[1] = st[1] + e[0]
                st[2] = st[2] + e[WORDS - 1]
                fin.release(1)
            o = fout.acquire(1)
            for i in range(4):  # unrolled here, in Python
                o[i] = st[i]
            fout.release(1)

        prods, conses, workers = [], [], []
        for i in range(lanes):
            col, tiles = lane_tiles(layout, i)
            f = ObjectFifo(blk_ty, name=f"in{i}", depth=2 if direct else 4)
            prods.append(f.prod(tile=Tile(col, 0)))
            o = ObjectFifo(out_ty, name=f"out{i}", depth=2)
            conses.append(o.cons(tile=Tile(col, 0)))
            if direct:
                srcs, dsts = [f.cons()], [o.prod()]
            else:
                fw = f.cons().forward(tile=Tile(col, 1), obj_type=blk_ty, name=f"in{i}c", depth=2)
                srcs = [fw.cons(), fw.cons()]
                dsts = [h.prod() for h in o.prod().join([0, REC], tile=Tile(col, 1), obj_types=[rec_ty, rec_ty],
                                                        names=[f"out{i}a", f"out{i}b"], depths=[2, 2])]
            for h, (c, r) in enumerate(tiles):
                st = Buffer(np.ndarray[(4,), i32], name=f"st{i}_{h}")
                workers.append(Worker(core, [srcs[h], dsts[h], st], tile=Tile(c, r), dynamic_objfifo_lowering=True))

        def seq(W, R, M, prods, conses):
            tg = TaskGroup()
            for i, c in enumerate(conses):  # drains first
                c.drain(R, tap=TensorAccessPattern((nr,), i * max(MS) * REC * ncore, [1, 1, M, REC * ncore],
                                                   [0, 0, REC * ncore, 1]), wait=True, group=tg)
            for i, p in enumerate(prods):   # one transfer per stream, repeated M times
                p.fill(W, tap=TensorAccessPattern((nw,), i * MAXB * WORDS, [M, CHUNK, 33, 64],
                                                  [CHUNK * WORDS, WORDS, 64, 1]), group=tg)
            tg.finish()

        rt = Runtime(seq, [np.ndarray[(nw,), i32], np.ndarray[(nr,), i32], M, prods, conses])
        return Program(iron.get_current_device(), rt, workers=workers).resolve_program()

    return probe_read


def five_columns(kernel):
    """A copy of the xclbin whose partition is 5 columns wide and starts at hardware column 0."""
    src = Path(kernel.xclbin_path)
    out = Path(os.environ["NPU_CACHE_HOME"]) / "probe5"
    out.mkdir(parents=True, exist_ok=True)
    doc = json.loads((src.parent / "partition_main.json").read_text())
    doc["aie_partition"]["partition"].update(column_width=5, start_columns=[0])
    part, dst = out / f"{src.parent.name}.json", out / f"{src.parent.name}.xclbin"
    part.write_text(json.dumps(doc))
    r = subprocess.run([str(ROOT / "tools/xrt/xrt_sdk/xrt/xclbinutil.exe"), "--input", str(src), "--remove-section",
                        "AIE_PARTITION", "--add-section", f"AIE_PARTITION:JSON:{part}", "--output", str(dst),
                        "--force"], capture_output=True, text=True)
    if r.returncode or not dst.exists():
        pc.stop(2, "xclbinutil failed:\n" + r.stdout + r.stderr)
    return dst


def prepare(cfg):
    """Compile and statically check one configuration: (xclbin, streams per M, bytes per argument, cores per lane)"""
    pc.use_npu1()
    layout, lanes = ("c5s6" if cfg.startswith("c5") else "c4s8d" if cfg == "c4s8d" else "c4"), LANES[cfg]
    ncore = 1 if cfg == "c4s8d" else 2
    i32 = np.dtype[np.int32]
    sizes = (lanes * MAXB * WORDS * 4, lanes * max(MS) * REC * ncore * 4)
    d = make_design().specialize(W=np.ndarray[(sizes[0] // 4,), i32], R=np.ndarray[(sizes[1] // 4,), i32],
                                 layout=layout, lanes=lanes, tag=pc.source_tag(__file__))
    kernel = pc.build(d)
    streams = {}
    pc.enforce(pc.check_cores(kernel), f"{cfg} cores")
    for m in MS:
        w = streams[m] = kernel.instructions(M=m)
        bad, info = pc.check_stream(w, sizes)
        bad += pc.require_words(info, "MM2S", m * CHUNK * WORDS, lanes)
        bad += pc.require_words(info, "S2MM", m * REC * ncore, lanes)
        pc.enforce(bad, f"{cfg} M={m}")
    xclbin = five_columns(kernel) if cfg == "c5s6w5" else kernel.xclbin_path
    log(f"BUILT {cfg}: {lanes} streams, static check ok, at most {info['max_pending']} transfer(s) pending per channel")
    return xclbin, streams, sizes, ncore


def child(cfg, repeats):
    pc.memory_guard()
    mode = pc.require_default_mode()
    xclbin, streams, sizes, ncore = prepare(cfg)
    lanes = LANES[cfg]
    npu = pc.Npu(xclbin, sizes)
    w = npu.host[0].view(np.int32).reshape(lanes, MAXB, WORDS)
    w[:] = 0
    first = np.arange(lanes * MAXB, dtype=np.int32).reshape(lanes, MAXB) * 7 + 1
    w[:, :, 0], w[:, :, -1] = first, first * 3
    npu.to_device(0)
    res, xs, ys = dict(config=cfg, streams=lanes, npu_power_mode=mode, points=[]), [], []
    if cfg.startswith("c5"):
        r = subprocess.run([r"C:\Windows\System32\AMD\xrt-smi.exe", "examine", "-r", "aie-partitions"],
                           capture_output=True, text=True, timeout=30)
        log(r.stdout)
        res["partition_report"] = r.stdout
    for m in MS:
        npu.load_stream(streams[m])
        f = first[:, :m * CHUNK].reshape(lanes, m, CHUNK).sum(2, dtype=np.int64)
        want = np.stack([np.full_like(f, CHUNK), f, 3 * f], -1).astype(np.uint32).astype(np.int32)
        ts = []
        for rep in range(repeats + 1):
            npu.host[1][:] = 0xFF  # so that records of an earlier run cannot pass
            npu.to_device(1)
            ts.append(npu.run(f"{cfg} M={m}, {'warm-up' if rep == 0 else f'timing {rep}/{repeats}'}"))
            npu.from_device(1)
            got = npu.host[1].view(np.int32).reshape(lanes, max(MS), ncore, REC)[:, :m, :, :3]
            if not (got == want[:, :, None, :]).all():
                pc.stop(1, f"WRONG DATA {cfg} M={m} run {rep}: got {got[0, 0].tolist()}, want {want[0, 0].tolist()}")
        ts = ts[1:]  # the first run warms up
        nbytes = lanes * m * CHUNK * WORDS * 4
        xs.append(nbytes)
        ys.append(min(ts))
        res["points"].append(dict(bytes=nbytes, min_ms=min(ts) * 1e3, median_ms=float(np.median(ts)) * 1e3,
                                  max_ms=max(ts) * 1e3))
        log(f"  {cfg} {nbytes / 1e6:6.1f} MB: min {min(ts) * 1e3:.3f} ms, median {np.median(ts) * 1e3:.3f} ms, "
            f"{nbytes / min(ts) / 1e9:.2f} GB/s")
    slope, icpt = np.polyfit(np.array(xs, float), np.array(ys), 1)
    res.update(gbs=round(1 / slope / 1e9, 2), gbs_per_stream=round(1 / slope / 1e9 / lanes, 2),
               call_overhead_ms=round(icpt * 1e3, 3), data_check="exact")
    log(f"RESULT read {cfg}: {res['gbs']} GB/s total, {res['gbs_per_stream']} per stream, fixed cost "
        f"{res['call_overhead_ms']} ms per call, data exact")
    pc.write_result(f"probe-read-{cfg}.json", res)
    pc.stop(0, f"done {cfg}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--configs", default="c4s8,c4s8d,c4s1", help="comma-separated; the c5 ones must be named")
    ap.add_argument("--repeats", type=int, default=7)
    ap.add_argument("--compile-only", action="store_true", help="build and check every configuration; no NPU use")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        child(a.child, a.repeats)
    cfgs = a.configs.split(",")
    if set(cfgs) - set(CONFIGS):
        ap.error(f"configurations: {', '.join(CONFIGS)}")
    for c in cfgs:  # everything is compiled and checked before the first run
        prepare(c)
    if a.compile_only:
        return 0
    for c in cfgs:
        rc = pc.supervise(__file__, ["--child", c, "--repeats", str(a.repeats)], 180)
        if rc:
            log(f"stopped at {c}, exit {rc}")
            return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
