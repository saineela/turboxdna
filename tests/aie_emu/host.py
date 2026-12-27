"""Runs a compiled instruction stream on the host: data moves by the stream's own descriptors, a DLL built from the
kernel source and aie_api/aie.hpp stands in for the cores. No NPU."""
import ctypes
import subprocess
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


def build(tmp, source, name, **macros):
    """compile tests/aie_emu/<source>; returns its lane_run(lane, input, objects, output) -> output objects"""
    from aie.utils import config
    dll = tmp / f"{name}.dll"
    r = subprocess.run(["cl", "/nologo", "/O2", "/LD", "/std:c++20", "/EHsc", "/w", "/D__AIE_ARCH__=20",
                        *(f"/D{k}={v}" for k, v in macros.items()), f"/I{ROOT / 'tests/aie_emu'}",
                        f"/I{config.aie_kernels_dir()}", f"/I{ROOT / 'kernels'}", str(ROOT / "tests/aie_emu" / source),
                        f"/Fe{dll}"], cwd=tmp, capture_output=True, text=True, errors="replace")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-1000:]
    f = ctypes.CDLL(str(dll)).lane_run
    f.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
    return f


def words_of(bd, repeat):
    """word offsets a transfer touches, in stream order"""
    idx, inner = np.arange(bd.length), 1
    off = np.zeros(bd.length, dtype=np.int64)
    for wrap, stride in bd.dims:
        off += idx // inner % wrap * stride
        inner *= wrap
    off += idx // inner * bd.outer_stride
    step = bd.iteration[1] if repeat else 0
    return (np.arange(repeat + 1)[:, None] * step + off).reshape(-1)


def execute(words, bufs, lane_run, obj_words, out_words):
    """bufs: int32 arrays, one per host buffer. Every group of transfers must be exactly one or more whole phases."""
    from aie.utils import txn_trace
    fills, drains = {}, {}

    def flush():
        for l, v in fills.items():
            s = np.concatenate([buf[i] for buf, i in v])
            assert len(s) % obj_words == 0
            want = drains.get(l, [])
            room = sum(len(i) for _, i in want)
            out = np.full(room + 64 * out_words, -1, dtype=np.int32)
            n = lane_run(l, s.ctypes.data, len(s) // obj_words, out.ctypes.data)
            assert n >= 0, "the input does not end with a phase"
            assert n * out_words == room
            at = 0
            for buf, i in want:
                buf[i] = out[at:at + len(i)]
                at += len(i)
        assert not set(drains) - set(fills)
        fills.clear()
        drains.clear()

    for e in txn_trace.trace(words):
        if e.kind == "push":
            _, arg, off = e.bd.address
            q = fills if e.direction == "MM2S" else drains
            q.setdefault(2 * e.col + e.channel, []).append((bufs[arg], off // 4 + words_of(e.bd, e.repeat)))
        elif e.kind == "wait" and fills:
            flush()
    assert not fills and not drains
