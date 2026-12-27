"""Runs the compiled instruction stream of kernels/probe_krow.py on the host: transfers from the stream's own
descriptors, kernel code through the aie_api stand-in in tests/aie_emu. Checks data order, shapes and arithmetic with the
probe's own numpy comparison. Builds the designs (no NPU use); needs the MSVC compiler from scripts\\py.cmd. The full
16-layer pass with the LM head takes minutes and runs only with KROW_FULL=1."""
import ctypes
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels"))
pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
import probe_krow as pk  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("cl"), reason="needs cl.exe (scripts\\py.cmd)")
HASHES = {}


def build(tmp, k, s):
    from aie.utils import config
    dll = tmp / f"krow{k}.dll"
    r = subprocess.run(["cl", "/nologo", "/O2", "/LD", "/std:c++20", "/EHsc", "/w", f"/DKR_K={k}", f"/DKR_LAYERS={s['layers']}",
                        f"/DKR_LM={int(s['lm'])}", "/D__AIE_ARCH__=20",
                        f"/I{ROOT / 'tests/aie_emu'}", f"/I{config.aie_kernels_dir()}", str(ROOT / "tests/aie_emu/krow_core.cc"),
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


def execute(words, bufs, lane_run, k):
    from aie.utils import txn_trace
    fills, drains = {}, {}

    def flush():
        streams = {l: np.concatenate([buf[i] for buf, i in v]) for l, v in fills.items()}
        for l, s in streams.items():
            assert len(s) % pk.OBJ == 0
            out = np.full(4_000_000, -1, dtype=np.int32)
            n = lane_run(l, s.ctypes.data, len(s) // pk.OBJ, out.ctypes.data)
            assert n >= 0, "the input does not end with a phase"
            want = drains.get(l, [])
            assert n * k * 32 == sum(len(i) for _, i in want)
            at = 0
            for buf, i in want:
                buf[i] = out[at:at + len(i)]
                at += len(i)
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


full = pytest.mark.skipif(os.environ.get("KROW_FULL") != "1", reason="slow; set KROW_FULL=1")


@pytest.mark.parametrize("k,part", [(1, "layer"), (2, "layer"), (4, "layer"), (8, "layer"),
                                    pytest.param(1, "full", marks=full), pytest.param(8, "full", marks=full)])
def test_kernel_and_transfers(tmp_path, k, part):
    _, words, _ = pk.prepare(k, part)
    s = pk.shape(k, part)
    w = np.zeros(s["w_words"], dtype=np.int32)
    pk.fill_weights(w, 1)
    act = pk.make_inputs(s)
    execute(words, [w, act], build(tmp_path, k, s), k)
    share = pk.verify(w, act, s)
    assert min(share.values()) > 0.98
    seen = HASHES.setdefault(part, {})
    seen[k] = pk.row_hashes(act, s)
    assert all(h == seen[max(seen)][:j] for j, h in seen.items())  # a row's result does not depend on k

    act[s["F"][0] + s["F"][1] * (s["layers"] % 2) + 5] ^= 0x00200020  # the comparison notices a changed value
    with pytest.raises(ValueError):
        pk.verify(w, act, s)
