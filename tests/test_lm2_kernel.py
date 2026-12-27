"""kernels/probe_lm2.py on the host, as tests/test_krow_kernel.py does for the int4 pass. Builds the designs (no NPU use); needs
cl.exe from scripts\\py.cmd. The full 16-layer pass takes minutes and runs only with KROW_FULL=1."""
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kernels"), str(ROOT / "tests" / "aie_emu")]
pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
import host  # noqa: E402
import probe_krow as pk  # noqa: E402
import probe_lm2 as pl  # noqa: E402

needs_cl = pytest.mark.skipif(not shutil.which("cl"), reason="needs cl.exe (scripts\\py.cmd)")
full = pytest.mark.skipif(os.environ.get("KROW_FULL") != "1", reason="slow; set KROW_FULL=1")
ROWS = {}


def int4_values(objs):
    """[panel][row 64][input 2048] int4 codes, spelled out from the format's description in probe_krow.cc"""
    o = objs.reshape(-1, 8, 2, 2, 2112)[..., :2048].reshape(-1, 8, 2, 2, 4, 8, 16, 4)
    out = np.empty((len(o), 64, 2048), np.int8)
    for hh in range(2):
        for nb in range(4):
            for n in range(8):
                byte = o[:, :, :, hh, nb, :, :, n // 2]
                v = (byte >> 4 * (n % 2) & 15).astype(np.int8)
                out[:, 32 * hh + 8 * nb + n] = np.where(v > 7, v - 16, v).reshape(len(o), 2048)
    return out


@pytest.mark.parametrize("panels", [1, 8, 10])
def test_packing_keeps_the_top_two_bits_and_the_scales(panels):
    w = np.empty(panels * 8 * pk.OBJ, np.int32)
    pk.fill_weights(w, 3)
    packed = pl.pack2(w)
    assert packed.size == pl.lm_objects(panels, 2) * pk.OBJ
    back = pl.unpack2(packed, panels)
    a, b = (v.view(np.uint8).reshape(-1, 2112) for v in (w, back))
    assert np.array_equal(int4_values(b), int4_values(a) >> 2 << 2)  # levels -8, -4, 0, 4
    assert np.array_equal(a[:, 2048:], b[:, 2048:])


def test_size():
    assert pl.lm_objects(250, 2) == 1032  # 69.7 MB for 8 lanes, int4: 2,000 objects, 135.2 MB


def run(tmp_path, k, part, w=None):
    _, words, _ = pl.prepare(k, part)
    s = pl.shape(k, part)
    if w is None:
        w = np.zeros(s["w_words"], np.int32)
        pl.fill(w, s)
    act = pk.make_inputs(s)
    lane_run = host.build(tmp_path, "lm2_core.cc", f"lm2_{part}{k}", KR_K=k, KR_LAYERS=s["layers"], KR_LM=1, KR_LM2=int(s["bits"] == 2))
    host.execute(words, [w, act], lane_run, pk.OBJ, k * 32)
    return s, w, act


@needs_cl
@pytest.mark.parametrize("k,part", [(1, "lm"), (8, "lm"), (8, "one"), pytest.param(8, "full", marks=full)])
def test_logits_match_numpy(tmp_path, k, part):
    s, w, act = run(tmp_path, k, part)
    assert min(pl.verify(w, act, s).values()) > 0.98
    if part == "lm":
        h = pk.row_hashes(act, s)
        assert all(a == b for a, b in zip(h, ROWS.setdefault(part, h)))  # row 0 of 8 = the only row of 1
    act[s["LOG"][0] + 9] ^= 0x00200000
    with pytest.raises(ValueError):
        pl.verify(w, act, s)


@needs_cl
def test_same_bits_as_the_int4_kernel_on_the_same_values(tmp_path):
    """the 2-bit path must give exactly what the int4 path gives for int4 weights with their two low bits cleared"""
    s, w, act = run(tmp_path, 8, "lm")
    n = pl.lm_objects(pk.LM_PANELS, 2) * pk.OBJ
    s4, w4, act4 = run(tmp_path, 8, "lm4", np.concatenate([pl.unpack2(w[l * n:(l + 1) * n], pk.LM_PANELS) for l in range(8)]))
    pl.verify(w4, act4, s4)
    assert np.array_equal(act[s["LOG"][0]:], act4[s4["LOG"][0]:])
