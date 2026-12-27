"""engine/qwen35/pack.py: the packing loses nothing, and the integer arithmetic gives the file's weights times x."""
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "qwen35"))
import gguf  # noqa: E402
import pack  # noqa: E402

MODEL = ROOT / "models" / "qwen3.5-4b" / "Qwen3.5-4B-Q4_K_M.gguf"


def random_q4k(rows, cols, seed):
    rng = np.random.default_rng(seed)
    b = rng.integers(0, 256, (rows * cols // 256, 144), dtype=np.uint8)
    b[:, 0:4] = np.abs(rng.normal(0, 0.002, (len(b), 2))).astype("<f2").view(np.uint8).reshape(-1, 4)
    return b.tobytes()


def test_pack_is_lossless():
    raw = random_q4k(24, 768, 0)
    p = pack.pack_q4k(raw, 24, 768)
    assert p.shape == (3, 3, pack.GROUP_BYTES)
    assert pack.unpack_q4k(p) == raw


def test_pack_refuses_ragged_shapes():
    with pytest.raises(ValueError):
        pack.pack_q4k(random_q4k(8, 256, 0), 4, 512)


def test_fields_are_the_files():
    """Group (1, 2) holds rows 8..15 and inputs 512..767 of the matrix, code by code."""
    raw = random_q4k(16, 768, 1)
    d, dmin, sc, mn, q = gguf.q4k_fields(np.frombuffer(raw, np.uint8))
    q, sc, mn = q.reshape(16, 3, 8, 32), sc.reshape(16, 3, 8), mn.reshape(16, 3, 8)
    cq, csc, cmn, cd, cdmin = pack.fields(pack.pack_q4k(raw, 16, 768)[1, 2])
    assert np.array_equal(cq.astype(int) + 8, q[8:16, 2].transpose(1, 2, 0))
    assert np.array_equal(csc, sc[8:16, 2].T) and np.array_equal(cmn, mn[8:16, 2].T)
    assert np.array_equal(cd, d.reshape(16, 3)[8:16, 2]) and np.array_equal(cdmin, dmin.reshape(16, 3)[8:16, 2])


@pytest.mark.parametrize("seed", range(4))
def test_integer_gemv_equals_the_dequantized_weights(seed):
    rows, cols = 16, 512
    raw = random_q4k(rows, cols, seed)
    w = gguf.dequantize(np.frombuffer(raw, np.uint8), gguf.Q4_K).reshape(rows, cols).astype(np.float64)
    rng = np.random.default_rng(seed)
    x = rng.integers(pack.X_MIN, pack.X_MAX + 1, (2, cols))
    if seed < 2:
        x[:] = (pack.X_MAX, pack.X_MIN)[seed]
    p = pack.pack_q4k(raw, rows, cols)
    y = np.zeros((2, rows))
    for gr in range(rows // 8):
        for gc in range(cols // 256):
            y[:, 8 * gr:8 * gr + 8] += pack.finish(p[gr, gc], pack.gemv_int(p[gr, gc], x[:, 256 * gc:256 * gc + 256]))
    want = x @ w.T
    # the file's float32 weights are rounded once per weight: 2^-24 of the largest term, summed over the inputs
    bound = 2.0**-23 * (np.abs(x) @ np.abs(w).T + np.abs(x).sum(1, keepdims=True) * np.abs(w).max())
    assert (np.abs(y - want) <= bound + 1e-9).all()
    assert np.abs(y - want).max() <= 1e-6 * np.abs(want).max()


def test_worst_case_and_range():
    """All codes at -8 after the offset, all scales 63, activations at both ends of their range."""
    b = np.zeros((8, 144), np.uint8)
    b[:, 4:16] = 255
    g = pack.pack_q4k(b.tobytes(), 8, 256)[0, 0]
    r = pack.gemv_int(g, np.array([[pack.X_MIN] * 256, [-128] * 256]))
    assert (r["Tl"] == 8 * 63 * 32 * 8 * 128).all()        # l = -128 everywhere: the largest sum there is
    assert (r["Th"][0] == 8 * 63 * 32 * 8 * 127).all() and (r["Th"][1] == 0).all()     # -128 is h = 0, l = -128
    for bad in (pack.X_MAX + 1, pack.X_MIN - 1):
        with pytest.raises(ValueError):
            pack.gemv_int(g, np.full((2, 256), bad))


def test_split():
    x = np.arange(pack.X_MIN, pack.X_MAX + 1)
    h, l = pack.split(x)
    assert np.array_equal(256 * h + l, x)
    assert h.min() == -127 and h.max() == 127 and l.min() == -128 and l.max() == 127


@pytest.mark.skipif(not MODEL.exists(), reason="model file not downloaded")
def test_real_matrix_round_trip_and_bytes():
    g = gguf.Gguf(MODEL)
    t = g["blk.3.attn_k.weight"]
    assert t.type_name == "Q4_K" and t.shape == (1024, 2560)
    raw = bytes(t.data)
    p = pack.pack_q4k(raw, *t.shape)
    assert pack.unpack_q4k(p) == raw and p.nbytes == len(raw) * 1184 // 1152
    by = pack.stream_bytes(g)
    assert sum(e["bytes"] for e in by.values()) == 841_881_600 + 1_361_018_880 + 519_045_120  # Q6_K, Q4_K, Q5_K
    assert {k: e["tensors"] for k, e in by.items()} == {"Q4_K": 131, "Q5_K": 48, "Q6_K": 22}
