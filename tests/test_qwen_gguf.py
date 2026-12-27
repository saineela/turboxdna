"""engine/qwen35/gguf.py: the block formats against plain loops written from the format definition, and the reader on
a small file made here. The real model file is only looked at when it is present."""
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine" / "qwen35"))
import gguf  # noqa: E402

MODEL = ROOT / "models" / "qwen3.5-4b" / "Qwen3.5-4B-Q4_K_M.gguf"
f32 = np.float32


def half(b):
    return f32(np.frombuffer(bytes(b), "<f2")[0])


def scale_min(j, s):
    if j < 4:
        return s[j] & 63, s[j + 4] & 63
    return (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)


def loop_q4k(b):
    d, dmin, s, q = half(b[0:2]), half(b[2:4]), b[4:16], b[16:144]
    y = []
    for pair in range(4):
        sc1, m1 = scale_min(2 * pair, s)
        sc2, m2 = scale_min(2 * pair + 1, s)
        d1, mm1, d2, mm2 = d * f32(sc1), dmin * f32(m1), d * f32(sc2), dmin * f32(m2)
        y += [d1 * f32(q[32 * pair + l] & 15) - mm1 for l in range(32)]
        y += [d2 * f32(q[32 * pair + l] >> 4) - mm2 for l in range(32)]
    return y


def loop_q5k(b):
    d, dmin, s, qh, ql = half(b[0:2]), half(b[2:4]), b[4:16], b[16:48], b[48:176]
    y = []
    for pair in range(4):
        sc1, m1 = scale_min(2 * pair, s)
        sc2, m2 = scale_min(2 * pair + 1, s)
        d1, mm1, d2, mm2 = d * f32(sc1), dmin * f32(m1), d * f32(sc2), dmin * f32(m2)
        u1, u2 = 1 << (2 * pair), 2 << (2 * pair)
        y += [d1 * f32((ql[32 * pair + l] & 15) + (16 if qh[l] & u1 else 0)) - mm1 for l in range(32)]
        y += [d2 * f32((ql[32 * pair + l] >> 4) + (16 if qh[l] & u2 else 0)) - mm2 for l in range(32)]
    return y


def loop_q6k(b):
    ql, qh, sc, d = b[0:128], b[128:192], np.frombuffer(bytes(b[192:208]), np.int8), half(b[208:210])
    y = [f32(0)] * 256
    for h in range(2):
        for l in range(32):
            i = l // 16
            L, H, S = ql[64 * h:], qh[32 * h:], sc[8 * h:]
            q1 = ((L[l] & 15) | (((H[l] >> 0) & 3) << 4)) - 32
            q2 = ((L[l + 32] & 15) | (((H[l] >> 2) & 3) << 4)) - 32
            q3 = ((L[l] >> 4) | (((H[l] >> 4) & 3) << 4)) - 32
            q4 = ((L[l + 32] >> 4) | (((H[l] >> 6) & 3) << 4)) - 32
            y[128 * h + l] = d * f32(S[i]) * f32(q1)
            y[128 * h + l + 32] = d * f32(S[i + 2]) * f32(q2)
            y[128 * h + l + 64] = d * f32(S[i + 4]) * f32(q3)
            y[128 * h + l + 96] = d * f32(S[i + 6]) * f32(q4)
    return y


def blocks(kind, n, seed):
    """n random blocks whose f16 scales are finite"""
    rng = np.random.default_rng(seed)
    size = gguf.BLOCK[kind][1]
    b = rng.integers(0, 256, (n, size), dtype=np.uint8)
    d = rng.normal(0, 0.01, (n, 2)).astype("<f2").view(np.uint8).reshape(n, 4)
    if kind in (gguf.Q4_K, gguf.Q5_K):
        b[:, 0:4] = d
    elif kind == gguf.Q6_K:
        b[:, 208:210] = d[:, :2]
    return b


@pytest.mark.parametrize("kind,loop", [(gguf.Q4_K, loop_q4k), (gguf.Q5_K, loop_q5k), (gguf.Q6_K, loop_q6k)])
def test_block_formats_equal_the_definition_bit_for_bit(kind, loop):
    b = blocks(kind, 6, kind)
    got = gguf.dequantize(b.reshape(-1), kind).reshape(6, 256)
    with np.errstate(over="ignore"):
        want = np.array([loop([int(x) for x in row]) for row in b], dtype=np.float32)
    assert got.dtype == np.float32
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_q8_0_f16_bf16():
    rng = np.random.default_rng(1)
    b = rng.integers(0, 256, (3, 34), dtype=np.uint8)
    b[:, 0:2] = np.array([0.5, -0.25, 0.001], "<f2").view(np.uint8).reshape(3, 2)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32)
    assert np.array_equal(gguf.dequantize(b.reshape(-1), gguf.Q8_0).reshape(3, 32), d * b[:, 2:].view(np.int8))
    x = np.array([1.5, -3.25, 1e-3], np.float32)
    assert np.array_equal(gguf.dequantize(x.astype("<f2").view(np.uint8), gguf.F16), x.astype(np.float16))
    top = (x.view(np.uint32) >> 16).astype("<u2")
    assert np.allclose(gguf.dequantize(top.view(np.uint8), gguf.BF16), x, rtol=1e-2)


def write_gguf(path, meta, tensors):
    """A minimal GGUF v3 writer for the test: meta values are int (u32), float (f32), str or list of int."""
    def s(x):
        x = x.encode()
        return struct.pack("<Q", len(x)) + x

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    for k, v in meta.items():
        out += s(k)
        if isinstance(v, str):
            out += struct.pack("<I", 8) + s(v)
        elif isinstance(v, float):
            out += struct.pack("<If", 6, v)
        elif isinstance(v, list):
            out += struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
        else:
            out += struct.pack("<II", 4, v)
    data, infos = b"", b""
    for name, shape, kind, raw in tensors:
        data += b"\0" * (-len(data) % 32)
        infos += s(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *reversed(shape))
        infos += struct.pack("<IQ", kind, len(data))
        data += raw
    out += infos
    out += b"\0" * (-len(out) % 32)
    path.write_bytes(out + data)


def test_reader_metadata_shapes_and_rows(tmp_path):
    w = np.arange(12, dtype=np.float32).reshape(3, 4)
    q = blocks(gguf.Q4_K, 4, 7)  # 2 rows of 512 columns
    p = tmp_path / "t.gguf"
    write_gguf(p, {"general.architecture": "qwen35", "a.count": 7, "a.eps": 0.5, "a.list": [1, 2, 3]},
               [("w", (3, 4), gguf.F32, w.tobytes()), ("q", (2, 512), gguf.Q4_K, q.tobytes())])
    g = gguf.Gguf(p)
    assert g.meta["general.architecture"] == "qwen35" and g.meta["a.count"] == 7 and g.meta["a.eps"] == 0.5
    assert list(g.meta["a.list"]) == [1, 2, 3]
    assert g["w"].shape == (3, 4) and np.array_equal(g["w"].f32(), w)
    full = g["q"].f32()
    assert full.shape == (2, 512)
    assert np.array_equal(g["q"].rows(1, 2), full[1:2], equal_nan=True)
    assert np.array_equal(full.reshape(4, 256), gguf.dequantize(q.reshape(-1), gguf.Q4_K).reshape(4, 256), equal_nan=True)


def test_reader_refuses_a_truncated_file(tmp_path):
    p = tmp_path / "t.gguf"
    write_gguf(p, {}, [("w", (3, 4), gguf.F32, np.zeros(12, np.float32).tobytes())])
    p.write_bytes(p.read_bytes()[:-8])
    with pytest.raises(ValueError):
        gguf.Gguf(p)


@pytest.mark.skipif(not MODEL.exists(), reason="model file not downloaded")
def test_model_file_is_the_expected_architecture():
    g = gguf.Gguf(MODEL)
    m = g.meta
    assert m["general.architecture"] == "qwen35"
    assert (m["qwen35.block_count"], m["qwen35.embedding_length"], m["qwen35.feed_forward_length"]) == (32, 2560, 9216)
    assert (m["qwen35.ssm.state_size"], m["qwen35.ssm.group_count"], m["qwen35.ssm.time_step_rank"]) == (128, 16, 32)
    assert g["token_embd.weight"].shape == (248320, 2560) and "output.weight" not in g  # tied LM head
    linear = [i for i in range(32) if f"blk.{i}.ssm_out.weight" in g]
    full = [i for i in range(32) if f"blk.{i}.attn_q.weight" in g]
    assert full == list(range(3, 32, 4)) and len(linear) == 24
    w = g["blk.0.ffn_up.weight"].rows(0, 4)
    assert w.shape == (4, 2560) and np.isfinite(w).all() and 0.001 < np.abs(w).mean() < 0.1
