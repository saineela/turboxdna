"""Weight packing for the NPU: Q4_K blocks re-laid-out for the AIE2 matrix instruction, without requantizing.

    python engine/qwen35/pack.py            # what a token streams, per format (reads the file's tensor table only)

A GGUF Q4_K block is 256 weights of ONE output row (144 bytes: d, dmin, 8 scales, 8 minima, 256 codes). The core's
matrix instruction, aie::mmul<2, 8, 8, int16, int8>, wants 8 inputs x 8 output rows per 32 bytes. A *group* here is
8 output rows x 256 inputs: the bytes of 8 GGUF blocks, transposed. Every field is kept bit for bit (unpack_q4k gives
the file's bytes back), so the NPU computes with the file's own weights:

    bytes     0..1023  codes: 32 tiles of 32 bytes; tile 4 j + b holds inputs 32 j + 8 b .. + 8 of sub-block j, as
                       nibbles [input i][row r] (element i * 8 + r, low nibble first), each code stored as q XOR 8,
                       which is q - 8 as a signed 4-bit number: the core's int4 unpack is signed
           1024..1087  scales  [sub-block j][row r], one byte each (0..63)
           1088..1151  minima  [sub-block j][row r], one byte each (0..63): an 8 x 8 int8 tile for the same instruction
           1152..1167  d    of the 8 rows, f16
           1168..1183  dmin of the 8 rows, f16
    1184 bytes instead of the file's 1152 (the 6-bit scales take a byte each): 2.8 % more to stream. Packing them as
    the file does would save that and cost the core bit work; to be decided by measurement.

What the core computes with integers only. The activations x (int16, -32640 <= x <= 32639) of two token rows
are split as x = 256 h + l with h and l in int8, the form the engine's matrix instruction
aie::mmul<4, 16, 8, int8, int4> takes (4 rows: h and l of both token rows; 16 inputs; 8 output rows; 64 bytes of
codes). Per sub-block j of 32 inputs, for every output row:

    Ch[j] = sum (q - 8) * h,  Cl[j] = sum (q - 8) * l      two matrix instructions per sub-block
    Th    = sum_j sc[j] * Ch[j],   Tl = sum_j sc[j] * Cl[j]
    Uh    = sum_j sc[j] * Hs[j],   Ul = sum_j sc[j] * Ls[j]      Hs[j], Ls[j]: the sums of h and of l over the
    Mh    = sum_j mn[j] * Hs[j],   Ml = sum_j mn[j] * Ls[j]      sub-block, once per token, the same for all rows

and the row's exact result is   y = d * (256 (Th + 8 Uh) + Tl + 8 Ul) - dmin * (256 Mh + Ml)
(times the activation scale). Everything fits int32 with room: |Th|, |Tl| <= 8 * 63 * 32768.
gemv_int is this in numpy; kernels/probe_qwen_q4k.cc is the same on a core, and the two must agree in every bit.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf  # noqa: E402

GROUP_ROWS, GROUP_COLS, GROUP_BYTES = 8, 256, 1184
X_MIN, X_MAX = -32640, 32639  # activations: 256 h + l with h in -127..127 (32640 would need h = 128)


def pack_q4k(raw, rows, cols):
    """GGUF Q4_K bytes of a [rows, cols] matrix -> uint8 [rows / 8, cols / 256, 1184] (row groups, column blocks)."""
    if rows % GROUP_ROWS or cols % GROUP_COLS:
        raise ValueError(f"{rows} x {cols}: rows must be a multiple of 8 and columns of 256")
    nr, nc = rows // 8, cols // 256
    b = np.frombuffer(raw, np.uint8).reshape(nr, 8, nc, 144)
    d, dmin, sc, mn, q = gguf.q4k_fields(b.reshape(-1, 144))
    out = np.empty((nr, nc, GROUP_BYTES), np.uint8)
    q = (q ^ 8).reshape(nr, 8, nc, 8, 4, 8)                      # group, row, block, sub-block, tile, input
    flat = q.transpose(0, 2, 3, 4, 5, 1).reshape(nr, nc, 2048)   # group, block, sub-block, tile, input, row
    out[..., :1024] = flat[..., 0::2] | (flat[..., 1::2] << 4)
    out[..., 1024:1088] = sc.reshape(nr, 8, nc, 8).transpose(0, 2, 3, 1).reshape(nr, nc, 64)
    out[..., 1088:1152] = mn.reshape(nr, 8, nc, 8).transpose(0, 2, 3, 1).reshape(nr, nc, 64)
    out[..., 1152:1168] = b[..., 0:2].transpose(0, 2, 1, 3).reshape(nr, nc, 16)
    out[..., 1168:1184] = b[..., 2:4].transpose(0, 2, 1, 3).reshape(nr, nc, 16)
    return out


def unpack_q4k(packed):
    """The inverse of pack_q4k: the GGUF bytes of the matrix."""
    nr, nc, _ = packed.shape
    b = np.empty((nr, 8, nc, 144), np.uint8)
    b[..., 0:2] = packed[..., 1152:1168].reshape(nr, nc, 8, 2).transpose(0, 2, 1, 3)
    b[..., 2:4] = packed[..., 1168:1184].reshape(nr, nc, 8, 2).transpose(0, 2, 1, 3)
    sc = packed[..., 1024:1088].reshape(nr, nc, 8, 8).transpose(0, 3, 1, 2)   # group, row, block, sub-block
    mn = packed[..., 1088:1152].reshape(nr, nc, 8, 8).transpose(0, 3, 1, 2)
    s = b[..., 4:16]
    s[..., 0:4] = (sc[..., 0:4] & 63) | ((sc[..., 4:8] >> 4) << 6)
    s[..., 4:8] = (mn[..., 0:4] & 63) | ((mn[..., 4:8] >> 4) << 6)
    s[..., 8:12] = (sc[..., 4:8] & 15) | ((mn[..., 4:8] & 15) << 4)
    nib = np.empty((nr, nc, 2048), np.uint8)
    nib[..., 0::2] = packed[..., :1024] & 15
    nib[..., 1::2] = packed[..., :1024] >> 4
    q = (nib ^ 8).reshape(nr, nc, 8, 4, 8, 8).transpose(0, 5, 1, 2, 3, 4)     # group, row, block, sub-block, tile, input
    q = q.reshape(nr, 8, nc, 4, 2, 32)                                        # pair of sub-blocks: low, high nibbles
    b[..., 16:144] = (q[..., 0, :] | (q[..., 1, :] << 4)).reshape(nr, 8, nc, 128)
    return b.tobytes()


def fields(group):
    """One packed group -> codes q - 8 [sub-block 8, input 32, row 8] int8, sc [8, 8], mn [8, 8], d [8], dmin [8]."""
    nib = np.empty(2048, np.uint8)
    nib[0::2] = group[:1024] & 15
    nib[1::2] = group[:1024] >> 4
    q = ((nib ^ 8).astype(np.int8) - 8).reshape(8, 32, 8)
    sc = group[1024:1088].reshape(8, 8).astype(np.int64)
    mn = group[1088:1152].reshape(8, 8).astype(np.int64)
    d = group[1152:1168].copy().view("<f2").astype(np.float32)
    dmin = group[1168:1184].copy().view("<f2").astype(np.float32)
    return q, sc, mn, d, dmin


def split(x):
    """x int -> h, l with x = 256 h + l, both inside int8."""
    x = np.asarray(x).astype(np.int64)
    if x.min(initial=0) < X_MIN or x.max(initial=0) > X_MAX:
        raise ValueError(f"activation outside {X_MIN}..{X_MAX}")
    l = ((x + 128) & 255) - 128
    return (x - l) >> 8, l


def gemv_int(group, x):
    """The core's integer results for one group; x int [seqs, 256]. Every value is [seqs, 8 rows], int64."""
    q, sc, mn, _, _ = fields(group)
    h, l = (v.reshape(-1, 8, 32) for v in split(x))
    q = q.astype(np.int64)
    ch, cl = np.einsum("sji,jir->sjr", h, q), np.einsum("sji,jir->sjr", l, q)       # [seq, sub-block, row]
    hs, ls = h.sum(-1), l.sum(-1)                                                   # [seq, sub-block]
    r = dict(Th=(ch * sc).sum(1), Tl=(cl * sc).sum(1), Uh=hs @ sc, Ul=ls @ sc, Mh=hs @ mn, Ml=ls @ mn,
             Ph=ch.sum(1), Pl=cl.sum(1))
    assert all(np.abs(v).max() < 2**31 for v in r.values())
    return r


def finish(group, r):
    """The rows' results from the integers, float64: y [seqs, 8] = W x for this group's 256 inputs."""
    _, _, _, d, dmin = fields(group)
    t = 256 * (r["Th"] + 8 * r["Uh"]) + r["Tl"] + 8 * r["Ul"]
    return d.astype(np.float64) * t - dmin.astype(np.float64) * (256 * r["Mh"] + r["Ml"])


def stream_bytes(g):
    """Bytes of each tensor format a token passes through the cores, the token embedding counted as the LM head."""
    by = {}
    for t in g.tensors.values():
        if len(t.shape) == 2 and t.shape[0] > 64 and "conv1d" not in t.name:
            e = by.setdefault(t.type_name, dict(tensors=0, weights=0, bytes=0))
            e["tensors"] += 1
            e["weights"] += t.shape[0] * t.shape[1]
            e["bytes"] += t.nbytes
    return by


def main():
    from ref import MODEL
    g = gguf.Gguf(MODEL)
    by = stream_bytes(g)
    head = g["token_embd.weight"]
    for k, e in sorted(by.items()):
        print(f"{k}: {e['tensors']} matrices, {e['weights'] / 1e6:.1f} M weights, {e['bytes'] / 1e6:.1f} MB")
    total = sum(e["bytes"] for e in by.values())
    print(f"all matrices: {total / 1e6:.1f} MB per token; LM head ({head.type_name}) {head.nbytes / 1e6:.1f} MB of it")
    q4 = by["Q4_K"]["bytes"]
    print(f"Q4_K as groups of {GROUP_BYTES} bytes: {q4 * GROUP_BYTES / 1152 / 1e6:.1f} MB (+{q4 * 32 / 1152 / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
