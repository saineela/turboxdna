"""Read a GGUF file without loading it: metadata, tensor table, memory-mapped tensor bytes, K-quant dequantization.

Our own reader (the gguf Python package is not installed, and nothing needs installing for this). The file is
opened read-only. Only the header is memory-mapped; tensor bytes are read on demand, a range at a time, so that the
file's pages stay in the system's cache (which other programs can take back) and not in this process.

Formats (ggml-quants.c of llama.cpp, MIT; the formulas are the format's definition, the code is ours):

  Q4_K, 144 bytes per 256 weights of a row: d f16, dmin f16, 12 bytes with 8 six-bit scales and 8 six-bit minima,
        128 bytes of 4-bit codes.          w = (d * sc[j]) * q - (dmin * m[j]),   j = sub-block of 32, q in 0..15
  Q5_K, 176 bytes per 256 weights: as Q4_K, with 32 bytes holding a fifth bit per weight before the 128 bytes of
        low nibbles.                       w = (d * sc[j]) * q - (dmin * m[j]),   q in 0..31
  Q6_K, 210 bytes per 256 weights: 128 bytes low nibbles, 64 bytes high 2 bits, 16 int8 scales, d f16.
                                           w = (d * sc[j]) * (q - 32),            j = sub-block of 16, q in 0..63
  Q8_0, 34 bytes per 32 weights: d f16, 32 int8.   w = d * q
All arithmetic is done in float32 in the order above, so the values equal llama.cpp's dequantized weights bit for bit.
"""
import mmap
import struct
import threading
from pathlib import Path

import numpy as np

F32, F16, Q8_0, Q4_K, Q5_K, Q6_K, BF16 = 0, 1, 8, 12, 13, 14, 30
TYPE_NAME = {0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 10: "Q2_K", 11: "Q3_K",
             12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 30: "BF16"}
BLOCK = {F32: (1, 4), F16: (1, 2), BF16: (1, 2), Q8_0: (32, 34), Q4_K: (256, 144), Q5_K: (256, 176),
         Q6_K: (256, 210)}  # weights, bytes

_SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_NP = {0: "u1", 1: "i1", 2: "<u2", 3: "<i2", 4: "<u4", 5: "<i4", 6: "<f4", 7: "?", 10: "<u8", 11: "<i8", 12: "<f8"}


class Tensor:
    """One tensor of the file. shape is (rows, columns) = (outputs, inputs) for a matrix, as numpy would index it."""

    def __init__(self, name, shape, kind, read, nbytes):
        self.name, self.shape, self.kind, self._read, self.nbytes = name, shape, kind, read, nbytes

    @property
    def data(self):
        """All bytes of the tensor."""
        return self._read(0, self.nbytes)

    @property
    def type_name(self):
        return TYPE_NAME.get(self.kind, str(self.kind))

    def rows(self, r0=0, r1=None):
        """Rows r0..r1 as float32 [r1 - r0, columns] (a vector counts as one row)."""
        n_rows = self.shape[0] if len(self.shape) > 1 else 1
        cols = int(np.prod(self.shape[1:])) if len(self.shape) > 1 else self.shape[0]
        r1 = n_rows if r1 is None else r1
        per, size = BLOCK[self.kind]
        if cols % per:
            raise ValueError(f"{self.name}: {cols} columns are not whole {self.type_name} blocks")
        row_bytes = cols // per * size
        raw = np.frombuffer(self._read(r0 * row_bytes, (r1 - r0) * row_bytes), dtype=np.uint8)
        return dequantize(raw, self.kind).reshape(r1 - r0, cols)

    def f32(self):
        return self.rows().reshape(self.shape)


class Gguf:
    def __init__(self, path):
        self.path = Path(path)
        self._file = open(self.path, "rb")
        self._lock = threading.Lock()
        self._map = mmap.mmap(self._file.fileno(), 0, access=mmap.ACCESS_READ)
        m = memoryview(self._map)
        if bytes(m[:4]) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        self.version, n_tensors, n_kv = struct.unpack_from("<IQQ", m, 4)
        if self.version not in (2, 3):
            raise ValueError(f"{path}: GGUF version {self.version} is not supported")
        self._at = 24
        self.meta = {}
        for _ in range(n_kv):
            key = self._string(m)
            self.meta[key] = self._value(m, self._u32(m))
        infos = []
        for _ in range(n_tensors):
            name = self._string(m)
            n_dims = self._u32(m)
            dims = struct.unpack_from(f"<{n_dims}Q", m, self._at)
            self._at += 8 * n_dims
            kind = self._u32(m)
            (offset,) = struct.unpack_from("<Q", m, self._at)
            self._at += 8
            infos.append((name, dims, kind, offset))
        align = int(self.meta.get("general.alignment", 32))
        self.data_start = -(-self._at // align) * align
        self.tensors = {}
        for name, dims, kind, offset in infos:
            if kind not in BLOCK:
                raise ValueError(f"{name}: tensor type {TYPE_NAME.get(kind, kind)} is not supported")
            per, size = BLOCK[kind]
            n = int(np.prod(dims))
            start = self.data_start + offset
            if n % per or start + n // per * size > len(m):
                raise ValueError(f"{name}: tensor data does not fit the file")
            # GGUF lists dimensions innermost first: a matrix is (inputs, outputs)
            self.tensors[name] = Tensor(name, tuple(int(d) for d in reversed(dims)), kind,
                                        lambda off, count, start=start: self._read(start + off, count),
                                        n // per * size)
        m.release()
        self._map.close()

    def _read(self, at, count):
        with self._lock:
            self._file.seek(at)
            b = self._file.read(count)
        if len(b) != count:
            raise ValueError(f"{self.path}: short read at byte {at}")
        return b

    def _u32(self, m):
        (v,) = struct.unpack_from("<I", m, self._at)
        self._at += 4
        return v

    def _string(self, m):
        (n,) = struct.unpack_from("<Q", m, self._at)
        s = bytes(m[self._at + 8:self._at + 8 + n]).decode("utf-8", errors="replace")
        self._at += 8 + n
        return s

    def _value(self, m, kind):
        if kind == 8:
            return self._string(m)
        if kind == 9:
            item = self._u32(m)
            (n,) = struct.unpack_from("<Q", m, self._at)
            self._at += 8
            if item == 8:
                return [self._string(m) for _ in range(n)]
            a = np.frombuffer(m, dtype=_NP[item], count=n, offset=self._at).copy()
            self._at += a.nbytes
            return a
        fmt = _SCALAR[kind]
        (v,) = struct.unpack_from(fmt, m, self._at)
        self._at += struct.calcsize(fmt)
        return v

    def __getitem__(self, name):
        return self.tensors[name]

    def __contains__(self, name):
        return name in self.tensors


# ---------------------------------------------------------------------------------------------------------------
# Block formats

def _k_scales(s):
    """The 12 scale bytes of Q4_K / Q5_K blocks [n, 12] -> scales [n, 8], minima [n, 8], six bits each."""
    sc = np.empty((len(s), 8), np.uint8)
    mn = np.empty((len(s), 8), np.uint8)
    sc[:, :4] = s[:, 0:4] & 63
    mn[:, :4] = s[:, 4:8] & 63
    sc[:, 4:] = (s[:, 8:12] & 15) | ((s[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (s[:, 8:12] >> 4) | ((s[:, 4:8] >> 6) << 4)
    return sc, mn


def q5k_fields(raw):
    """Q5_K blocks [n, 176] -> d, dmin, sc, mn as q4k_fields, q [n, 256] uint8 (0..31)."""
    b = raw.reshape(-1, 176)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32).reshape(-1)
    sc, mn = _k_scales(b[:, 4:16])
    qh = b[:, 16:48]                                   # bit 2p of byte l: weight l of pair p's first half, 2p + 1: second
    qs = b[:, 48:176].reshape(-1, 4, 32)
    q = np.empty((len(b), 4, 2, 32), np.uint8)
    for p in range(4):
        q[:, p, 0] = (qs[:, p] & 15) | (((qh >> (2 * p)) & 1) << 4)
        q[:, p, 1] = (qs[:, p] >> 4) | (((qh >> (2 * p + 1)) & 1) << 4)
    return d, dmin, sc, mn, q.reshape(-1, 256)


def q4k_fields(raw):
    """Q4_K blocks [n, 144] -> d [n] f32, dmin [n] f32, sc [n, 8] uint8, mn [n, 8] uint8, q [n, 256] uint8 (0..15).

    Weight i of a block has code q[i], scale sc[i // 32] and minimum mn[i // 32].
    """
    b = raw.reshape(-1, 144)
    d = b[:, 0:2].copy().view("<f2").astype(np.float32).reshape(-1)
    dmin = b[:, 2:4].copy().view("<f2").astype(np.float32).reshape(-1)
    sc, mn = _k_scales(b[:, 4:16])
    qs = b[:, 16:144].reshape(-1, 4, 32)
    q = np.empty((len(b), 4, 2, 32), np.uint8)  # 64 weights share 32 bytes: low nibbles first, then high nibbles
    q[:, :, 0] = qs & 15
    q[:, :, 1] = qs >> 4
    return d, dmin, sc, mn, q.reshape(-1, 256)


def q6k_fields(raw):
    """Q6_K blocks [n, 210] -> d [n] f32, sc [n, 16] int8, q [n, 256] int8 (-32..31).

    Weight i of a block has code q[i] and scale sc[i // 16].
    """
    b = raw.reshape(-1, 210)
    ql = b[:, 0:128].reshape(-1, 2, 2, 32)    # half, byte group (l, l + 32), l
    qh = b[:, 128:192].reshape(-1, 2, 1, 32)
    sc = b[:, 192:208].copy().view(np.int8)
    d = b[:, 208:210].copy().view("<f2").astype(np.float32).reshape(-1)
    q = np.empty((len(b), 2, 4, 32), np.uint8)
    q[:, :, 0:2] = (ql & 15) | (((qh >> np.array([0, 2], np.uint8).reshape(1, 1, 2, 1)) & 3) << 4)
    q[:, :, 2:4] = (ql >> 4) | (((qh >> np.array([4, 6], np.uint8).reshape(1, 1, 2, 1)) & 3) << 4)
    return d, sc, (q.reshape(-1, 256).astype(np.int16) - 32).astype(np.int8)


def dequantize(raw, kind):
    """Bytes of whole blocks -> float32 weights, bit for bit llama.cpp's dequantize_row_*."""
    if kind == F32:
        return raw.view("<f4").astype(np.float32, copy=False)
    if kind == F16:
        return raw.view("<f2").astype(np.float32)
    if kind == BF16:
        return (raw.view("<u2").astype(np.uint32) << 16).view(np.float32)
    if kind == Q8_0:
        b = raw.reshape(-1, 34)
        d = b[:, 0:2].copy().view("<f2").astype(np.float32)
        return (d * b[:, 2:].view(np.int8).astype(np.float32)).reshape(-1)
    if kind in (Q4_K, Q5_K):
        d, dmin, sc, mn, q = q4k_fields(raw) if kind == Q4_K else q5k_fields(raw)
        d1 = d[:, None] * sc.astype(np.float32)
        m1 = dmin[:, None] * mn.astype(np.float32)
        w = d1[:, :, None] * q.reshape(-1, 8, 32).astype(np.float32) - m1[:, :, None]
        return w.reshape(-1)
    if kind == Q6_K:
        d, sc, q = q6k_fields(raw)
        w = (d[:, None] * sc.astype(np.float32))[:, :, None] * q.reshape(-1, 16, 16).astype(np.float32)
        return w.reshape(-1)
    raise ValueError(f"tensor type {TYPE_NAME.get(kind, kind)} is not supported")
