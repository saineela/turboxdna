"""The EAGLE-3 draft head (models/draft-eagle3, one transformer layer) on the CPU, for the k-row engine's accept loop.

  head = Eagle3Head()                 # int4 weights (the engine's recipe), AVX-512 kernel ngpu/head_kern.cc, 3 threads
  head.reset(prompt_ids)
  head.observe(0, eng.hidden)         # final hidden states of positions 0, 1, ..; the only thing it needs from the engine
  head.push(tok)                      # every accepted token
  toks, probs = head.draft(3)         # guesses for the tokens after the last pushed one, and the head's probability of each

The head was trained on three inner hidden states of the target. The engine gives the host only the final one, so a linear map
(ngpu/head_fit.py) makes the head's fused input from the final state and the token's embedding.

Its cache holds one key and value row per position, made from real hidden states only: rows of guessed tokens live in draft() and
are dropped when it returns, so a rejected guess leaves nothing behind. Rows are made when a draft is asked for, not when hidden
states arrive: while lookup drafts, the head costs a copy of 8 KB per token. warm() makes the rows that can be made on another
thread, for the prompt: its hidden states arrive pass by pass, and the CPU is free while the NPU runs the next one.

Without a compiler or without AVX-512 the same arithmetic runs in numpy (slow; the tests use it too).
"""
import ctypes
import functools
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HEAD = os.path.join(ROOT, "models", "draft-eagle3")
TARGET = os.path.join(ROOT, "models", "llama-3.2-1b-instruct")
WORK = os.path.join(ROOT, "cache", "head-eagle3")
MAP = os.path.join(WORK, "map.safetensors")
SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "head_kern.cc")
D, NH, NKV, HD, EPS = 2048, 32, 8, 64, 1e-5
THREADS = 3
BUILD_SECONDS = 180
BOS = 128000


# ---- files ----
def st_arrays(path):
    """{name: array} of a .safetensors file, memory-mapped, nothing copied. bf16 comes as uint16 bits"""
    with open(path, "rb") as f:
        n = int.from_bytes(f.read(8), "little")
        head = json.loads(f.read(n))
    kinds = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "I64": np.int64, "BOOL": np.bool_, "U8": np.uint8,
             "I8": np.int8, "I32": np.int32}
    raw = np.memmap(path, np.uint8, "r", offset=8 + n)
    out = {}
    for name, d in head.items():
        if name != "__metadata__":
            a, b = d["data_offsets"]
            out[name] = raw[a:b].view(kinds[d["dtype"]]).reshape(d["shape"])
    return out


def bf16_f32(bits):
    """bf16 bits (uint16) -> f32"""
    return (np.asarray(bits).astype(np.uint32) << 16).view(np.float32)


def as_f32(a):
    return bf16_f32(a) if a.dtype == np.uint16 else np.asarray(a, np.float32)


# ---- int4 ----
def q4(W):
    """the engine's rtn_v1 rounding of W [N, K] f32: (q int8 in -8 .. 7, scale f32 [N, K / 128])"""
    from .eval import model as m
    q, s = m.q4(torch.from_numpy(np.array(W, np.float32)))
    return q.numpy(), s.numpy()


class Mat:
    """an int4 matrix: nib [rows, cols / 2] uint8 (two weights a byte, each + 8), scale [rows, cols / 128] f32"""

    def __init__(self, nib, scale):
        self.nib, self.scale = np.ascontiguousarray(nib), np.ascontiguousarray(scale, np.float32)
        self.rows, self.cols = self.nib.shape[0], 2 * self.nib.shape[1]
        self._f32 = None

    @classmethod
    def of(cls, W):
        q, s = q4(W)
        u = (q + 8).astype(np.uint8)
        return cls(u[:, 0::2] | (u[:, 1::2] << 4), s)

    def f32(self):
        """the rounded weights as f32 [rows, cols] (numpy path; kept)"""
        if self._f32 is None:
            q = np.empty((self.rows, self.cols), np.float32)
            q[:, 0::2] = (self.nib & 15).astype(np.float32) - 8
            q[:, 1::2] = (self.nib >> 4).astype(np.float32) - 8
            self._f32 = (q.reshape(self.rows, -1, 128) * self.scale[:, :, None]).reshape(self.rows, self.cols)
        return self._f32


def build_kernel(log=None):
    """path of the kernel DLL, built with cl if it is not there; None if that is not possible"""
    with open(SRC, "rb") as f:
        tag = hashlib.sha256(f.read()).hexdigest()[:12]
    dll = os.path.join(WORK, f"head_kern-{tag}.dll")
    if os.path.exists(dll):
        return dll
    os.makedirs(WORK, exist_ok=True)
    cl = shutil.which("cl")
    tmp = f"{dll[:-4]}.{os.getpid()}.tmp.dll"   # a build that is cut off never leaves the DLL's own name behind
    cmd = f'cl /nologo /O2 /arch:AVX512 /EHsc /MT /LD "{SRC}" /Fe:"{tmp}" /Fo:"{tmp}.obj"'
    if not cl:
        vc = os.environ.get("VCVARS") or r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
        if not os.path.exists(vc):
            return None
        cmd = f'"{vc}" >nul && {cmd}'
    bat = tmp + ".build.cmd"
    with open(bat, "w") as f:
        f.write("@echo off\n" + cmd + "\n")
    p = subprocess.Popen(["cmd", "/c", bat], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, cwd=WORK)
    try:
        text = p.communicate(timeout=BUILD_SECONDS)[0]
    except subprocess.TimeoutExpired:
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)   # cmd and its cl
        p.kill()
        p.communicate()
        if log:
            log(f"head kernel build: not done after {BUILD_SECONDS} s, stopped")
        return None
    if log:
        log(f"head kernel build: exit {p.returncode} {text.strip()[-300:]}")
    if p.returncode or not os.path.exists(tmp):
        return None
    try:
        os.replace(tmp, dll)
    except OSError:                  # another process put it there first and has it loaded
        if not os.path.exists(dll):
            raise
    return dll


def screen_top(log=None):
    """engine/host_work.candidates in the kernel: f(raw, k) -> the ids (int32, ascending) or None; None if there is no kernel"""
    if not cpu_has_avx512():
        return None
    dll = build_kernel(log)
    if not dll:
        return None
    lib = ctypes.CDLL(dll)
    lib.hk_top.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]

    def top(raw, k):
        if raw.dtype != np.float32 or not raw.flags.c_contiguous:
            return None
        ids = np.empty(k, np.int32)
        return ids if lib.hk_top(raw.ctypes.data, len(raw), k, ids.ctypes.data) == k else None
    return top


def cpu_features():
    try:
        from numpy._core._multiarray_umath import __cpu_features__
    except ImportError:              # numpy 1
        from numpy.core._multiarray_umath import __cpu_features__
    return __cpu_features__


def cpu_has_avx512():
    """F and BW: the kernel is built with /arch:AVX512, which uses both"""
    f = cpu_features()
    return bool(f.get("AVX512F") and f.get("AVX512BW"))


class Kernel:
    """y = W x for int4 matrices. kind "avx512": the DLL; "numpy": f32 products of the same rounded weights"""

    def __init__(self, threads=THREADS, kind=None, log=None):
        self.lib = None
        if kind in (None, "avx512") and cpu_has_avx512():
            dll = build_kernel(log)
            if dll:
                self.lib = ctypes.CDLL(dll)
                self.lib.hk_mv4.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                            ctypes.c_int, ctypes.c_void_p]
                self.lib.hk_sign.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
                                             ctypes.c_void_p]
                self.lib.hk_attn.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int] * 5 + [ctypes.c_void_p]
                self.lib.hk_threads(int(threads))
        if kind == "avx512" and self.lib is None:
            raise RuntimeError("the AVX-512 head kernel could not be built or loaded")
        self.kind = "avx512" if self.lib is not None else "numpy"

    def mv(self, M, x, rows=None):
        """x [B, cols] f32 -> [B, rows] f32; rows: only the first rows of M"""
        rows = M.rows if rows is None else rows
        x = np.ascontiguousarray(x, np.float32)
        if self.lib is None:
            return x @ M.f32()[:rows].T
        y = np.empty((len(x), rows), np.float32)
        for i in range(0, len(x), 8):
            part = x[i:i + 8]
            if self.lib.hk_mv4(M.nib.ctypes.data, M.scale.ctypes.data, rows, M.cols, part.ctypes.data, len(part),
                               y[i:].ctypes.data):
                raise ValueError(f"hk_mv4 refused a matrix with {M.cols} columns")
        return y


    def attend(self, q, K, V, lo, n):
        """one position's attention: q [heads, HD], K and V [kv heads, cap, HD] (C order, f32), over cache rows lo .. lo + n - 1
        -> [heads, HD]"""
        q = np.ascontiguousarray(q, np.float32)
        out = np.empty_like(q)
        if self.lib.hk_attn(q.ctypes.data, K.ctypes.data, V.ctypes.data, K.shape[0], q.shape[0] // K.shape[0], K.shape[1], lo, n,
                            out.ctypes.data):
            raise ValueError("hk_attn refused the cache rows")
        return out

    def sign(self, bits, rowscale, x):
        """the 1-bit screen: x [cols] f32 -> [rows] f32, rowscale x (sum of x where the weight is positive - sum where not)"""
        y = np.empty(len(bits), np.float32)
        x = np.ascontiguousarray(x, np.float32)
        if self.lib.hk_sign(bits.ctypes.data, rowscale.ctypes.data, len(bits), 8 * bits.shape[1], x.ctypes.data, y.ctypes.data):
            raise ValueError("hk_sign refused the matrix")
        return y


# ---- the head's arithmetic ----
def rope_freq():
    f = 1.0 / 500000.0 ** (np.arange(0, HD, 2, dtype=np.float64) / HD)
    wl = 2 * np.pi / f
    smooth = (8192 / wl - 1.0) / 3.0
    return np.where(wl > 8192, f / 32.0, np.where(wl < 8192 / 4.0, f, (1 - smooth) * f / 32.0 + smooth * f)).astype(np.float32)


INV = rope_freq()


@functools.lru_cache(maxsize=64)
def _turn(pos):
    """cosines and sines [1, 1, HD] of one position: a step asks twice for the same one"""
    a = np.asarray([pos], np.float32)[:, None] * INV
    return np.tile(np.cos(a), 2)[:, None], np.tile(np.sin(a), 2)[:, None]


def rope(x, pos):
    """x [n, heads, HD], pos [n]"""
    if len(pos) == 1:
        c, s = _turn(int(pos[0]))
    else:
        a = np.asarray(pos, np.float32)[:, None] * INV   # f32 angles, as the head was trained with
        c, s = np.tile(np.cos(a), 2)[:, None], np.tile(np.sin(a), 2)[:, None]
    h = HD // 2
    return x * c + np.concatenate([-x[..., h:], x[..., :h]], -1) * s


def rms(x, w):
    if len(x) == 1:   # a step's row: two operations instead of six
        v = x[0]
        return x * (w * np.float32(1.0 / np.sqrt(float(np.dot(v, v)) / len(v) + EPS)))
    return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)) * w


def silu(x):
    return x / (1.0 + np.exp(-x))


def pack_weights(map_path=MAP, log=print):
    """the head's matrices rounded to int4 and packed, with the map: cache/head-eagle3/head-int4.npz, made once (about 30 s)"""
    out = os.path.join(WORK, "head-int4-v2.npz")
    src = os.path.join(HEAD, "model.safetensors")
    if os.path.exists(out) and os.path.getmtime(out) > max(os.path.getmtime(src), os.path.getmtime(map_path)):
        return out
    t0 = time.time()
    w = st_arrays(src)
    f = lambda n: as_f32(w[n])
    p = "midlayer."
    mats = {"kvq": np.concatenate([f(p + f"self_attn.{x}_proj.weight") for x in "kvq"]),
            "o": f(p + "self_attn.o_proj.weight"),
            "gu": np.concatenate([f(p + "mlp.gate_proj.weight"), f(p + "mlp.up_proj.weight")]),
            "down": f(p + "mlp.down_proj.weight"), "lm": f("lm_head.weight")}
    mp = st_arrays(map_path)
    mats["map"] = np.asarray(mp["weight"], np.float32)
    d = {"map_bias": np.asarray(mp["bias"], np.float32), "map_first": np.asarray(mp["first"], np.float32)}
    for n, W in mats.items():
        M = Mat.of(W)
        d["nib_" + n], d["scale_" + n] = M.nib, M.scale
        if n == "lm":   # the screen: the signs of the rounded weights and each row's mean size
            R = M.f32()
            d["lm_bits"] = np.packbits(R > 0, axis=1, bitorder="little")
            d["lm_rowscale"] = np.abs(R).mean(1).astype(np.float32)
    for n in ("midlayer.hidden_norm.weight", "midlayer.input_layernorm.weight", "midlayer.post_attention_layernorm.weight",
              "norm.weight"):
        d[n.replace("midlayer.", "").replace(".weight", "")] = f(n)
    d2t, t2d = np.asarray(w["d2t"]), np.asarray(w["t2d"]).astype(bool)
    want = np.flatnonzero(t2d)
    if np.array_equal(np.sort(d2t + np.arange(len(d2t))), want):  # some trainers store offsets, some the ids
        d2t = d2t + np.arange(len(d2t))
    assert np.array_equal(np.sort(d2t), want), "d2t does not match t2d"
    d["d2t"] = d2t.astype(np.int32)
    os.makedirs(WORK, exist_ok=True)
    np.savez(out + ".tmp.npz", **d)
    os.replace(out + ".tmp.npz", out)
    log(f"head weights packed to int4 in {time.time() - t0:.0f} s -> {out}")
    return out


class Eagle3Head:
    """see the module text. fused=True: observe() gets the head's fused input itself instead of final hidden states (tests)"""

    def __init__(self, threads=THREADS, kernel=None, weights=None, fused=False, emb=None, screen=128, window=0, log=print):
        """screen: the output layer (61 % of a step's weights) is first scored with 1-bit weights, and only the `screen` best
        rows with the int4 ones; 0: all rows with int4. The numpy path always scores all rows"""
        z = np.load(weights or pack_weights(log=log))
        self.k = Kernel(threads, kernel, log)
        self.m = {n[4:]: Mat(z[n], z["scale_" + n[4:]]) for n in z.files if n.startswith("nib_")}
        self.map_bias, self.map_first = z["map_bias"], z["map_first"]
        self.n_hidden, self.n_in, self.n_post, self.n_out = (z[n] for n in ("hidden_norm", "input_layernorm",
                                                                             "post_attention_layernorm", "norm"))
        self.d2t = z["d2t"]
        self.screen = screen if self.k.lib is not None and "lm_bits" in z.files and screen < self.m["lm"].rows else 0
        if self.screen:
            self.lm_bits, self.lm_rowscale = np.ascontiguousarray(z["lm_bits"]), np.ascontiguousarray(z["lm_rowscale"])
        self.emb = emb if emb is not None else st_arrays(os.path.join(TARGET, "model.safetensors"))["model.embed_tokens.weight"]
        self.fused, self.window = fused, window
        self.steps = self.calls = 0      # head steps and draft() calls so far
        self.seconds = 0.0               # time inside draft()
        self._job = self._failed = None  # warm()'s thread, and what went wrong in it
        self.reset([])

    def embed(self, ids):
        return as_f32(self.emb[np.asarray(ids, np.int64)])

    # ---- the sequence ----
    def _wait(self):
        """until warm()'s thread is done: everything else that touches the cache waits here first"""
        job, self._job = self._job, None
        if job is not None:
            job.join()
        failed, self._failed = self._failed, None
        if failed is not None:
            raise failed

    def warm(self):
        """start making the cache rows of all positions whose hidden state and next token are known, on another thread, and
        return. Only with the kernel: numpy would hold the interpreter"""
        a = min(self.nh, len(self.toks) - 1)
        if self.k.lib is None or a - 1 <= self.nkv:
            return
        self._wait()

        def work():
            try:
                self._catch_up(a)
            except Exception as e:   # shown by the next call
                self._failed = e
        self._job = threading.Thread(target=work, daemon=True)
        self._job.start()

    def reset(self, prompt=()):
        self._wait()
        self.toks = [int(t) for t in prompt]
        cap = 1024
        self.H = np.zeros((cap, D), np.float32)          # final hidden state (or fused input) per position
        self.K = np.zeros((NKV, cap, HD), np.float32)    # cache rows; row p is made from H[p], token p and token p + 1
        self.V = np.zeros((NKV, cap, HD), np.float32)
        self.nh = self.nkv = self.lo = 0                  # lo: the first cache row that exists

    def _room(self, n):
        cap = self.H.shape[0]
        if n > cap:
            cap = max(n, 2 * cap)
            for name in ("H",):
                a = np.zeros((cap, D), np.float32)
                a[:self.nh] = self.H[:self.nh]
                self.H = a
            for name in ("K", "V"):
                a = np.zeros((NKV, cap, HD), np.float32)
                a[:, :self.nkv] = getattr(self, name)[:, :self.nkv]
                setattr(self, name, a)

    def push(self, tok):
        self.toks.append(int(tok))

    def observe(self, t, rows):
        """rows [n, 2048]: the final hidden states of positions t .. t + n - 1, all of accepted tokens"""
        self._wait()
        rows = np.asarray(rows, np.float32)
        if t > self.nh:
            raise ValueError(f"hidden states from position {t}, but only {self.nh} are known")
        n = t + len(rows)
        self._room(n + 16)
        self.H[t:n] = rows
        self.nh = max(self.nh, n)
        self.nkv = min(self.nkv, t)   # a position given again: its rows are remade

    # ---- one layer ----
    def _fuse(self, p0, p1):
        """the head's fused input of positions p0 .. p1 - 1"""
        if self.fused:
            return self.H[p0:p1]
        x = np.concatenate([self.H[p0:p1], self.embed(self.toks[p0:p1])], 1)
        g = self.k.mv(self.m["map"], x) + self.map_bias
        if p0 == 0 and p1 > 0 and self.toks[0] == BOS:
            g[0] = self.map_first   # begin of text: always the same states, far from all others
        return g

    def _inputs(self, g, toks):
        return np.concatenate([rms(self.embed(toks), self.n_in), rms(g, self.n_hidden)], 1)

    def _catch_up(self, a):
        """cache rows up to a - 2; returns the fused input of row a - 1"""
        p0 = min(self.nkv, a - 1)                    # a second draft at the same place: only row a - 1 again
        g = self._fuse(p0, a)
        if len(g) > 1:
            h = self._inputs(g[:-1], self.toks[p0 + 1:a])
            kv = self.k.mv(self.m["kvq"], h, 2 * NKV * HD).reshape(len(h), 2, NKV, HD)
            self.K[:, p0:a - 1] = rope(kv[:, 0], np.arange(p0, a - 1)).transpose(1, 0, 2)
            self.V[:, p0:a - 1] = kv[:, 1].transpose(1, 0, 2)
            self.nkv = a - 1
        return g[-1:]

    def _step(self, x, tok, pos):
        """row pos: residual x [1, D] and token tok -> the new residual; writes cache row pos"""
        h = self._inputs(x, [tok])
        kvq = self.k.mv(self.m["kvq"], h)[0]
        k, v, q = kvq[:512].reshape(1, NKV, HD), kvq[512:1024].reshape(NKV, HD), kvq[1024:].reshape(1, NH, HD)
        self.K[:, pos] = rope(k, [pos])[0]
        self.V[:, pos] = v
        q = rope(q, [pos])[0]
        lo = max(self.lo, pos + 1 - self.window) if self.window else self.lo
        if self.k.lib is not None:
            a = self.k.attend(q, self.K, self.V, lo, pos + 1 - lo).reshape(1, D)
        else:   # torch's attention: its softmax is twice as fast as numpy's exp over 32 heads x some hundred positions
            a = F.scaled_dot_product_attention(torch.from_numpy(q.reshape(NKV, NH // NKV, HD)), torch.from_numpy(self.K[:, lo:pos + 1]),
                                               torch.from_numpy(self.V[:, lo:pos + 1])).numpy().reshape(1, D)
        x = x + self.k.mv(self.m["o"], a)
        gu = self.k.mv(self.m["gu"], rms(x, self.n_post))[0]
        return x + self.k.mv(self.m["down"], (silu(gu[:2 * D]) * gu[2 * D:])[None])

    def _pick(self, x):
        """(target token id, the head's probability of it; with the screen: its share among the screened rows)"""
        h = rms(x, self.n_out)
        lm = self.m["lm"]
        if self.screen:
            ids = np.argpartition(self.k.sign(self.lm_bits, self.lm_rowscale, h[0]), -self.screen)[-self.screen:]
            lg = self.k.mv(Mat(lm.nib[ids], lm.scale[ids]), h)[0]
            i = int(lg.argmax())
            return int(self.d2t[ids[i]]), float(1.0 / np.exp(lg - lg[i]).sum())
        lg = self.k.mv(lm, h)[0]
        i = int(lg.argmax())
        return int(self.d2t[i]), float(1.0 / np.exp(lg - lg[i]).sum())

    def ready(self):
        """can draft: the hidden states of all positions before the last token are known"""
        return len(self.toks) >= 2 and self.nh >= len(self.toks) - 1

    def draft(self, n, stop=None):
        """up to n guesses for the tokens after the last pushed one: (tokens, probabilities). stop(i, p, tokens): called after
        guess i (from 0) with the probabilities and guesses so far; True ends the draft there. [] if hidden states are missing"""
        if n < 1 or not self.ready():
            return [], []
        t0 = time.perf_counter()
        self._wait()
        a = len(self.toks) - 1                       # position of the last known token
        self._room(a + n + 16)
        x = self._step(self._catch_up(a), self.toks[a], a - 1)
        self.nkv = a                                 # row a - 1 is of real values: kept
        out, ps = [], []
        for i in range(n):
            tok, p = self._pick(x)
            out.append(tok)
            ps.append(p)
            self.steps += 1
            if i == n - 1 or (stop is not None and stop(i, ps, out)):
                break
            x = self._step(x, tok, a + i)            # a guessed row, above nkv: overwritten by the next draft
        self.calls += 1
        self.seconds += time.perf_counter() - t0
        return out, ps
