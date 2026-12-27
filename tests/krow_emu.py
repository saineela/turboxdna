"""engine/krow_*.py with the emulated cores in place of the NPU, and a small random model of Llama's shape for it."""
import sys
from pathlib import Path

import numpy as np
import torch
from ml_dtypes import bfloat16

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / p) for p in ("kernels", "engine", "tests/aie_emu")]
import host  # noqa: E402
import krow_design as kd  # noqa: E402
import krow_host as kh  # noqa: E402
import probe_krow as pk  # noqa: E402
import probe_lm2 as pl  # noqa: E402

VOCAB = 4096


class EmuNpu:
    """krow_engine.Npu's interface. Host and device memory are separate, so a missing sync shows"""

    def __init__(self, L, lane_runs):
        self.L, self.lane_runs, self.log = L, lane_runs, []
        self.host = [np.zeros(4 * n, np.uint8) for n in L.words()]
        self.device = [np.zeros(4 * n, np.uint8) for n in L.words()]

    def _copy(self, src, dst, i, at, n):
        s = slice(4 * at, None if n is None else 4 * (at + n))
        dst[i][s] = src[i][s]

    def to_device(self, i, at=0, n=None):
        self._copy(self.host, self.device, i, at, n)

    def from_device(self, i, at=0, n=None):
        self._copy(self.device, self.host, i, at, n)

    def run(self, k, words, label):
        self.log.append(label)
        host.execute(words, [d.view(np.int32) for d in self.device], self.lane_runs[k], kd.OBJ, k * 32)
        return 0.0


def lane_run(tmp, L, k):
    return host.build(tmp, "krow_full_core.cc", f"krow_full{k}", KR_K=k, KR_LAYERS=L.layers, KR_PANELS=L.panels, KR_EPS=f"{L.eps:.9g}f")


def streams(L, sizes, extra=()):
    """compiled and statically checked streams per size; builds the designs, no NPU"""
    out = {}
    for k in sizes:
        kernel = kd.build(L, k)
        assert kd.pc.check_cores(kernel) == []
        out[k] = kh.Streams(L, k, lambda t, kernel=kernel, k=k: kd.stream(kernel, k, t))
        bad, pending = out[k].check(extra)
        assert bad == [] and pending <= 4
    return out


class SmallModel:
    """2 layers, 4096 tokens, 128 positions, random int4 weights; reference() is a plain float version of it"""

    def __init__(self, seed=1):
        n = kd.HW_LAYER * kd.LANES * kd.OBJ
        # the layers in different buffers and at different offsets, the matrices in another order than in the design
        mats = dict(w13=0, w2=256 * 8 * kd.OBJ, qkv=384 * 8 * kd.OBJ, o=432 * 8 * kd.OBJ)
        self.L = kd.Layout(2, VOCAB // (64 * kd.LANES), 128, n, n + kd.OBJ, [(0, 0), (1, kd.OBJ)], mats, 1e-5)
        rng = np.random.default_rng(seed)
        self.wa, self.wb = np.zeros(self.L.wa_words, np.int32), np.zeros(self.L.wb_words, np.int32)
        self._fill(self.wa, rng, 0.006)
        self._fill(self.wb[kd.OBJ:], rng, 0.006)
        self.lm4 = np.zeros(self.L.panels * 8 * kd.LANES * kd.OBJ, np.int32)
        self._fill(self.lm4, rng, 0.01)
        lane = self.L.panels * 8 * kd.OBJ
        self.lm2 = np.concatenate([pl.pack2(self.lm4[l * lane:(l + 1) * lane]) for l in range(kd.LANES)])

        def bf(a):
            return a.astype(np.float32).astype(bfloat16).view(np.uint16)

        self.emb = bf(rng.standard_normal((VOCAB, kd.D)) * 0.3)
        self.norms = bf(rng.uniform(0.3, 0.7, (2 * self.L.layers + 1, kd.D)))
        a = np.outer(np.arange(128.0), 500000.0 ** (-np.arange(0, 64, 2) / 64))
        parts = []
        for v in (np.cos(a).astype(np.float32), np.sin(a).astype(np.float32)):
            hi = v.astype(bfloat16)
            parts += [hi, (v - hi.astype(np.float32)).astype(bfloat16)]
        self.rope = np.concatenate(parts, 1).view(np.uint16)
        self.cos, self.sin = (torch.from_numpy(f(a).astype(np.float32)) for f in (np.cos, np.sin))
        self.lm_rows = bf(self._dense(self.lm4, self.L.panels))
        self._ref = None

    @staticmethod
    def _fill(w, rng, scale):
        o = w.view(np.uint8).reshape(-1, 2112)
        b = np.frombuffer(rng.bytes(len(o) * 2048), np.uint8).reshape(-1, 2048).copy()
        b[b & 0xF0 == 0x80] &= 0x0F    # -8 becomes 0: a mean other than zero would make all positions' states alike
        b[b & 0x0F == 0x08] &= 0xF0
        o[:, :2048] = b
        o[:, 2048:] = rng.uniform(scale / 2, scale, (len(o), 32)).astype(np.float32).astype(bfloat16).view(np.uint8)

    @staticmethod
    def _dense(w, panels):
        """int4 objects of all lanes, `panels` of 8 objects each per lane -> [rows][2048]"""
        return pk.decode_weights(w.view(np.uint8)).reshape(kd.LANES * panels * 64, 2048).astype(np.float32)

    def dense(self, i, mat):
        b, _ = self.L.woff[i]
        at, n = self.L.weights(i, 0, mat)[1], kd.PANELS[mat]
        w = (self.wa, self.wb)[b][at:at + kd.LANES * n * (32 if mat == "w2" else 8) * kd.OBJ]
        if mat != "w2":
            return self._dense(w, n)
        return self._dense(w, 4 * n).reshape(-1, 4, 64, 2048).transpose(0, 2, 1, 3).reshape(2048, 8192)

    def engine(self, npu, streams, topk=64):
        for i, v in enumerate((self.wa, self.wb, self.lm2)):
            npu.host[i].view(np.int32)[:] = v
            npu.to_device(i)
        return kh.RowEngine(self.L, streams, npu, self.emb, self.norms, self.rope, self.lm_rows, True, VOCAB, topk)

    def reference(self, ids):
        """(final normed hidden states, logits) for every position of ids, in f32 with the dequantized weights"""
        if self._ref is None:
            self._ref = [{m: torch.from_numpy(self.dense(i, m)) for m in kd.PANELS} for i in range(self.L.layers)]
        n = len(ids)
        norms = kh.bf_torch(self.norms).float()

        def norm(x, j):
            return x * norms[j] / torch.sqrt((x * x).mean(-1, keepdim=True) + self.L.eps)

        def rot(v):  # [n][heads][64]
            c, s = self.cos[:n, None], self.sin[:n, None]
            a, b = v[..., :32], v[..., 32:]
            return torch.cat([a * c - b * s, b * c + a * s], -1)

        x = kh.bf_torch(self.emb[np.asarray(ids)]).float()
        for i, w in enumerate(self._ref):
            g = (norm(x, 2 * i) @ w["qkv"].T).view(n, 8, 6, 64)
            q, k, v = rot(g[:, :, :4].reshape(n, 32, 64)), rot(g[:, :, 4]), g[:, :, 5]
            s = torch.einsum("ahd,bhd->hab", q, k.repeat_interleave(4, 1)) / 8
            s = s.masked_fill(~torch.ones(n, n, dtype=torch.bool).tril(), -torch.inf).softmax(-1)
            x = x + torch.einsum("hab,bhd->ahd", s, v.repeat_interleave(4, 1)).reshape(n, -1) @ w["o"].T
            m = (norm(x, 2 * i + 1) @ w["w13"].T).view(n, 128, 2, 2, 2, 16)  # [64 channels][panel][core][gate, up][16]
            gate, up = (m[:, :, :, :, j].transpose(2, 3).reshape(n, 8192) for j in (0, 1))
            x = x + (torch.nn.functional.silu(gate) * up) @ w["w2"].T
        h = norm(x, 2 * self.L.layers)
        return h, h @ torch.from_numpy(np.ascontiguousarray(self.lm_rows)).view(torch.int16).view(torch.bfloat16).float().T
