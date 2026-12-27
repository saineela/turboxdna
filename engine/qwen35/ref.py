"""CPU reference for Qwen3.5 (llama.cpp architecture qwen35): numpy float32, straight from the GGUF file.

    python engine/qwen35/ref.py --prompt "The capital of France is" --tokens 8
    python engine/qwen35/ref.py --chat "Name three colours." --tokens 24

What it is for: the numbers every NPU kernel of this model is checked against, and a place to try how speculative
decoding rolls the recurrent state back. It is slow on purpose (every weight is dequantized again on each pass, so
RAM stays near the size of the file's mapped pages plus one matrix); 4 threads, see --threads.

The model, per layer (x is the residual stream, 2560 wide; 32 layers, every fourth with full attention):

    h = rmsnorm(x) * attn_norm
    linear layers (Gated DeltaNet):
        qkv = Wqkv h (8192), z = Wgate h (4096), b = Wbeta h (32), a = Walpha h (32)
        c   = silu(conv(qkv))            depthwise, kernel 4 over this and the last 3 tokens' qkv
        q, k: 16 heads of 128, L2-normalized; q also scaled by 1/sqrt(128).  v: 32 heads of 128
        per value head p (its key head is p % 16 in the file's order):
            S  = S * exp(g)              g = ssm_a * softplus(a + dt_bias), one scalar per head
            d  = (v - S^T k) * sigmoid(b)
            S  = S + k d^T               S: 128 x 128 per head, float32
            o  = S^T q
        y = Wout (rmsnorm(o) * ssm_norm * silu(z))
    attention layers:
        q, gate = Wq h (16 heads of 256 each), k = Wk h, v = Wv h (4 heads of 256)
        q, k: rmsnorm per head, then RoPE on the first 64 of 256 dimensions (theta 1e7)
        y = Wo (softmax(q k^T / 16) v * sigmoid(gate))
    x = x + y;  x = x + Wdown (silu(Wgate h2) * Wup h2),  h2 = rmsnorm(x) * post_attention_norm
    logits = token_embd (rmsnorm(x) * output_norm)         the LM head is the embedding matrix

Checked against transformers' Qwen3_5ForCausalLM on a small random model (tests/test_qwen_ref.py). In the file the
norm weights already hold 1 + weight, ssm_a holds -exp(A_log), and the value heads are in "tiled" order (checked
against the official A_log of layer 0).

Rolling back: a GDN step changes the state by S <- S * exp(g) + k d^T. `State` keeps the committed S and a log of
(exp(g), k, d) per pending token; commit(n) applies the first n entries, in order, with the same two operations the
step itself used, and drops the rest. The result is bit for bit the state of a run that never saw the dropped tokens.
A log entry is 32 x 257 floats per layer (0.79 MB per token for 24 layers) against 50.3 MB of state.
"""
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

if __name__ == "__main__":  # the 4 worker threads are ours: keep the BLAS behind numpy at one thread each
    for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(_v, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gguf  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
MODEL_DIR = ROOT / "models" / "qwen3.5-4b"
MODEL = MODEL_DIR / "Qwen3.5-4B-Q4_K_M.gguf"
CHUNK_WEIGHTS = 4_000_000  # weights dequantized at a time per thread: 16 MB of float32, about 80 MB with temporaries
MIN_FREE_GB = 4.5          # refuse to start below this: others on this machine stop below 2.5 GB free
f32 = np.float32


class Config:
    def __init__(self, **kw):
        self.__dict__.update(kw)

    @classmethod
    def from_gguf(cls, g):
        m, a = g.meta, g.meta["general.architecture"]
        if a != "qwen35":
            raise ValueError(f"architecture {a}, expected qwen35")
        n = int(m["qwen35.block_count"])
        return cls(n_layer=n, n_embd=int(m["qwen35.embedding_length"]), n_ff=int(m["qwen35.feed_forward_length"]),
                   n_head=int(m["qwen35.attention.head_count"]), n_head_kv=int(m["qwen35.attention.head_count_kv"]),
                   head_dim=int(m["qwen35.attention.key_length"]), rope_dim=int(m["qwen35.rope.dimension_count"]),
                   rope_theta=float(m["qwen35.rope.freq_base"]), eps=float(m["qwen35.attention.layer_norm_rms_epsilon"]),
                   conv_kernel=int(m["qwen35.ssm.conv_kernel"]), gdn_dim=int(m["qwen35.ssm.state_size"]),
                   gdn_k_heads=int(m["qwen35.ssm.group_count"]), gdn_v_heads=int(m["qwen35.ssm.time_step_rank"]),
                   linear=[f"blk.{i}.ssm_out.weight" in g for i in range(n)], v_tiled=True,
                   eos=int(m.get("tokenizer.ggml.eos_token_id", -1)))


class GgufWeights:
    """Weights read from the file each time they are used."""

    def __init__(self, g, threads=4):
        self.g, self.pool = g, ThreadPoolExecutor(threads)

    def vec(self, name):
        return self.g[name].f32()

    def embed(self, tokens):
        t = self.g["token_embd.weight"]
        return np.concatenate([t.rows(int(i), int(i) + 1) for i in tokens])

    def matmul(self, name, x):
        """x [T, inputs] -> [T, outputs]"""
        t = self.g[name]
        rows, step = t.shape[0], max(1, CHUNK_WEIGHTS // t.shape[1])
        xt = np.ascontiguousarray(x.T)
        parts = self.pool.map(lambda r: t.rows(r, min(rows, r + step)) @ xt, range(0, rows, step))
        return np.concatenate(list(parts)).T


class DictWeights:
    """Weights held as float32 arrays under the file's tensor names (tests)."""

    def __init__(self, tensors):
        self.t = {k: np.asarray(v, dtype=f32) for k, v in tensors.items()}

    def vec(self, name):
        return self.t[name]

    def embed(self, tokens):
        return self.t["token_embd.weight"][np.asarray(tokens)]

    def matmul(self, name, x):
        return x @ self.t[name].T


class State:
    """Everything a sequence carries: KV cache per attention layer, conv window and recurrent state per GDN layer.

    The recurrent state is the committed S plus a log of the pending tokens' updates; see the module text."""

    def __init__(self, cfg):
        self.cfg, self.pos = cfg, 0
        self.committed = 0                    # tokens whose GDN updates are in S
        c = cfg
        conv = 2 * c.gdn_k_heads * c.gdn_dim + c.gdn_v_heads * c.gdn_dim
        self.S = {i: np.zeros((c.gdn_v_heads, c.gdn_dim, c.gdn_dim), f32) for i in range(c.n_layer) if c.linear[i]}
        self.log = {i: [] for i in self.S}    # per pending token: (exp(g) [H], k [H, D], d [H, D])
        self.conv = {i: np.zeros((0, conv), f32) for i in self.S}   # qkv of every token since the last commit + 3
        self.k = {i: np.zeros((0, c.n_head_kv, c.head_dim), f32) for i in range(c.n_layer) if not c.linear[i]}
        self.v = {i: np.zeros((0, c.n_head_kv, c.head_dim), f32) for i in self.k}

    def commit(self, n=None):
        """Make the first n pending tokens permanent (default: all) and forget the others."""
        pending = self.pos - self.committed
        n = pending if n is None else n
        if not 0 <= n <= pending:
            raise ValueError(f"commit({n}) with {pending} pending tokens")
        keep = self.committed + n
        for i, S in self.S.items():
            for e, k, d in self.log[i][:n]:
                S *= e[:, None, None]
                S += k[:, :, None] * d[:, None, :]
            self.log[i] = []
            w = self.conv[i][:len(self.conv[i]) - (pending - n)]
            self.conv[i] = w[-(self.cfg.conv_kernel - 1):]
        for i in self.k:
            self.k[i], self.v[i] = self.k[i][:keep], self.v[i][:keep]
        self.pos = self.committed = keep

    def live(self, i):
        """The recurrent state of layer i after all pending tokens (a copy)."""
        S = self.S[i].copy()
        for e, k, d in self.log[i]:
            S *= e[:, None, None]
            S += k[:, :, None] * d[:, None, :]
        return S


def rmsnorm(x, w, eps):
    return x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True, dtype=f32) + f32(eps))) * w


def sigmoid(x):
    return (1.0 / (1.0 + np.exp(-x))).astype(f32)


def silu(x):
    return x * sigmoid(x)


def softplus(x):
    return np.where(x > 20, x, np.log1p(np.exp(np.minimum(x, 20)))).astype(f32)


class Model:
    def __init__(self, cfg, weights):
        self.c, self.w = cfg, weights
        half = cfg.rope_dim // 2
        self.inv_freq = (1.0 / cfg.rope_theta ** (np.arange(half, dtype=np.float64) / half)).astype(f32)

    def new_state(self):
        return State(self.c)

    # -- layers --------------------------------------------------------------------------------------------------

    def gdn(self, i, h, st):
        c, w, p = self.c, self.w, f"blk.{i}."
        T, H, D, KH = len(h), c.gdn_v_heads, c.gdn_dim, c.gdn_k_heads
        qkv = w.matmul(p + "attn_qkv.weight", h)
        z = w.matmul(p + "attn_gate.weight", h).reshape(T, H, D)
        beta = sigmoid(w.matmul(p + "ssm_beta.weight", h))
        g = w.vec(p + "ssm_a") * softplus(w.matmul(p + "ssm_alpha.weight", h) + w.vec(p + "ssm_dt.bias"))
        K = c.conv_kernel
        seq = np.concatenate([st.conv[i], qkv])
        st.conv[i] = seq
        pad = np.concatenate([np.zeros((max(0, K - 1 + T - len(seq)), seq.shape[1]), f32), seq])[-(K - 1 + T):]
        kern = w.vec(p + "ssm_conv1d.weight")                       # [channels, K]; tap K - 1 is the current token
        conv = silu(sum(pad[j:j + T] * kern[:, j] for j in range(K)).astype(f32))
        q = conv[:, :KH * D].reshape(T, KH, D)
        k = conv[:, KH * D:2 * KH * D].reshape(T, KH, D)
        v = conv[:, 2 * KH * D:].reshape(T, H, D)
        q = q * (1.0 / np.sqrt(np.sum(q * q, -1, keepdims=True) + f32(1e-6))) * f32(D ** -0.5)
        k = k * (1.0 / np.sqrt(np.sum(k * k, -1, keepdims=True) + f32(1e-6)))
        heads = np.arange(H) % KH if c.v_tiled else np.arange(H) // (H // KH)
        q, k = q[:, heads], k[:, heads]
        S = st.live(i)
        out = np.empty((T, H, D), f32)
        for t in range(T):
            e = np.exp(g[t]).astype(f32)
            S *= e[:, None, None]
            d = (v[t] - np.einsum("hkv,hk->hv", S, k[t])) * beta[t][:, None]
            S += k[t][:, :, None] * d[:, None, :]
            out[t] = np.einsum("hkv,hk->hv", S, q[t])
            st.log[i].append((e, k[t].copy(), d.astype(f32)))
        out = rmsnorm(out, w.vec(p + "ssm_norm.weight"), c.eps) * silu(z)
        return w.matmul(p + "ssm_out.weight", out.reshape(T, H * D).astype(f32))

    def rope(self, x, pos):
        """x [T, heads, head_dim]: rotate dimension pairs (j, j + rope_dim / 2) of the first rope_dim dimensions."""
        half = self.c.rope_dim // 2
        ang = pos[:, None].astype(f32) * self.inv_freq
        cos, sin = np.cos(ang)[:, None, :], np.sin(ang)[:, None, :]
        a, b = x[..., :half], x[..., half:2 * half]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin, x[..., 2 * half:]], -1).astype(f32)

    def attention(self, i, h, st, pos):
        c, w, p = self.c, self.w, f"blk.{i}."
        T, NH, NKV, HD = len(h), c.n_head, c.n_head_kv, c.head_dim
        qg = w.matmul(p + "attn_q.weight", h).reshape(T, NH, 2 * HD)
        q, gate = qg[..., :HD], qg[..., HD:]
        q = self.rope(rmsnorm(q, w.vec(p + "attn_q_norm.weight"), c.eps), pos)
        k = w.matmul(p + "attn_k.weight", h).reshape(T, NKV, HD)
        k = self.rope(rmsnorm(k, w.vec(p + "attn_k_norm.weight"), c.eps), pos)
        v = w.matmul(p + "attn_v.weight", h).reshape(T, NKV, HD)
        st.k[i] = np.concatenate([st.k[i], k])
        st.v[i] = np.concatenate([st.v[i], v])
        kv = np.arange(NH) // (NH // NKV)
        s = np.einsum("thd,phd->thp", q, st.k[i][:, kv]) * f32(HD ** -0.5)       # [T, heads, positions]
        s = np.where(np.arange(len(st.k[i]))[None, None, :] > pos[:, None, None], -np.inf, s)
        s = np.exp(s - s.max(-1, keepdims=True))
        s = (s / s.sum(-1, keepdims=True)).astype(f32)
        out = np.einsum("thp,phd->thd", s, st.v[i][:, kv]) * sigmoid(gate)
        return w.matmul(p + "attn_output.weight", out.reshape(T, NH * HD).astype(f32))

    # -- passes --------------------------------------------------------------------------------------------------

    def hidden(self, tokens, st):
        """Run the tokens through all layers; they stay pending in st. Returns the final hidden states [T, n_embd]."""
        c, w = self.c, self.w
        tokens = np.asarray(tokens)
        pos = st.pos + np.arange(len(tokens))
        x = w.embed(tokens).astype(f32)
        for i in range(c.n_layer):
            p = f"blk.{i}."
            h = rmsnorm(x, w.vec(p + "attn_norm.weight"), c.eps).astype(f32)
            x = x + (self.gdn(i, h, st) if c.linear[i] else self.attention(i, h, st, pos))
            h = rmsnorm(x, w.vec(p + "post_attention_norm.weight"), c.eps).astype(f32)
            x = x + w.matmul(p + "ffn_down.weight",
                             silu(w.matmul(p + "ffn_gate.weight", h)) * w.matmul(p + "ffn_up.weight", h))
        st.pos += len(tokens)
        return rmsnorm(x, w.vec("output_norm.weight"), c.eps).astype(f32)

    def logits(self, hidden):
        name = "output.weight" if "output.weight" in getattr(self.w, "g", getattr(self.w, "t", {})) else "token_embd.weight"
        return self.w.matmul(name, hidden)

    def forward(self, tokens, st, last_only=True):
        h = self.hidden(tokens, st)
        return self.logits(h[-1:] if last_only else h)


def generate(model, st, prompt, n, verify=None, log=lambda *a: None):
    """Greedy decoding. verify(tokens so far) -> draft tokens for the next pass, or None for plain decoding.

    With drafts a pass runs [token, draft 1, ...] at once; a draft is kept while it is the token the model itself
    predicts at its position, then the state is rolled back to the kept tokens. The output equals plain decoding.
    """
    out, passes = [], 0
    nxt = int(np.argmax(model.forward(prompt, st)[-1]))
    st.commit()
    while len(out) < n:
        out.append(nxt)
        if nxt == model.c.eos or len(out) == n:
            break
        drafts = list(verify(out) if verify else [])[:n - len(out) - 1]
        t0 = time.time()
        lg = model.forward([nxt] + drafts, st, last_only=False)
        passes += 1
        best = [int(x) for x in np.argmax(lg, -1)]
        kept = 0
        while kept < len(drafts) and drafts[kept] == best[kept]:
            kept += 1
        st.commit(1 + kept)
        out += drafts[:kept]
        nxt = best[kept]
        log(f"pass {passes}: {1 + len(drafts)} rows, {kept} drafts kept, {time.time() - t0:.1f} s")
    return out[:n], passes


def chat_prompt(text, think=False):
    """The file's chat template for one user turn (the same text as its Jinja template gives for this case)."""
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n" + ("" if think else "\n</think>\n\n")


def free_gb():
    import ctypes

    class MS(ctypes.Structure):
        _fields_ = [("n", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [(f"v{i}", ctypes.c_ulonglong) for i in range(7)]

    m = MS()
    m.n = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m.v1 / 2**30


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default=str(MODEL))
    ap.add_argument("--prompt", help="raw text to continue")
    ap.add_argument("--chat", help="one user message, in the model's chat format")
    ap.add_argument("--tokens", type=int, default=8)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--repeat-drafts", type=int, default=0,
                    help="verify this many draft tokens per pass, guessed by repeating the last token (a rollback demo)")
    a = ap.parse_args()
    if free_gb() < MIN_FREE_GB:
        print(f"only {free_gb():.1f} GB of RAM free, {MIN_FREE_GB} wanted: not started")
        return 3
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(Path(a.model).with_name("tokenizer.json")))
    g = gguf.Gguf(a.model)
    model = Model(Config.from_gguf(g), GgufWeights(g, a.threads))
    text = chat_prompt(a.chat) if a.chat else (a.prompt or "The capital of France is")
    ids = tok.encode(text, add_special_tokens=False).ids
    print(f"prompt: {len(ids)} tokens {ids[:16]}", flush=True)
    t0 = time.time()
    verify = (lambda out: [out[-1]] * a.repeat_drafts) if a.repeat_drafts else None
    out, passes = generate(model, model.new_state(), ids, a.tokens, verify, log=lambda *x: print(*x, flush=True))
    print(f"tokens: {out}")
    print(f"text: {tok.decode(out)!r}")
    print(f"{passes + 1} passes in {time.time() - t0:.0f} s, {free_gb():.1f} GB of RAM free at the end")
    return 0


if __name__ == "__main__":
    sys.exit(main())
