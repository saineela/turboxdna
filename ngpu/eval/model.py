"""Offline CPU emulation of our int4 Llama 3.2 1B target, layer by layer, and the two trained draft heads.

Own implementation (nothing is imported from upstream/ or research/). Used by collect.py.
The target runs over whole known token streams ("teacher forcing"), one layer of weights in memory at a time.
"""
import json
import math
import os

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODEL = os.path.join(ROOT, "models", "llama-3.2-1b-instruct")
WORK = os.path.join(ROOT, "cache", "draft-eval")
D, NL, NH, NKV, HD, V, EPS = 2048, 16, 32, 8, 64, 128256, 1e-5
MATS = {"q": "self_attn.q_proj", "k": "self_attn.k_proj", "v": "self_attn.v_proj", "o": "self_attn.o_proj",
        "gate": "mlp.gate_proj", "up": "mlp.up_proj", "down": "mlp.down_proj"}


def setup(threads=5):
    """leave some of the machine to others: fewer threads, below-normal priority"""
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    torch.set_num_threads(threads)
    torch.set_grad_enabled(False)


# ---- int4, the rtn_v1 recipe: signed int4, one bf16 scale per row per 128 inputs, best of 8 shrink factors ----
def q4(W, step=1024):
    """(q int8 [N, K], s f32 [N, K / 128])"""
    N, K = W.shape
    qs, ss = [], []
    for r in range(0, N, step):
        w = W[r:r + step].float().view(-1, K // 128, 128)
        amax = w.abs().amax(2).clamp_min(1e-12)
        best_e, best_s = torch.full_like(amax, math.inf), torch.zeros_like(amax)
        for a in (0.72, 0.76, 0.80, 0.84, 0.88, 0.92, 0.96, 1.00):
            s = (amax * (a / 7.5)).clamp_min(1e-12).bfloat16().float()
            e = (w - (w / s[..., None]).round().clamp(-8, 7) * s[..., None]).pow(2).sum(2)
            m = e < best_e
            best_e, best_s = torch.where(m, e, best_e), torch.where(m, s, best_s)
        qs.append((w / best_s[..., None]).round().clamp(-8, 7).to(torch.int8).view(-1, K))
        ss.append(best_s)
    return torch.cat(qs), torch.cat(ss)


def deq(W):
    """W after int4 rounding, f32"""
    q, s = q4(W)
    return (q.view(q.shape[0], -1, 128).float() * s[..., None]).view_as(q)


def ckpt():
    return safe_open(os.path.join(MODEL, "model.safetensors"), "pt")


def int4_file():
    """f16 copy of the int4 target's weights (q x scale has 11 significant bits, so f16 holds it), made once"""
    p = os.path.join(WORK, "target_int4_f16.safetensors")
    if not os.path.exists(p):
        out, worst = {}, 0.0
        with ckpt() as f:
            names = [f"model.layers.{i}.{m}.weight" for i in range(NL) for m in MATS.values()]
            for n in names + ["model.embed_tokens.weight"]:
                w = deq(f.get_tensor(n))
                out[n] = w.to(torch.float16)
                worst = max(worst, (out[n].float() - w).abs().max().item())
        save_file(out, p)
        print(f"wrote {p}; largest f16 storage error {worst:.2e}")
    return p


# ---- parts ----
def rms(x, w, eps=EPS):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * w


def rope_freq():
    f = 1.0 / 500000.0 ** (torch.arange(0, HD, 2).float() / HD)
    wl = 2 * math.pi / f
    smooth = (8192 / wl - 1.0) / (4.0 - 1.0)
    mid = (1 - smooth) * f / 32.0 + smooth * f
    return torch.where(wl > 8192, f / 32.0, torch.where(wl < 8192 / 4.0, f, mid))


INV = rope_freq()


def rope(x, pos):
    """x [..., HD]; pos broadcastable to x's leading dimensions"""
    a = pos[..., None].float() * INV
    c, s = torch.cat([a.cos()] * 2, -1), torch.cat([a.sin()] * 2, -1)
    h = HD // 2
    return x * c + torch.cat([-x[..., h:], x[..., :h]], -1) * s


def heads(x, n):
    return x.view(x.shape[0], n, HD).transpose(0, 1)  # [n, T, HD]


def target_streams(streams, capture=(2, 8, 13, 14), int4=True, bf=True, topk=8, log=print):
    """streams: list of token id lists. Per stream a dict: h<l> (hidden state entering layer l, bf16), h_final (after
    the last norm, bf16), top (topk ids by the engine's rule: int4 logits, best 64 rescored with the bf16 rows),
    margin (best minus second logit) at every position.
    bf: values between operations rounded to bf16, as on the NPU (the residual stream stays f32)."""
    b = (lambda x: x.bfloat16().float()) if bf else (lambda x: x)
    path = int4_file() if int4 else os.path.join(MODEL, "model.safetensors")
    out = [{} for _ in streams]
    with safe_open(path, "pt") as fw, ckpt() as fc:
        emb = fc.get_tensor("model.embed_tokens.weight")
        xs = [emb[torch.tensor(s)].float() for s in streams]
        for i in range(NL):
            p = f"model.layers.{i}."
            w = {k: fw.get_tensor(p + m + ".weight").float() for k, m in MATS.items()}
            n1 = fc.get_tensor(p + "input_layernorm.weight").float()
            n2 = fc.get_tensor(p + "post_attention_layernorm.weight").float()
            for j, x in enumerate(xs):
                if i in capture:
                    out[j][f"h{i}"] = x.bfloat16()
                pos = torch.arange(x.shape[0])
                h = b(rms(x, n1))
                q, k, v = (heads(b(h @ w[r].T), n) for r, n in (("q", NH), ("k", NKV), ("v", NKV)))
                q, k = rope(q, pos), b(rope(k, pos))
                k, v = k.repeat_interleave(NH // NKV, 0), v.repeat_interleave(NH // NKV, 0)
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(-1, D)
                x = x + b(b(a) @ w["o"].T)
                h = b(rms(x, n2))
                xs[j] = x + b(b(F.silu(b(h @ w["gate"].T)) * b(h @ w["up"].T)) @ w["down"].T)
            del w
        fin = fc.get_tensor("model.norm.weight").float()
        lens = [len(s) for s in streams]
        H = torch.cat([rms(x, fin) for x in xs]).bfloat16()
        lm = fw.get_slice("model.embed_tokens.weight")
        hf = H.float()
        vals = torch.full((len(H), 64), -math.inf)
        ids = torch.zeros((len(H), 64), dtype=torch.long)
        for r in range(0, V, 16384):
            lg = hf @ lm[r:min(r + 16384, V)].float().T
            t = lg.topk(64)
            va, ia = torch.cat([vals, t.values], 1), torch.cat([ids, t.indices + r], 1)
            t = va.topk(64)
            vals, ids = t.values, ia.gather(1, t.indices)
        if int4:
            for r in range(0, len(H), 256):
                vals[r:r + 256] = torch.einsum("nkd,nd->nk", emb[ids[r:r + 256]].float(), hf[r:r + 256])
        t = vals.topk(topk)
        ids = ids.gather(1, t.indices)
        for o, h, a, m in zip(out, H.split(lens), ids.split(lens), t.values.split(lens)):
            o["h_final"], o["top"], o["margin"] = h, a, m[:, 0] - m[:, 1]
    return out


class Head:
    """common: matrices as bf16 except the output layer (int4=True: every matrix rounded with the target's int4 recipe
    first), target embeddings"""

    def __init__(self, folder, int4=False):
        self.w = {}
        with safe_open(os.path.join(ROOT, "models", folder, "model.safetensors"), "pt") as f:
            for n in f.keys():
                t = f.get_tensor(n)
                if t.dtype == torch.bfloat16:
                    if int4 and t.dim() == 2 and t.shape[1] % 128 == 0:
                        t = deq(t)
                    t = t.float() if t.dim() < 2 or n in ("lm_head.weight", "confidence_head.proj.weight") else t.bfloat16()
                self.w[n] = t
        with ckpt() as f:
            self.emb = f.get_tensor("model.embed_tokens.weight")
        d2t = self.w["d2t"]
        # some trainers store offsets (target id = index + d2t[index]), some the ids; t2d tells which
        want = self.w["t2d"].bool().nonzero()[:, 0]
        self.offsets = torch.equal((d2t + torch.arange(len(d2t))).sort().values, want)
        if self.offsets:
            d2t = d2t + torch.arange(len(d2t))
        assert torch.equal(d2t.sort().values, want), "d2t does not match t2d"
        self.d2t = d2t
        self.t2d = self.w["t2d"].bool()

    def mm(self, x, name):
        return F.linear(x.bfloat16(), self.w[name]).float()

    def fuse(self, feats):
        """feats [T, 3 D] -> fc output [T, D]; [T, D] is taken as already fused (features.py)"""
        return feats if feats.shape[1] == D else self.mm(feats, "fc.weight")

    def mlp(self, p, x):
        return self.mm(F.silu(self.mm(x, p + "mlp.gate_proj.weight")) * self.mm(x, p + "mlp.up_proj.weight"), p + "mlp.down_proj.weight")

    def embed(self, ids):
        return self.emb[ids].float()


class Dspark(Head):
    """block drafter: [anchor, mask x 7] with context = target hidden states of all positions before the anchor"""

    def __init__(self, int4=False):
        super().__init__("draft-dspark", int4)
        with open(os.path.join(ROOT, "models", "draft-dspark", "config.json")) as f:
            c = json.load(f)
        self.B, self.mask = c["block_size"], c["mask_token_id"]
        self.layers = c["transformer_layer_config"]["num_hidden_layers"]

    def draft(self, tokens, feats, anchors, causal=False, chunk=24):
        """tokens [T] , feats [T, 3 D] f32 (hidden states entering 3 layers), anchors: positions of last known tokens.
        returns (drafts [A, B], confidence [A, B], probability of the drafted token [A, B], runner-up [A, B])"""
        w, B = self.w, self.B
        g = rms(self.fuse(feats), w["hidden_norm.weight"])
        T, cpos = len(g), torch.arange(len(g))
        kv = []
        for l in range(self.layers):
            p = f"layers.{l}.self_attn."
            k = rope(rms(heads(self.mm(g, p + "k_proj.weight"), NKV), w[p + "k_norm.weight"]), cpos)
            v = heads(self.mm(g, p + "v_proj.weight"), NKV)
            kv.append((k.repeat_interleave(4, 0), v.repeat_interleave(4, 0)))
        res = []
        for an in anchors.split(chunk):
            A = len(an)
            ids = torch.full((A, B), self.mask)
            ids[:, 0] = tokens[an]
            x = self.embed(ids).view(A * B, D)
            pos = (an[:, None] + torch.arange(B)).view(-1)
            ok = (cpos[None] < an[:, None]).repeat_interleave(B, 0)  # [A B, T]
            own = torch.arange(A).repeat_interleave(B)
            inb = own[:, None] == own[None]
            if causal:
                inb = inb & (pos[None] <= pos[:, None])
            mask = torch.cat([ok, inb], 1)
            for l in range(self.layers):
                p = f"layers.{l}."
                h = rms(x, w[p + "input_layernorm.weight"])
                q = rope(rms(heads(self.mm(h, p + "self_attn.q_proj.weight"), NH), w[p + "self_attn.q_norm.weight"]), pos)
                k = rope(rms(heads(self.mm(h, p + "self_attn.k_proj.weight"), NKV), w[p + "self_attn.k_norm.weight"]), pos)
                v = heads(self.mm(h, p + "self_attn.v_proj.weight"), NKV)
                K = torch.cat([kv[l][0], k.repeat_interleave(4, 0)], 1)
                VV = torch.cat([kv[l][1], v.repeat_interleave(4, 0)], 1)
                a = F.scaled_dot_product_attention(q, K, VV, attn_mask=mask).transpose(0, 1).reshape(-1, D)
                x = x + self.mm(a, p + "self_attn.o_proj.weight")
                x = x + self.mlp(p, rms(x, w[p + "post_attention_layernorm.weight"]))
            h = rms(x, w["norm.weight"])
            base = (h @ w["lm_head.weight"].T).view(A, B, -1)
            h = h.view(A, B, D)
            prev, dr, cf, pr, ru = tokens[an], [], [], [], []
            for i in range(B):
                m = w["markov_head.markov_w1.weight"][prev].float()
                lg = (base[:, i] + self.mm(m, "markov_head.markov_w2.weight")).softmax(-1)
                t = lg.topk(2)
                cf.append(torch.sigmoid(torch.cat([h[:, i], m], -1) @ w["confidence_head.proj.weight"][0]
                                        + w["confidence_head.proj.bias"]))
                prev = self.d2t[t.indices[:, 0]]
                dr.append(prev)
                pr.append(t.values[:, 0])
                ru.append(self.d2t[t.indices[:, 1]])
            res.append([torch.stack(z, 1) for z in (dr, cf, pr, ru)])
        return [torch.cat(z) for z in zip(*res)]


class Eagle3(Head):
    """one-layer autoregressive drafter; position p's input is fc(3 hidden states of p) and the token at p + 1"""

    def __init__(self, int4=False):
        super().__init__("draft-eagle3", int4)

    def layer(self, x, tok, pos, kv=None, mask=None):
        """returns (new residual, own (k, v)); kv: (K, V) [heads, T, HD] context; mask [rows, T + rows]"""
        w, p = self.w, "midlayer."
        h = torch.cat([rms(self.embed(tok), w[p + "input_layernorm.weight"]), rms(x, w[p + "hidden_norm.weight"])], -1)
        q = rope(heads(self.mm(h, p + "self_attn.q_proj.weight"), NH), pos)
        k = rope(heads(self.mm(h, p + "self_attn.k_proj.weight"), NKV), pos).repeat_interleave(4, 0)
        v = heads(self.mm(h, p + "self_attn.v_proj.weight"), NKV).repeat_interleave(4, 0)
        if kv is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, torch.cat([kv[0], k], 1), torch.cat([kv[1], v], 1), attn_mask=mask)
        x = x + self.mm(a.transpose(0, 1).reshape(-1, D), p + "self_attn.o_proj.weight")
        return x + self.mlp(p, rms(x, w[p + "post_attention_layernorm.weight"])), (k, v)

    def pick(self, x):
        t = (rms(x, self.w["norm.weight"]) @ self.w["lm_head.weight"].T).softmax(-1).topk(2)
        return self.d2t[t.indices], t.values

    def draft(self, tokens, feats, anchors, K=7):
        """anchor a (last known token): context rows 0 .. a - 1, whose tokens are 1 .. a.
        returns (drafts [A, K], probabilities [A, K], runner-ups [A, K])"""
        T = len(tokens)
        x, kv = self.layer(self.fuse(feats[:T - 1]), tokens[1:], torch.arange(T - 1))
        x = x[anchors - 1]
        A = len(anchors)
        ctx = torch.arange(T - 1)[None] <= (anchors - 1)[:, None]
        ck, cv, cm = kv[0], kv[1], ctx
        dr, pr, ru = [], [], []
        for i in range(K):
            t, p = self.pick(x)
            dr.append(t[:, 0]), pr.append(p[:, 0]), ru.append(t[:, 1])
            if i == K - 1:
                break
            eye = torch.eye(A, dtype=torch.bool)
            cm = torch.cat([cm, eye], 1)
            x, (k, v) = self.layer(x, t[:, 0], anchors + i, (ck, cv), cm)
            ck, cv = torch.cat([ck, k], 1), torch.cat([cv, v], 1)
        return [torch.stack(z, 1) for z in (dr, pr, ru)]
