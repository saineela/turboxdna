"""What the EAGLE-3 drafter of ngpu/head.py needs besides the downloaded head: a linear map from what the engine has on the host
(the final hidden state of a position and that position's token embedding) to the head's fused input, which the head was trained to
get from three inner hidden states. CPU only, no NPU.

  scripts\\py.cmd -m ngpu.head_fit all        everything below in order, from a fresh clone (the Llama model must be in models/)
  scripts\\py.cmd -m ngpu.head_fit data       downloads the draft head (checked by SHA-256) and three public prompt files
  scripts\\py.cmd -m ngpu.head_fit streams    the emulated target's answers to 68 training prompts (ngpu/eval/generate.py)
  scripts\\py.cmd -m ngpu.head_fit hidden     hidden states of the emulated int4 target over the saved token streams (about 25 min,
                                             3 threads, below 2 GB) -> cache/head-eagle3/hidden.pt
  scripts\\py.cmd -m ngpu.head_fit map        the map by least squares on the 68 extra answers of results/draft-eval.md; the 15
                                             benchmark prompts are never used for fitting -> cache/head-eagle3/map.safetensors
The result files of ngpu.bench in results/ are only used to report how well the map carries over to unseen prompts.

The target is ngpu/eval/model.py's emulation (int4 weights by the engine's recipe, values between operations rounded to bf16).
"""
import hashlib
import json
import os
import sys
import time
import urllib.request

import torch
import torch.nn.functional as F

from .eval import model as m

WORK = os.path.join(m.ROOT, "cache", "head-eagle3")
LAYERS = (2, 8, 13)        # the head's three inputs: hidden states entering these layers
SETS = ("chat", "edit", "repeat")
MAP = os.path.join(WORK, "map.safetensors")
# strength of the ridge term, relative to the mean diagonal. Two-fold cross-validation on the train streams: unexplained share
# 0.54 at 0.001, 0.46 at 0.01, 0.45 at 0.03 and 0.1, 0.46 at 0.3
RIDGE = 0.05


HEAD_REPO = "https://huggingface.co/ViezeVingertjes/Llama-3.2-1B-Instruct-EAGLE3/resolve/main/"
HEAD_SHA256 = "d929de536bc9a8532cfcce2cf56ad65d9cbf57b938de2a3b607f1982e65e446d"
PROMPTS_REPO = "https://huggingface.co/datasets/RedHatAI/speculator_benchmarks/resolve/main/"


def fetch(url, path, sha256=None):
    """downloads url to path unless it is there; no account or token is sent. A file with the wrong hash is not kept"""
    if not os.path.exists(path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        urllib.request.urlretrieve(url, path + ".part")
        os.replace(path + ".part", path)
    if sha256:
        h = hashlib.sha256()
        with open(path, "rb") as f:
            for block in iter(lambda: f.read(1 << 22), b""):
                h.update(block)
        if h.hexdigest() != sha256:
            os.remove(path)
            raise SystemExit(f"{path}: wrong SHA-256, removed; run again")


def data(log=print):
    head = os.path.join(m.ROOT, "models", "draft-eagle3")
    for name in ("config.json", "LICENSE", "README.md"):
        fetch(HEAD_REPO + name, os.path.join(head, name))
    fetch(HEAD_REPO + "model.safetensors", os.path.join(head, "model.safetensors"), HEAD_SHA256)
    for name in ("HumanEval", "writing", "math_reasoning"):
        fetch(f"{PROMPTS_REPO}{name}.jsonl", os.path.join(m.WORK, "data", name + ".jsonl"))
    log("draft head and prompt files are there")


def streams():
    """[{group, set, id, prompt, answer}]: train = the 68 answers of the emulated target; ours = the k-row engine's own answers to
    the benchmark prompts (results/bench-ours-<set>-k1.json); base = upstream's answers to them"""
    with open(os.path.join(m.WORK, "streams-int4.json")) as f:
        out = [dict(r, group="train") for r in json.load(f)]
    for group, name in (("ours", "ours-{}-k1"), ("base", "baseline-{}")):
        for s in SETS:
            with open(os.path.join(m.ROOT, "results", f"bench-{name.format(s)}.json"), encoding="utf-8") as f:
                r = json.load(f)
            out += [dict(group=group, set=s, id=p["id"], prompt=p["prompt_ids"], answer=t) for p, t in zip(r["prompts"], r["tokens"])]
    return out


def hidden(S, log=print):
    """adds h2, h8, h13 (states entering those layers) and h_final (after the last norm) to every stream, bf16 [T, 2048].
    As model.target_streams, but the int4 weights are rounded here layer by layer instead of read from a 2.4 GB copy, and no logits"""
    b = lambda x: x.bfloat16().float()
    t0 = time.time()
    with m.ckpt() as fc:
        emb = fc.get_tensor("model.embed_tokens.weight")
        xs = [emb[torch.tensor(r["prompt"] + r["answer"])].float() for r in S]
        del emb
        for i in range(m.NL):
            p = f"model.layers.{i}."
            w = {k: m.deq(fc.get_tensor(p + n + ".weight")) for k, n in m.MATS.items()}
            n1 = fc.get_tensor(p + "input_layernorm.weight").float()
            n2 = fc.get_tensor(p + "post_attention_layernorm.weight").float()
            for r, (j, x) in zip(S, enumerate(xs)):
                if i in LAYERS:
                    r[f"h{i}"] = x.bfloat16()
                pos = torch.arange(x.shape[0])
                h = b(m.rms(x, n1))
                q, k, v = (m.heads(b(h @ w[c].T), n) for c, n in (("q", m.NH), ("k", m.NKV), ("v", m.NKV)))
                q, k = m.rope(q, pos), b(m.rope(k, pos))
                k, v = k.repeat_interleave(m.NH // m.NKV, 0), v.repeat_interleave(m.NH // m.NKV, 0)
                a = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1).reshape(-1, m.D)
                x = x + b(b(a) @ w["o"].T)
                h = b(m.rms(x, n2))
                xs[j] = x + b(b(F.silu(b(h @ w["gate"].T)) * b(h @ w["up"].T)) @ w["down"].T)
            del w
            log(f"layer {i} done, {time.time() - t0:.0f} s")
        fin = fc.get_tensor("model.norm.weight").float()
    for r, x in zip(S, xs):
        r["h_final"] = m.rms(x, fin).bfloat16()
    return S


def load_hidden():
    return torch.load(os.path.join(WORK, "hidden.pt"), weights_only=True)


def head_fc():
    """the head's own fusing layer [2048, 6144] f32, and the target's embeddings (bf16)"""
    from safetensors import safe_open
    with safe_open(os.path.join(m.ROOT, "models", "draft-eagle3", "model.safetensors"), "pt") as f:
        fc = f.get_tensor("fc.weight").float()
    with m.ckpt() as f:
        emb = f.get_tensor("model.embed_tokens.weight")
    return fc, emb


def fit_map(S, log=print):
    """least squares: fc(h2, h8, h13) of a position from [its final hidden state, its token's embedding, 1], on the train streams.
    Position 0 (begin of text) is left out, its states are an outlier and constant: its fused input is stored as it is.
    Returns {weight [2048, 4096], bias [2048], first [2048]}"""
    fc, emb = head_fc()
    n = 2 * m.D + 1
    A, B = torch.zeros(n, n, dtype=torch.float64), torch.zeros(n, m.D, dtype=torch.float64)
    rows = 0
    X = lambda r: torch.cat([r["h_final"].float(), emb[torch.tensor(r["prompt"] + r["answer"])].float() * 20,
                             torch.ones(len(r["h_final"]), 1)], 1)
    Y = lambda r: torch.cat([r[f"h{i}"].float() for i in LAYERS], 1) @ fc.T
    for r in S:
        if r["group"] == "train":
            x, y = X(r)[1:].double(), Y(r)[1:].double()
            A += x.T @ x
            B += x.T @ y
            rows += len(x)
    W = torch.linalg.solve(A + torch.eye(n, dtype=torch.float64) * A.diagonal().mean() * RIDGE, B).float()
    for g in ("train", "ours", "base"):
        err = var = 0.0
        for r in S:
            if r["group"] == g:
                y = Y(r)[1:]
                err += (X(r)[1:] @ W - y).pow(2).sum().item()
                var += (y - y.mean(0)).pow(2).sum().item()
        log(f"map: {g} streams, unexplained share of the fused input {err / var:.3f}")
    log(f"map fitted on {rows} positions")
    w = W[:-1].T.contiguous()
    w[:, m.D:] *= 20
    return dict(weight=w, bias=W[-1].contiguous(), first=Y(S[0])[0].contiguous())


def main(argv=None):
    a = (argv if argv is not None else sys.argv[1:]) or ["hidden"]
    import ctypes
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)  # below normal: the laptop is in use
    torch.set_num_threads(3)
    torch.set_grad_enabled(False)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(m.WORK, exist_ok=True)
    if a[0] == "all":
        for step in ("data", "streams", "hidden", "map"):
            print(f"== {step}", flush=True)
            main([step])
    elif a[0] == "data":
        data()
    elif a[0] == "streams":
        from .eval import generate
        generate.main([])
        torch.set_num_threads(3)
    elif a[0] == "hidden":
        S = hidden(streams(), lambda *x: print(*x, flush=True))
        torch.save(S, os.path.join(WORK, "hidden.pt"))
        print(f"{len(S)} streams, {sum(len(r['h_final']) for r in S)} positions -> {os.path.join(WORK, 'hidden.pt')}")
    elif a[0] == "map":
        from safetensors.torch import save_file
        save_file(fit_map(load_hidden(), lambda *x: print(*x, flush=True)), MAP)
        print(f"-> {MAP}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
