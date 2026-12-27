"""More answers from the emulated target than the 15 reference prompts give: batched greedy decoding on the CPU.

  python -m ngpu.eval.generate            int4 target: edit2 (20 prompts), chat2 / humaneval / math (16 each)
  python -m ngpu.eval.generate --full     full-precision target, humaneval and chat2 only (to compare published numbers)
Writes cache/draft-eval/streams-{int4,full}.json. Weights are held in bf16 (about 2.4 GB).
edit2: functions of the Python 3.13 standard library (PSF license) with a change request, chosen before any result.
chat2 (MT-Bench first turns), humaneval, math: every n-th line of RedHatAI/speculator_benchmarks (Apache-2.0).
"""
import argparse
import ast
import json
import os
import textwrap
import time

import torch
import torch.nn.functional as F
from safetensors import safe_open

from . import model as m

EDIT2 = [
    ("bisect", "insort_right", "Add type hints to this Python function."),
    ("bisect", "bisect_left", "Rename the variable mid to middle in this function."),
    ("statistics", "median", "Make this function raise ValueError instead of StatisticsError."),
    ("statistics", "median_low", "Add a one-line comment above every return statement."),
    ("textwrap", "indent", "Add type hints to this Python function."),
    ("textwrap", "shorten", "Rename the parameter width to max_width everywhere in this function."),
    ("shlex", "join", "Add a docstring example to this function that shows an argument with a space."),
    ("colorsys", "hls_to_rgb", "Make this function raise ValueError if any argument is outside the range 0 to 1."),
    ("colorsys", "rgb_to_hsv", "Rename the variables maxc and minc to highest and lowest."),
    ("heapq", "heappushpop", "Add type hints to this Python function."),
    ("heapq", "_siftup", "Simplify the comments in this function."),
    ("os", "makedirs", "Print a message each time this function creates a directory."),
    ("posixpath", "normpath", "Add type hints to this Python function."),
    ("genericpath", "commonprefix", "Rewrite this function so that it returns None instead of an empty string for an empty list."),
    ("fnmatch", "filter", "Add a parameter ignore_case=False to this function and use it."),
    ("random", "Random.shuffle", "Turn this method into a plain function that takes the random generator as its first argument."),
    ("random", "Random.randrange", "Remove all comments from this method."),
    ("string", "capwords", "Add type hints to this Python function."),
    ("calendar", "monthrange", "Make this function also accept a month name such as 'January'."),
    ("json.decoder", "py_scanstring", "Rename the variable chunks to parts in this function."),
]


def source(mod, name):
    """text of the first definition of a function in a standard library file (inspect would find the C versions)"""
    with open(os.path.join(os.path.dirname(os.__file__), *mod.split(".")) + ".py", encoding="utf-8") as f:
        text = f.read()
    node = ast.parse(text)
    for part in name.split("."):
        node = next(n for n in ast.walk(node) if getattr(n, "name", None) == part)
    return textwrap.dedent("\n".join(text.splitlines()[node.lineno - 1:node.end_lineno]))


def prompts(which):
    """{set: [(id, text)]}"""
    out = {}
    if "edit2" in which:
        out["edit2"] = []
        for mod, name, ask in EDIT2:
            code = source(mod, name)
            out["edit2"].append((f"{mod}.{name}", f"{ask} Print the whole function.\n\n```python\n{code}\n```"))
    for s, file, key in (("humaneval", "HumanEval", "prompt"), ("chat2", "writing", "turns"), ("math", "math_reasoning", None)):
        if s in which:
            with open(os.path.join(m.WORK, "data", file + ".jsonl"), encoding="utf-8") as f:
                rows = [json.loads(x) for x in f if x.strip()]
            n = len(rows) // 16
            rows = rows[::n][:16]
            get = lambda r: r["prompt"] if "prompt" in r else r["turns"][0]
            out[s] = [(str(i * n), get(r)) for i, r in enumerate(rows)]
    return out


class Fast:
    """bf16 weights, batched, KV cache"""

    def __init__(self, int4):
        path = m.int4_file() if int4 else os.path.join(m.MODEL, "model.safetensors")
        self.w, self.n = [], []
        with safe_open(path, "pt") as f, m.ckpt() as c:
            for i in range(m.NL):
                p = f"model.layers.{i}."
                self.w.append({k: f.get_tensor(p + v + ".weight").bfloat16() for k, v in m.MATS.items()})
                self.n.append([c.get_tensor(p + x + ".weight").float() for x in ("input_layernorm", "post_attention_layernorm")])
            self.fin = c.get_tensor("model.norm.weight").float()
            self.emb = c.get_tensor("model.embed_tokens.weight")
            self.lm = f.get_tensor("model.embed_tokens.weight").bfloat16() if int4 else self.emb
        self.int4 = int4

    def step(self, tok, pos, KV, mask, logits):
        """tok, pos [B, n]; mask [B, 1, n, L]; KV tensor [NL, 2, B, NKV, L, HD], written at the slots self.at"""
        B, n = tok.shape
        x = self.emb[tok].float()
        for i, (w, (n1, n2)) in enumerate(zip(self.w, self.n)):
            h = m.rms(x, n1).bfloat16()
            q, k, v = (F.linear(h, w[r]).float().view(B, n, -1, m.HD).transpose(1, 2) for r in "qkv")
            KV[i, 0][:, :, self.at] = m.rope(k, pos[:, None]).bfloat16()
            KV[i, 1][:, :, self.at] = v.bfloat16()
            K, VV = (KV[i, j][:, :, :self.at.stop].float().repeat_interleave(4, 1) for j in (0, 1))
            a = F.scaled_dot_product_attention(m.rope(q, pos[:, None]), K, VV, attn_mask=mask)
            x = x + F.linear(a.transpose(1, 2).reshape(B, n, m.D).bfloat16(), w["o"]).float()
            h = m.rms(x, n2).bfloat16()
            x = x + F.linear((F.silu(F.linear(h, w["gate"]).float()) * F.linear(h, w["up"]).float()).bfloat16(), w["down"]).float()
        if not logits:
            return None
        h = m.rms(x[:, -1], self.fin).bfloat16()
        lg = F.linear(h, self.lm).float()
        if not self.int4:
            t = lg.topk(8)  # bf16 logits tie; recompute the best in f32
        else:
            t = lg.topk(64)
        ex = torch.einsum("bkd,bd->bk", self.emb[t.indices].float(), h.float())
        return t.indices.gather(1, ex.argmax(1, keepdim=True))[:, 0]

    def generate(self, ids, n_new, eos):
        B, P = len(ids), max(map(len, ids))
        pad = torch.tensor([P - len(i) for i in ids])
        tok = torch.tensor([[0] * (P - len(i)) + i for i in ids])
        pos = (torch.arange(P + n_new)[None] - pad[:, None]).clamp_min(0)
        real = torch.arange(P + n_new)[None] >= pad[:, None]
        KV = torch.zeros(m.NL, 2, B, m.NKV, P + n_new, m.HD, dtype=torch.bfloat16)
        for a in range(0, P, 128):  # the prompt in pieces
            b = min(a + 128, P)
            self.at = slice(a, b)
            mk = (torch.arange(b)[None] <= torch.arange(a, b)[:, None])[None] & real[:, None, :b]
            mk = mk | (torch.arange(b)[None] == torch.arange(a, b)[:, None])[None]  # padding rows see themselves
            nx = self.step(tok[:, a:b], pos[:, a:b], KV, mk[:, None], b == P)
        out, done = [[] for _ in ids], [False] * B
        for t in range(P, P + n_new):
            for j, x in enumerate(nx.tolist()):
                if not done[j]:
                    out[j].append(x)
                    done[j] = x in eos
            if all(done) or t == P + n_new - 1:
                break
            self.at = slice(t, t + 1)
            nx = self.step(nx[:, None], pos[:, t:t + 1], KV, real[:, None, None, :t + 1], True)
        return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--new", type=int, default=384)
    ap.add_argument("--batch", type=int, default=12)
    a = ap.parse_args(argv)
    m.setup()
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(m.MODEL)
    P = prompts(("humaneval", "chat2") if a.full else ("edit2", "humaneval", "chat2", "math"))
    todo = []
    for s, ps in P.items():
        for i, text in ps:
            ids = tk.apply_chat_template([{"role": "user", "content": text}], add_generation_prompt=True,
                                         date_string="26 Jul 2024", tokenize=True, return_dict=True)["input_ids"]
            todo.append(dict(set=s, id=i, prompt=ids))
    todo = sorted((r for r in todo if len(r["prompt"]) <= 1400), key=lambda r: len(r["prompt"]))
    eng = Fast(not a.full)
    path = os.path.join(m.WORK, f"streams-{'full' if a.full else 'int4'}.json")
    for b in range(0, len(todo), a.batch):
        t = time.time()
        part = todo[b:b + a.batch]
        for r, o in zip(part, eng.generate([r["prompt"] for r in part], a.new, {128001, 128008, 128009})):
            r["answer"] = o
        n = sum(len(r["answer"]) for r in part)
        print(f"{b + len(part)}/{len(todo)}: {n} tokens in {time.time() - t:.0f} s", flush=True)
        with open(path, "w") as f:
            json.dump([r for r in todo if "answer" in r], f)
    print("sample:", tk.decode(todo[0]["answer"][:60]))


if __name__ == "__main__":
    main()
