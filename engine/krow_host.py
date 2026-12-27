"""Host side of the k-row engine without any XRT: what a pass needs, what it gives back, plain and k-row steps.

The NPU is behind the small interface of krow_engine.Npu (host arrays, to_device, from_device, run), so that the tests drive this
same code with the emulated cores (tests/test_verify_k.py).
"""
import os
import time

import numpy as np
import torch

import host_work
import krow_design as kd


def bf_torch(u16):
    return torch.from_numpy(np.array(u16, order="C").view(np.int16)).view(torch.bfloat16)  # a copy: u16 may be a read-only file map


def rescore(lg, h, lm_rows, lm_bf16, topk):
    """The topk highest of the 2-bit screen's logits lg (changed in place) recomputed exactly, as in host_work.rescore_batch.
    Cutting the weights to 2 bits also shifts all logits of a position by about the same amount (every weight is rounded down), so
    the others are moved by the candidates' mean difference and kept at or below the lowest exact one: the highest logit is
    always an exact one. The others stay noisy (results/lmhead-2bit.md); greedy decoding does not read them"""
    ids = host_work.top_ids(lg, min(topk, len(lg)))
    exact = host_work._rows_f32(np.ascontiguousarray(lm_rows[ids]), lm_bf16) @ h
    ids = torch.from_numpy(ids)
    lg.add_((exact - lg[ids]).mean()).clamp_(max=float(exact.min()))
    lg[ids] = exact


class Streams:
    """the instruction streams of one program. check() is the full static check; get() compares every stream with a checked
    one: only the words in which the checked streams differ from each other (position, number of cache objects) may differ"""

    def __init__(self, L, k, make):
        self.L, self.k, self.make = L, k, make   # make(t) -> uint32 words
        self.base = self.free = self.table = None

    def check(self, extra=()):
        """returns (problems, largest number of queued transfers)"""
        L, k, last = self.L, self.k, self.L.tmax - self.k
        some = sorted({0, 1, 31, 32, 33, last // 2, last // 3, last - 1, last, *extra})
        bad, worst, base, free = [], 0, None, None
        for t in (t for t in some if 0 <= t <= last):
            w = self.make(t)
            b, pending = kd.check_words(L, k, t, w)
            bad += [f"k={k} position {t}: {x}" for x in b]
            worst = max(worst, pending)
            if base is None:
                base, free = w, np.zeros(len(w), bool)
            elif len(w) != len(base):
                return bad + [f"k={k} position {t}: the stream has another length"], worst
            free |= w != base
        if not bad:
            self.base, self.free = base, free
        return bad, worst

    def tabulate(self):
        """make every position's stream now, checked as in get(), and keep the words that differ: get() then only puts them into the
        base stream instead of making 512 KB anew before every run. About 0.7 ms per position, 3 s in all"""
        self.table = None
        at = np.flatnonzero(self.free) if self.base is not None else None
        table = np.stack([self.get(t)[at] for t in range(self.L.tmax - self.k + 1)])
        self.table, self.at, self.words = table, at, self.base.copy()

    def get(self, t):
        """the stream of position t; with a table it is valid until the next call"""
        if self.table is not None:
            if not 0 <= t < len(self.table):
                raise RuntimeError(f"k={self.k} position {t} is outside the tabulated streams; nothing was sent to the NPU")
            self.words[self.at] = self.table[t]
            return self.words
        if self.base is None:
            raise RuntimeError("the program has not passed its static check")
        w = self.make(t)
        if len(w) != len(self.base) or ((w != self.base) & ~self.free).any():
            raise RuntimeError(f"k={self.k} position {t}: the stream differs from the checked ones; nothing was sent to the NPU")
        return w


def streams_from_env():
    """NPU_STREAMS: table (default), all instruction streams are made once at the start; make, one before every run"""
    mode = os.environ.get("NPU_STREAMS") or "table"
    if mode not in ("table", "make"):
        raise ValueError(f"NPU_STREAMS={mode!r}: table or make")
    return mode


def rows_from_env():
    """NPU_ROWS: lazy (default), the logits of a k-row pass are fetched and rescored when a row is read; all, right after the pass"""
    mode = os.environ.get("NPU_ROWS") or "lazy"
    if mode not in ("lazy", "all"):
        raise ValueError(f"NPU_ROWS={mode!r}: lazy or all")
    return mode


class LazyRows:
    """the logits of one pass's rows, each worked out when it is first read: the accept loop reads none behind a wrong guess.
    They lie in the NPU's buffer, so a row not read before the next pass is lost; reading it then is an error"""

    def __init__(self, eng, n):
        self.eng, self.serial, self.hidden, self.done = eng, eng.serial, eng.hidden, [None] * n
        self.toks = [None] * n

    def __len__(self):
        return len(self.done)

    def __getitem__(self, i):
        i = range(len(self.done))[i]  # IndexError outside, also what ends a loop over the rows
        if self.done[i] is None:
            if self.eng.serial != self.serial:
                raise RuntimeError(f"row {i} was not read before a later pass overwrote it")
            self.done[i] = self.eng._logits(i, self.hidden[i])
        return self.done[i]

    def token(self, i):
        """host_work.greedy(self[i]), without making the logits where that is not needed"""
        i = range(len(self.done))[i]
        if self.toks[i] is None:
            if self.done[i] is None:
                if self.eng.serial != self.serial:
                    raise RuntimeError(f"row {i} was not read before a later pass overwrote it")
                self.toks[i] = self.eng._token(i, self.hidden[i])
            if self.toks[i] is None:
                self.toks[i] = host_work.greedy(self[i])
        return self.toks[i]


class RowEngine:
    """k token rows per pass on one KV cache.

    streams: {k: Streams, checked}; emb: [vocab][2048] bf16 bits; norms: [2 layers + 1][2048] bf16 bits: input and MLP norm
    of every layer, the final norm; rope: [tmax][128] bf16 bits (gen_engine.rope_table); lm_rows: the rows the best topk
    logits are recomputed from."""

    def __init__(self, L, streams, npu, emb, norms, rope, lm_rows, lm_bf16, V, topk):
        self.L, self.streams, self.npu = L, streams, npu
        self.sizes = sorted(streams)
        self.emb, self.rope, self.lm_rows, self.lm_bf16, self.V, self.topk = emb, rope, lm_rows, lm_bf16, V, topk
        self.act = npu.host[3].view(np.int32)
        self.act_u16, self.act_f32 = self.act.view(np.uint16), self.act.view(np.float32)
        self.act[:] = 0
        self.in0 = bf_torch(norms[0])
        for n in range(2 * L.layers):      # the norm after the one that reads header n
            at = L.header(n)
            self.act_u16[2 * at:2 * at + kd.D] = norms[n + 1]
        npu.to_device(3)
        self.nfed = 0        # positions the cache holds
        self.hidden = None   # [rows][2048] f32: final normed hidden states of the last pass's real rows
        self.rows = rows_from_env()
        self.serial = 0      # passes started: which one the buffers belong to
        self.passes = []     # (rows of the program, real rows, position, NPU seconds, seconds in all) since the last clear
        self.raw = np.empty(V, np.float32)   # one row of the LM head's output, out of the NPU's buffer
        self.top = None      # host_work.native_top(): the candidates of a row in one pass over the buffer

    # ---- one pass ----
    def _write(self, toks, t, k):
        L, a = self.L, self.L.act
        rows = np.ascontiguousarray(self.emb[[toks[min(i, len(toks) - 1)] for i in range(k)]])  # unused rows repeat the last token
        x = bf_torch(rows)
        for name, v in (("E", rows), ("F", (self.in0 * x).view(torch.int16).numpy().view(np.uint16))):
            self.act_u16[2 * a[name]:2 * a[name] + k * kd.D] = v.reshape(-1)
        x = x.double()
        for i in range(k):
            # mean(x^2) in the first core's place: header 0's 16 x 16 shares start as zeros and stay so elsewhere
            self.act_f32[L.header(0) + 1024 + i] = float((x[i] ** 2).sum() / kd.D)
        self.act[a["PAR"]] = t
        self.act_u16[2 * a["PAR"] + 64:2 * a["PAR"] + 64 + 128 * k] = self.rope[t:t + k].reshape(-1)
        self.npu.to_device(3, 0, L.header(1))

    def _pass(self, toks, t, k, want):
        """one NPU run of the k-row program; returns the logits of the rows in want (None: of all, as LazyRows)"""
        t0 = time.perf_counter()
        n, L, a = len(toks), self.L, self.L.act
        assert 1 <= n <= k and 0 <= t <= L.tmax - k
        if t > self.nfed:
            raise ValueError(f"position {t}: the cache holds only {self.nfed} positions")
        words = self.streams[k].get(t)
        self.serial += 1
        self._write(toks, t, k)
        npu_s = self.npu.run(k, words, f"k={k} rows={n} position={t}")
        self.nfed = t + n
        # the final hidden states: the last down projection sent w x, the shares give the rms
        f, s = a["F"], L.header(2 * L.layers) + 1024
        self.npu.from_device(3, f, n * 1024)
        self.npu.from_device(3, s, 256)
        ms = self.act_f32[s:s + 256].reshape(16, 16)[:, :n].astype(np.float64).sum(0) + L.eps
        x = bf_torch(self.act_u16[2 * f:2 * f + n * kd.D]).float().view(n, kd.D)
        self.hidden = x * torch.from_numpy((1 / np.sqrt(ms)).astype(np.float32))[:, None]
        out = LazyRows(self, n) if want is None else [self._logits(i, self.hidden[i]) for i in want]
        self.passes.append((k, n, t, npu_s, time.perf_counter() - t0))
        return out

    def _logits(self, i, h):
        """the logits of row i of the last pass, whose final hidden state is h"""
        at = self.L.act["LOG"] + i * self.L.vocab
        self.npu.from_device(3, at, self.L.vocab)
        lg = torch.from_numpy(host_work.unpack_logits(self.act_f32[at:at + self.L.vocab], self.V))
        if self.topk:
            rescore(lg, h, self.lm_rows, self.lm_bf16, self.topk)
        return lg

    def _token(self, i, h):
        """the greedy token of row i of the last pass, or None: then _logits and host_work.greedy have to say"""
        V = self.V   # the buffer's row is longer by whole groups of 64, which the vocabulary's order leaves at its end
        if not self.topk or V % 64 or V > self.L.vocab:
            return None
        at = self.L.act["LOG"] + i * self.L.vocab
        self.npu.from_device(3, at, self.L.vocab)
        ids = None if self.top is None else self.top(self.act_f32[at:at + V], self.topk)
        if ids is None:
            np.copyto(self.raw, self.act_f32[at:at + V])   # read the NPU's buffer once
            ids = host_work.candidates(self.raw, self.topk)
        return None if ids is None else host_work.exact_token(ids, h, self.lm_rows, self.lm_bf16)

    def _size(self, n, t):
        """the program for n rows at position t: the smallest that holds them, else the largest that fits (then not all rows)"""
        fit = [k for k in self.sizes if t + k <= self.L.tmax]
        if not fit:
            raise ValueError(f"KV cache full: position {t} of {self.L.tmax} with programs for {self.sizes} rows")
        return min((k for k in fit if k >= n), default=max(fit))

    def _rows(self, toks, t, last_only=False, on_rows=None):
        """toks at positions t, t + 1, ..: logits after each (or only after the last), in as few passes as the sizes allow.
        on_rows(position, hidden states): called after every pass with its rows' final hidden states"""
        if not 0 <= t or t + len(toks) > self.L.tmax:
            raise ValueError(f"positions {t} to {t + len(toks) - 1}: the cache has {self.L.tmax}")
        if self.rows == "lazy" and not last_only and len(toks) > 1 and self._size(len(toks), t) >= len(toks):
            return self._pass(toks, t, self._size(len(toks), t), None)
        out, hidden, i = [], [], 0
        while i < len(toks):
            k = self._size(len(toks) - i, t + i)
            part = toks[i:i + k]
            i += len(part)
            want = range(len(part)) if not last_only else [len(part) - 1] if i == len(toks) else []
            out += self._pass(part, t + i - len(part), k, want)
            hidden.append(self.hidden)
            if on_rows is not None:
                on_rows(t + i - len(part), self.hidden)
        self.hidden = hidden[0] if len(hidden) == 1 else torch.cat(hidden)
        return out

    # ---- the engine's interface ----
    def step(self, tok, t, q=0):
        """one token at position t; its logits (f32, vocab)"""
        assert q == 0
        return self._rows([int(tok)], int(t))[0]

    def step_verify_k(self, tok, drafts, t):
        """tok at position t and up to 7 guesses for t + 1, ..: [logits after tok, after drafts[0], ..], len(drafts) + 1 of them,
        bit for bit what step() gives for the same tokens one after the other. After a wrong guess continue at its position: the
        passes there overwrite its cache entry before anything reads it"""
        toks = [int(tok), *map(int, drafts)]
        if len(toks) > kd.ROWS:
            raise ValueError(f"{len(drafts)} guesses, at most {kd.ROWS - 1}")
        return self._rows(toks, int(t))

    feed_rows = True   # feed() takes on_rows

    def feed(self, ids, start=0, on_rows=None, **_):
        """the prompt ids from position start on, through the same program as decoding; the last position's logits.
        on_rows(position, hidden states) is called after every pass, so that a draft head can work on the prompt while the
        next pass runs"""
        assert 0 <= start < len(ids) and start <= self.nfed
        return self._rows([int(i) for i in ids[start:]], start, last_only=True, on_rows=on_rows)[0]

    def reset(self, q=0):
        """a new sequence. The cache keeps its old contents: no row reads behind its own position"""
        assert q == 0
        self.nfed = 0
