# Host work between NPU runs that needs no NPU stack (numpy and torch only; tested in tests/test_host_*.py):
# the logits reorder, the top-K rescoring of an int4 LM head for k rows at once, and the wait for a run.
import os
import time

import numpy as np
import torch


def unpack_logits(blocks, V):
    """the LM head's output (f32, Vp values; per 64 rows the 16-row blocks 0, 2, 1, 3) as a new array of the first V
    logits in vocabulary order. blocks (the NPU buffer) is read once, in order, and not changed"""
    out = blocks.reshape(-1, 4, 16).copy()
    mid = out[:, 1].copy()
    out[:, 1] = out[:, 2]
    out[:, 2] = mid
    return out.reshape(-1)[:V]


def _rows_f32(r, bf16):
    """LM head rows as read from the checkpoint -> f32. bf16: r holds bf16 bits (uint16); else f16 / f32 values,
    rounded to bf16 first, as the packer reads them"""
    if bf16:
        return torch.from_numpy(r.view(np.int16)).view(torch.bfloat16).float()
    return torch.from_numpy(r.astype(np.float32)).to(torch.bfloat16).float()


def torch_top_ids(lg, k):
    """the ids of the k highest of lg, ascending (upstream's selection)"""
    return np.sort(torch.topk(lg, k, sorted=False).indices.numpy())


def top_ids(lg, k):
    """torch_top_ids(lg, k), without a top-k over the whole vocabulary (about 1 ms at 128k on this PC): every 16th logit
    gives a threshold, and the k-th largest is found among the few values that reach it. Whatever this cannot decide
    exactly as torch.topk would (a NaN, a tie at the k-th value, too few values over the threshold, a small
    vocabulary) goes to torch.topk, so the ids are always the same"""
    a = lg.numpy()
    if len(a) >= 8 * k:
        sample = a[::16]
        r = min(len(sample), 2 * (k // 16) + 8)
        th = np.partition(sample, len(sample) - r)[len(sample) - r]
        c = np.flatnonzero(~(a < th))  # keeps NaNs, which >= would drop
        if len(c) >= k:
            x = a[c]
            if not np.isnan(x).any():
                best = c[x >= np.partition(x, len(c) - k)[len(c) - k]]
                if len(best) == k:  # more: a tie at the k-th value
                    return best
    return torch_top_ids(lg, k)


def greedy(lg):
    """the token with the highest logit. RuntimeError if any logit is not finite. numpy instead of torch.isfinite and torch.argmax,
    which took 0.8 of the 1.2 ms a row costs"""
    a = lg.numpy()
    i = int(a.argmax())  # the first NaN if there is one
    if not (np.isfinite(a[i]) and np.isfinite(a.min())):
        raise RuntimeError("non-finite logits from the NPU")
    return i


_BLOCK = np.array([0, 2, 1, 3])     # unpack_logits: the 16-row block at place b of a group of 64 is block _BLOCK[b] of the vocabulary
_HUGE = 1e30


def greedy_token(raw, h, lm_rows, bf16, topk):
    """greedy(the rescored logits) straight from the LM head's output raw (f32, in the NPU's block order, a copy in ordinary
    memory; not changed), without making the logits: the token, or None where this cannot be sure to give what
    krow_host.rescore and greedy give (anything not finite or huge, a tie at the topk-th value, all exact logits equal, a small
    vocabulary); the caller then takes that way.
    Why it is the same token: the candidates are the same set (the threshold sample, every 16th value, holds the same values in
    both orders); their exact logits are the same products in the same order; and after rescoring every other logit is at most
    the lowest exact one, so the first highest logit is the first highest exact one"""
    ids = candidates(raw, topk)
    return None if ids is None else exact_token(ids, h, lm_rows, bf16)


def candidates(raw, topk):
    """top_ids of the logits that raw holds in the NPU's block order: the vocabulary ids of the topk highest, ascending; None
    where top_ids would hand over to torch.topk or anything is not finite or huge. ngpu/head_kern.cc's hk_top is the same in
    one pass over raw"""
    n = len(raw)
    if n % 64 or n < 8 * topk or topk < 1:
        return None
    lo, hi = float(raw.min()), float(raw.max())
    if not (-_HUGE < lo and hi < _HUGE):  # also a NaN
        return None
    sample = raw[::16]
    r = min(len(sample), 2 * (topk // 16) + 8)
    c = np.flatnonzero(raw >= np.partition(sample, len(sample) - r)[len(sample) - r])
    if len(c) < topk:
        return None
    x = raw[c]
    best = c[x >= np.partition(x, len(c) - topk)[len(c) - topk]]
    if len(best) != topk:
        return None
    return np.sort((best & ~63) | (_BLOCK[(best >> 4) & 3] << 4) | (best & 15))


def exact_token(ids, h, lm_rows, bf16):
    """the candidate (ids ascending) with the highest exact logit, the first of them; None if they are all equal or not finite"""
    exact = (_rows_f32(np.ascontiguousarray(lm_rows[ids]), bf16) @ h).numpy()
    j = int(exact.argmax())
    if not -_HUGE < float(exact.min()) < float(exact[j]) < _HUGE:
        return None
    return int(ids[j])


greedy.by_row = True   # rows.token(i) of krow_host.LazyRows gives greedy(rows[i]): ngpu.draft asks the rows


def native_top(log=None):
    """NPU_TOP: native (default), candidates() by the draft head's AVX-512 kernel if this PC can build it; numpy. Returns the
    function (raw, topk) -> ids or None, or None for numpy"""
    mode = os.environ.get("NPU_TOP") or "native"
    if mode not in ("native", "numpy"):
        raise ValueError(f"NPU_TOP={mode!r}: native or numpy")
    if mode == "numpy":
        return None
    try:
        from ngpu.head import screen_top
        return screen_top(log)
    except Exception as e:   # no compiler, no project on the path: numpy does the same
        if log:
            log(f"native candidate search not used ({type(e).__name__}: {e})")
        return None


def _torch_pick(lg):
    if not torch.isfinite(lg).all():
        raise RuntimeError("non-finite logits from the NPU")
    return int(lg.argmax())


def pick_from_env():
    """the greedy choice: NPU_PICK=numpy (default, greedy) or torch (the first version)"""
    mode = os.environ.get("NPU_PICK") or "numpy"
    if mode not in ("numpy", "torch"):
        raise ValueError(f"NPU_PICK={mode!r}: numpy or torch")
    return greedy if mode == "numpy" else _torch_pick


def set_host_threads():
    """NPU_HOST_THREADS: torch's threads for the work between two runs, 1 by default, 0 leaves torch's number. The pieces are so
    small that waking the other threads after every run costs more than they save"""
    n = int(os.environ.get("NPU_HOST_THREADS") or 1)
    if n < 0:
        raise ValueError(f"NPU_HOST_THREADS={n}: 0 or more")
    if n:
        torch.set_num_threads(n)


def rescore_batch(lgs, hs, lm_rows, bf16, topk, select=top_ids):
    """for every row q: the topk highest of lgs[q] (f32, vocab; changed in place) recomputed as f32 dot products of
    lm_rows' rows with the final hidden state hs[q] (f32). The rows that any q needs are read and converted once; each q
    then gets the same matrix-vector product over the same 2-D tensor as if it ran alone, so the result is
    bit-identical to one call per row (one matrix-matrix product over all rows would round differently)"""
    k = min(topk, len(lgs[0]))
    ids = [select(lg, k) for lg in lgs]  # ascending: the rows are read in file order
    if len(ids) == 1:
        union = ids[0]
    else:
        union = np.sort(np.concatenate(ids))
        union = union[np.concatenate(([True], union[1:] != union[:-1]))]
    rows = _rows_f32(np.ascontiguousarray(lm_rows[union]), bf16)
    for lg, h, i in zip(lgs, hs, ids):
        own = rows if len(ids) == 1 else rows.index_select(0, torch.from_numpy(np.searchsorted(union, i)))
        lg[torch.from_numpy(i)] = own @ h


class Waiter:
    """waits for a started pyxrt run; returns the state run.wait() returns, with the same timeout.

    mode "block" (the default, and upstream's way): run.wait(timeout_ms).
    mode "poll" (NPU_WAIT=poll): a blocking wait lets the waiting core sleep and it wakes late. Sleep until lead_s
    before the expected end (the shortest of the last completed runs), then poll run.state() until the run is
    completed or window_s past the expected end, then make the same run.wait() with the time that is left. So there is
    exactly one wait() per run, its answer is the result, and nothing is ever started again. If state() keeps missing
    runs that wait() then reports at once (a driver that updates the state only inside wait), polling turns itself off."""

    STALE_LIMIT = 3

    def __init__(self, completed, mode=None, lead_s=0.002, window_s=0.004, history=8, clock=time.perf_counter,
                 sleep=time.sleep):
        mode = mode if mode is not None else os.environ.get("NPU_WAIT") or "block"
        if mode not in ("block", "poll"):
            raise ValueError(f"NPU_WAIT={mode!r}: block or poll")
        self.completed, self.mode = completed, mode
        self.lead_s, self.window_s, self.history = lead_s, window_s, history
        self.clock, self.sleep = clock, sleep
        self.times, self.stale = [], 0

    def wait(self, run, timeout_ms, t_start):
        """t_start: self.clock() just before run.start()"""
        if self.mode == "block" or self.stale >= self.STALE_LIMIT:
            return run.wait(timeout_ms)
        clock = self.clock
        deadline = t_start + timeout_ms / 1000
        seen = pending = False
        expected = min(self.times) if self.times else None
        if expected is not None:
            nap = min(t_start + expected - self.lead_s, deadline) - clock()
            if nap > 0:
                self.sleep(nap)
            stop = min(t_start + expected + self.window_s, deadline)
            while clock() < stop:
                if run.state() == self.completed:
                    seen = True
                    break
                pending = True
                self.sleep(0)
        t_wait = clock()
        st = run.wait(max(1, int((deadline - t_wait) * 1000)))  # never 0: XRT waits for ever then
        if st != self.completed:
            return st
        now = clock()
        blocked = now - t_wait > 2e-4
        took = now - t_start
        if seen:
            self.stale = 0
            # done at the first poll: the run ended at some earlier time, so try an earlier one next
            self._note(took if pending else max(0.0, min(took, expected) - self.lead_s))
        elif blocked:
            self._note(took)
        elif pending:
            self.stale += 1
        return st

    def _note(self, seconds):
        self.times = (self.times + [seconds])[-self.history:]
