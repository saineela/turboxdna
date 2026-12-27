"""The k-row engine's switchable savings of host time (engine/host_work.py, krow_host.Streams): the same tokens and streams, no NPU"""
import sys

import numpy as np
import pytest
import torch

import engine_stubs

sys.path.insert(0, str(engine_stubs.ENGINE))
import host_work  # noqa: E402


def torch_pick(lg):
    assert torch.isfinite(lg).all()
    return int(lg.argmax())


def test_greedy_is_torch_s_argmax():
    g = torch.Generator().manual_seed(3)
    for n in (128256, 4096, 100):
        for _ in range(20):
            x = torch.randn(n, generator=g)
            assert host_work.greedy(x) == torch_pick(x)
        tied = (torch.randn(n, generator=g) * 2).round()  # the highest value many times
        assert host_work.greedy(tied) == torch_pick(tied)
        assert host_work.greedy(torch.zeros(n)) == torch_pick(torch.zeros(n))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("at", [0, 77, 4095])
def test_greedy_refuses_logits_that_are_not_finite(value, at):
    x = torch.randn(4096, generator=torch.Generator().manual_seed(1))
    x[at] = value
    with pytest.raises(RuntimeError, match="non-finite"):
        host_work.greedy(x)


# ---- the greedy token without the logits ----
def to_blocks(v):
    """logits in vocabulary order -> the LM head's output order (what unpack_logits undoes)"""
    raw = v.reshape(-1, 4, 16).copy()
    raw[:, [1, 2]] = raw[:, [2, 1]]
    return raw.reshape(-1)


def slow_token(raw, h, rows, V):
    """the way of krow_host.RowEngine._logits, then greedy"""
    pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
    import krow_host as kh
    lg = torch.from_numpy(host_work.unpack_logits(raw, V))
    kh.rescore(lg, h, rows, True, 64)
    return host_work.greedy(lg)


def lm_case(seed, V=8192, D=64, shift=0.0, noise=1.0):
    rng = np.random.default_rng(seed)
    rows = torch.from_numpy(rng.standard_normal((V, D)).astype(np.float32)).to(torch.bfloat16)
    h = torch.from_numpy(rng.standard_normal(D).astype(np.float32))
    screen = (rows.float() @ h).numpy() + shift + noise * rng.standard_normal(V).astype(np.float32)
    return to_blocks(screen.astype(np.float32)), h, rows.view(torch.int16).numpy().view(np.uint16)


@pytest.mark.parametrize("shift,noise", [(0.0, 1.0), (-30.0, 3.0), (30.0, 0.2)])
def test_greedy_token_is_the_token_of_the_rescored_logits(shift, noise):
    seen = 0
    for seed in range(40):
        raw, h, rows = lm_case(seed, shift=shift, noise=noise)
        before = raw.copy()
        tok = host_work.greedy_token(raw, h, rows, True, 64)
        np.testing.assert_array_equal(raw, before)
        if tok is not None:
            seen += 1
            assert tok == slow_token(raw, h, rows, len(raw))
    assert seen >= 38


def test_greedy_token_block_order():
    """the best logit in every place of a group of 64: the id is the vocabulary's, not the buffer's"""
    raw, h, rows = lm_case(1, noise=0.0)
    for at in (5, 16 + 5, 32 + 5, 48 + 5, 8191 - 16, 8191 - 32):
        v = host_work.unpack_logits(raw, len(raw)).copy()
        want = int(v.argmax())
        v[[at, want]] = v[[want, at]]            # the screen's order only chooses the candidates
        got = host_work.greedy_token(to_blocks(v), h, rows, True, 64)
        assert got == slow_token(to_blocks(v), h, rows, len(v))


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf"), 3e30, -3e30])
def test_greedy_token_leaves_odd_logits_to_the_slow_way(value):
    raw, h, rows = lm_case(2)
    for at in (0, 4097, 8191):
        x = raw.copy()
        x[at] = value
        assert host_work.greedy_token(x, h, rows, True, 64) is None


def test_greedy_token_leaves_ties_and_small_vocabularies_to_the_slow_way():
    raw, h, rows = lm_case(3)
    order = np.argsort(raw)
    tied = raw.copy()
    tied[order[-70:-60]] = raw[order[-64]]       # ten values at the 64th place
    assert host_work.greedy_token(tied, h, rows, True, 64) is None
    assert host_work.greedy_token(raw, torch.zeros_like(h), rows, True, 64) is None    # all exact logits equal
    assert host_work.greedy_token(raw[:448], h, rows, True, 64) is None                 # fewer than 8 x 64
    assert host_work.greedy_token(raw[:8190], h, rows, True, 64) is None                # not whole groups
    assert host_work.greedy_token(raw, h, rows, True, 64) is not None


def test_the_kernel_s_candidates_are_numpy_s():
    from ngpu import head
    top = head.screen_top()
    if top is None:
        pytest.skip("no AVX-512 or no compiler")
    rng = np.random.default_rng(4)
    for n in (128256, 8192, 512):
        for scale in (1.0, 30.0):
            raw = (scale * rng.standard_normal(n)).astype(np.float32)
            want = host_work.candidates(raw, 64)
            got = top(raw, 64)
            assert want is not None and got.tolist() == want.tolist()
    raw = lm_case(3)[0]
    order = np.argsort(raw)
    tied = raw.copy()
    tied[order[-70:-60]] = raw[order[-64]]
    low = raw.copy()
    low[order[-300:]] = raw[order[-300]]             # the sample's threshold is reached by fewer than 64 distinct values
    for x in (tied, low, raw[:448], raw[:8190]):
        assert top(x, 64) is None and host_work.candidates(x, 64) is None
    flat = np.zeros(8192, np.float32)
    flat[5::64] = 1 + np.arange(128, dtype=np.float32)  # no sampled value is high: the threshold lets everything through
    assert top(flat, 64).tolist() == host_work.candidates(flat, 64).tolist() == list(range(64 * 64 + 5, 8192, 64))
    for value in (float("nan"), float("inf"), float("-inf"), 3e30, -3e30):
        for at in (0, 4097, 8191):
            x = raw.copy()
            x[at] = value
            assert top(x, 64) is None
    assert top(raw.astype(np.float64), 64) is None and top(raw[::2], 64) is None
    assert top(raw, 64).tolist() == host_work.candidates(raw, 64).tolist()


def test_the_top_switch(monkeypatch):
    monkeypatch.setenv("NPU_TOP", "numpy")
    assert host_work.native_top() is None
    monkeypatch.setenv("NPU_TOP", "x")
    with pytest.raises(ValueError, match="NPU_TOP"):
        host_work.native_top()


def test_only_the_greedy_pick_goes_by_row(monkeypatch):
    monkeypatch.delenv("NPU_PICK", raising=False)
    assert host_work.pick_from_env().by_row
    monkeypatch.setenv("NPU_PICK", "torch")
    assert not getattr(host_work.pick_from_env(), "by_row", False)


def test_the_pick_switch(monkeypatch):
    monkeypatch.delenv("NPU_PICK", raising=False)
    assert host_work.pick_from_env() is host_work.greedy
    monkeypatch.setenv("NPU_PICK", "torch")
    pick = host_work.pick_from_env()
    assert pick is not host_work.greedy and pick(torch.tensor([1.0, 3.0, 2.0])) == 1
    with pytest.raises(RuntimeError, match="non-finite"):
        pick(torch.tensor([1.0, float("nan")]))
    monkeypatch.setenv("NPU_PICK", "x")
    with pytest.raises(ValueError, match="NPU_PICK"):
        host_work.pick_from_env()


def test_host_threads_switch(monkeypatch):
    seen = []
    monkeypatch.setattr(torch, "set_num_threads", seen.append)
    monkeypatch.delenv("NPU_HOST_THREADS", raising=False)
    host_work.set_host_threads()
    monkeypatch.setenv("NPU_HOST_THREADS", "4")
    host_work.set_host_threads()
    monkeypatch.setenv("NPU_HOST_THREADS", "0")  # torch's own number
    host_work.set_host_threads()
    assert seen == [1, 4]
    monkeypatch.setenv("NPU_HOST_THREADS", "-1")
    with pytest.raises(ValueError):
        host_work.set_host_threads()


# ---- instruction streams from a table ----
class Maker:
    """streams of 50 words of which two depend on the position; counts how often one is made"""

    def __init__(self, spoil_at=None):
        self.n, self.spoil_at = 0, spoil_at

    def __call__(self, t):
        self.n += 1
        w = np.arange(50, dtype=np.uint32)
        w[7], w[30] = 1000 + 64 * t, (t + 31) // 32
        if t == self.spoil_at:
            w[20] = 0
        return w


def streams(make):
    pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
    import krow_host as kh
    s = kh.Streams(type("L", (), dict(tmax=128)), 8, make)
    s.base, s.free = make(0), np.zeros(50, bool)
    for t in (1, 40):
        s.free |= make(t) != s.base
    return s


def test_tabulated_streams_are_the_made_ones():
    make = Maker()
    s = streams(make)
    s.tabulate()
    n = make.n
    order = np.random.default_rng(0).permutation(121)
    got = [s.get(int(t)).copy() for t in order]
    assert make.n == n                                    # nothing is made any more
    for t, w in zip(order, got):
        np.testing.assert_array_equal(w, make(int(t)))
        assert w.dtype == np.uint32
    for t in (-1, 121):
        with pytest.raises(RuntimeError, match="outside"):
            s.get(t)


def test_a_stream_unlike_the_checked_ones_stops_the_tabulation():
    s = streams(Maker(spoil_at=77))
    with pytest.raises(RuntimeError, match="position 77.*differs from the checked"):
        s.tabulate()


def test_the_streams_switch(monkeypatch):
    pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
    import krow_host as kh
    monkeypatch.delenv("NPU_STREAMS", raising=False)
    assert kh.streams_from_env() == "table"
    monkeypatch.setenv("NPU_STREAMS", "make")
    assert kh.streams_from_env() == "make"
    monkeypatch.setenv("NPU_STREAMS", "x")
    with pytest.raises(ValueError, match="NPU_STREAMS"):
        kh.streams_from_env()


def test_an_unchecked_program_is_not_tabulated():
    s = streams(Maker())
    s.base = None
    with pytest.raises(RuntimeError, match="static check"):
        s.tabulate()


@pytest.mark.parametrize("k,n", [(1, 1), (8, 8), (8, 3)])
def test_the_inputs_of_a_pass(k, n):
    """what _write puts into the buffer, against the first version written out row by row: embeddings, normed embeddings, mean(x^2)"""
    pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
    import krow_design as kd
    import krow_host as kh
    rng = np.random.default_rng(k + n)
    bits = lambda a: torch.from_numpy(a.astype(np.float32)).bfloat16().view(torch.int16).numpy().view(np.uint16)  # noqa: E731
    e = object.__new__(kh.RowEngine)
    e.L = kd.Layout(1, 1, 128, 64, 64, [(0, 0)], {}, 1e-5)
    act = np.full(e.L.act_words, 7, np.int32)
    e.act, e.act_u16, e.act_f32 = act, act.view(np.uint16), act.view(np.float32)
    e.emb = bits(rng.standard_normal((50, kd.D)) * np.exp(rng.uniform(-9, 3, (50, kd.D))))
    e.in0 = kh.bf_torch(bits(rng.uniform(0.1, 2, kd.D)))
    e.rope = rng.integers(0, 1 << 16, (128, 128), np.uint16)
    synced = []
    e.npu = type("N", (), dict(to_device=lambda self, *a: synced.append(a)))()
    toks, t = rng.integers(0, 50, n).tolist(), 40
    want = act.copy()
    u16, f32, a = want.view(np.uint16), want.view(np.float32), e.L.act
    for i in range(k):
        row = e.emb[toks[min(i, n - 1)]]
        x = kh.bf_torch(row)
        u16[2 * a["E"] + i * kd.D:][:kd.D] = row
        u16[2 * a["F"] + i * kd.D:][:kd.D] = (e.in0 * x).view(torch.int16).numpy().view(np.uint16)
        f32[e.L.header(0) + 1024 + i] = float((x.double() ** 2).sum() / kd.D)
    want[a["PAR"]] = t
    u16[2 * a["PAR"] + 64:][:128 * k] = e.rope[t:t + k].reshape(-1)
    e._write(toks, t, k)
    np.testing.assert_array_equal(act, want)
    assert synced == [(3, 0, e.L.header(1))]
