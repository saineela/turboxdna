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
