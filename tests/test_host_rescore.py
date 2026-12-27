"""Batched rescoring (engine/host_work.py) against upstream's per-row method (engine/gen_engine.Engine.rescore, unchanged
in what it computes), and the logits reorder. Synthetic data, no NPU."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import engine_stubs

sys.path.insert(0, str(engine_stubs.ENGINE))
import host_work  # noqa: E402

V, D, TOPK = 3000, 256, 64


def bf16_bits(x):
    return x.bfloat16().view(torch.int16).numpy().view(np.uint16)


def data(k, seed, near=True):
    """lm rows as bf16 bits, k hidden states and k screen logit rows. near: rows share a direction, so the k rows'
    candidate sets overlap as consecutive positions do"""
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(V, D, generator=g) * 0.05
    base = torch.randn(D, generator=g)
    h = torch.stack([base * near + torch.randn(D, generator=g) * (0.5 if near else 1.0) for _ in range(k)])
    h = h.bfloat16().float()
    lg = h @ E.bfloat16().float().T + 0.25 * torch.randn(k, V, generator=g)
    return bf16_bits(E), h, lg


def per_row(lg, h, rows, bf16=True, topk=TOPK):
    """upstream's method, written out: the reference"""
    out = lg.clone()
    for q in range(len(lg)):
        ids = np.sort(torch.topk(out[q], min(topk, lg.shape[1]), sorted=False).indices.numpy())
        r = np.ascontiguousarray(rows[ids])
        r = (torch.from_numpy(r.view(np.int16)).view(torch.bfloat16).float() if bf16
             else torch.from_numpy(r.astype(np.float32)).bfloat16().float())
        out[q][torch.from_numpy(ids)] = r @ h[q]
    return out


@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_batched_is_bit_identical(k, seed):
    rows, h, lg = data(k, seed)
    want = per_row(lg, h, rows)
    got = lg.clone()
    host_work.rescore_batch(list(got), list(h), rows, True, TOPK)
    assert torch.equal(got, want)


def test_batched_no_overlap_and_non_bf16_rows():
    rows, h, lg = data(4, 7, near=False)
    f16 = (torch.from_numpy(rows.view(np.int16)).view(torch.bfloat16).float() * 1.001).numpy().astype(np.float16)
    want = per_row(lg, h, f16, bf16=False)
    got = lg.clone()
    host_work.rescore_batch(list(got), list(h), f16, False, TOPK)
    assert torch.equal(got, want)


def test_batched_exact_ties_pick_the_same_token():
    """duplicate LM rows and equal screen logits: the candidates and the argmax must be upstream's"""
    rows, h, lg = data(3, 3)
    rows[1500:] = rows[:1500]
    lg = (lg * 4).round() / 4
    lg[:, 1500:] = lg[:, :1500]
    want = per_row(lg, h, rows)
    got = lg.clone()
    host_work.rescore_batch(list(got), list(h), rows, True, TOPK)
    assert got.argmax(1).tolist() == want.argmax(1).tolist()
    assert torch.equal(got, want)


def test_topk_larger_than_vocabulary():
    rows, h, lg = data(2, 4)
    got = lg.clone()
    host_work.rescore_batch(list(got), list(h), rows, True, V + 10)
    assert torch.equal(got, per_row(lg, h, rows, topk=V + 10))


@pytest.mark.parametrize("V_", [128256, 128, 100])
def test_unpack_logits_matches_upstream_reorder(V_):
    Vp = -(-V_ // 128) * 128
    a = np.random.default_rng(0).standard_normal(Vp).astype(np.float32)
    want = a.reshape(-1, 4, 16)[:, [0, 2, 1, 3]].reshape(-1)[:V_].copy()
    src = a.copy()
    got = host_work.unpack_logits(src, V_)
    assert got.dtype == np.float32 and got.shape == (V_,) and got.flags.c_contiguous
    np.testing.assert_array_equal(got, want)
    src[:] = 0  # a copy, not a view of the NPU buffer
    np.testing.assert_array_equal(got, want)


# ---- in the engine ----
def fake_engine(ge, k, seed, events):
    """an Engine holding only what logits() / logits_rows() / rescore() read; ACT is a plain array"""
    rows, h, lg = data(k, seed)
    Vp = -(-V // 128) * 128
    stride = 2 * Vp + 2 * D  # per sequence, in bf16 values: Vp f32 logits, then the hidden state

    class PL:
        LM_TOPK = TOPK

        @staticmethod
        def act(name, q):
            return q * stride + {"LOG": 0, "H": 2 * Vp}[name]

    PL.Vp = Vp
    e = object.__new__(ge.Engine)
    e.spec, e.PL = SimpleNamespace(V=V, D=D, D_ckpt=D), PL
    e.act_u16 = np.zeros(k * stride, np.uint16)
    e.act_f32 = e.act_u16.view(np.float32)
    for q in range(k):
        o = PL.act("LOG", q) // 2
        blocks = np.zeros(Vp, np.float32)
        blocks[:V] = lg[q].numpy()
        e.act_f32[o:o + Vp] = blocks.reshape(-1, 4, 16)[:, [0, 2, 1, 3]].reshape(-1)
        o = PL.act("H", q)
        e.act_u16[o:o + D] = bf16_bits(h[q])
    e.actbo = SimpleNamespace(sync=lambda *a: events.append(a))
    e.lm_topk, e.lm_rows, e.lm_rows_bf16 = TOPK, rows, True
    return e


@pytest.mark.parametrize("k", [1, 2, 8])
@pytest.mark.parametrize("mode", ["fast", "batch", "upstream"])
def test_engine_logits_rows_equal_single_rows(monkeypatch, k, mode):
    ge = engine_stubs.load(monkeypatch)
    events = []
    e = fake_engine(ge, k, 5, events)
    e.rescore_mode = "upstream"
    want = [e.logits(q) for q in range(k)]
    upstream_syncs, events[:] = sorted(events), []
    e.rescore_mode = mode
    got = e.logits_rows(range(k))
    assert all(torch.equal(a, b) for a, b in zip(got, want))
    assert sorted(events) == upstream_syncs  # the same buffer syncs: nothing new is asked of the NPU buffers


def test_engine_upstream_mode_uses_torch_topk_and_the_others_do_not(monkeypatch):
    ge = engine_stubs.load(monkeypatch)
    e = fake_engine(ge, 2, 5, [])
    calls = []
    real = torch.topk
    monkeypatch.setattr(torch, "topk", lambda *a, **kw: (calls.append(1), real(*a, **kw))[1])
    monkeypatch.setattr(ge.host_work, "rescore_batch",
                        lambda lgs, hs, rows, bf16, k, select=None: select and [select(x, k) for x in lgs])
    for mode, n in (("upstream", 2), ("fast", 0), ("batch", 0)):
        calls.clear()
        e.rescore_mode = mode
        monkeypatch.setattr(ge.host_work, "top_ids", lambda lg, k: None)
        e.logits_rows((0, 1))
        assert len(calls) == n, mode


def test_engine_rescore_switch(monkeypatch):
    ge = engine_stubs.load(monkeypatch)
    monkeypatch.delenv("NPU_RESCORE", raising=False)
    assert ge.rescore_mode_from_env() == "fast"
    for mode in ("fast", "batch", "upstream"):
        monkeypatch.setenv("NPU_RESCORE", mode)
        assert ge.rescore_mode_from_env() == mode
    monkeypatch.setenv("NPU_RESCORE", "row")
    with pytest.raises(ValueError):
        ge.rescore_mode_from_env()


# ---- candidate selection without a full top-k ----
def torch_ids(lg, k):
    return np.sort(torch.topk(lg, k, sorted=False).indices.numpy())


def selection_cases():
    g = torch.Generator().manual_seed(11)
    for n in (128256, 3000, 500):
        x = torch.randn(n, generator=g)
        yield "random", x
        yield "many ties", (x * 2).round() / 2
        yield "all equal", torch.zeros(n)
        yield "peaks only off the sample", x.index_fill(0, torch.arange(1, n, 16)[:80], 50.0)
        yield "peaks only on the sample", x.index_fill(0, torch.arange(0, n, 16)[:16], 50.0)
        for name, v in (("nan", float("nan")), ("inf", float("inf")), ("-inf", float("-inf"))):
            for at in (0, 7):  # on and off the strided sample
                y = x.clone()
                y[at] = v
                yield f"{name} at {at}", y
        yield "all nan", torch.full((n,), float("nan"))


@pytest.mark.parametrize("k", [1, 64, 256])
def test_top_ids_are_torch_topk_s(k):
    for name, x in selection_cases():
        k_ = min(k, len(x))
        np.testing.assert_array_equal(host_work.top_ids(x, k_), torch_ids(x, k_), err_msg=f"{name} n={len(x)}")


def test_top_ids_on_a_plain_array_of_logits_is_the_fast_path(monkeypatch):
    x = torch.randn(128256, generator=torch.Generator().manual_seed(1))
    want = torch_ids(x, 64)
    monkeypatch.setattr(torch, "topk", None)
    np.testing.assert_array_equal(host_work.top_ids(x, 64), want)
