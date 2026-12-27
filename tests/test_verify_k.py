"""The k-row engine (engine/krow_*.py): k rows of one pass = k single steps, bit for bit.

Offline: the compiled instruction streams move the data, the core code runs through tests/aie_emu, on a small random model of
Llama's shape (2 layers, 4096 tokens). Builds the designs (no NPU use); needs cl.exe from scripts\\py.cmd. What this cannot show: the
rounding of the real accumulator, timing, hangs. The same checks on the NPU with the real model: engine/krow_engine.py --check
(test_on_the_npu runs it; only with NPU_TESTS=1, which needs the owner's approval)."""
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
import krow_emu as ke  # noqa: E402
import krow_host as kh  # noqa: E402
import probe_common as pc  # noqa: E402
from ngpu import verify_check as vc  # noqa: E402

needs_cl = pytest.mark.skipif(not shutil.which("cl"), reason="needs cl.exe (scripts\\py.cmd)")
IDS = [int(i) for i in np.random.default_rng(5).integers(0, ke.VOCAB, 80)]


@pytest.fixture(scope="module")
def parts(tmp_path_factory):
    """the small model, checked streams and emulated cores of every size, and engines made from them"""
    tmp, m = tmp_path_factory.mktemp("krow"), ke.SmallModel()
    streams = ke.streams(m.L, ke.kd.KS)
    runs = {k: ke.lane_run(tmp, m.L, k) for k in ke.kd.KS}
    return m, streams, runs


@pytest.fixture(scope="module")
def make(parts):
    m, streams, runs = parts
    made = {}

    def engine(*sizes, fresh=False):
        if fresh or sizes not in made:
            e = m.engine(ke.EmuNpu(m.L, runs), {k: streams[k] for k in sizes})
            if fresh:
                return e
            made[sizes] = e
        return made[sizes]
    return engine


@pytest.fixture(scope="module")
def plain(make):
    """logits of single steps over IDS, and the passes of check 1: positions 0 to 64, guess counts 1 to 7"""
    return vc.rows_equal_steps(make(1, 8), IDS)


@needs_cl
def test_rows_equal_single_steps(plain):
    assert len(plain) == 72


@needs_cl
@pytest.mark.parametrize("wrong_at", [1, 4, 7])
def test_decoding_goes_on_after_a_wrong_guess(make, plain, wrong_at):
    vc.wrong_guess(make(1, 8), IDS, 29, plain, wrong_at)  # the rows cross from one cache object into the next


@needs_cl
def test_speculative_tokens_equal_plain_ones(make):
    out, stats = vc.speculative_equals_plain(make(1, 8), IDS[:5], 40)
    assert stats["verifies"] >= 8 and 0 < stats["accepted"] < 39


@needs_cl
@pytest.mark.parametrize("sizes", [(1, 2, 4, 8), (8,), (2, 4)])
def test_other_programs_give_the_same_bits(make, plain, sizes):
    e = make(*sizes)
    e.reset()
    vc.same(e.feed(IDS[:30]), plain[29], "prompt")
    for g in range(1, 8):
        for i, lg in enumerate(e.step_verify_k(IDS[30], IDS[31:31 + g], 30)):
            vc.same(lg, plain[30 + i], f"sizes {sizes}, {g} guesses, row {i}")


@needs_cl
def test_feed_hands_out_every_pass_s_hidden_states(make):
    e = make(1, 8)
    e.reset()
    seen = []
    lg = e.feed(IDS[:21], on_rows=lambda t, rows: seen.append((t, rows.clone())))
    assert [(t, len(r)) for t, r in seen] == [(0, 8), (8, 8), (16, 5)]
    assert torch.equal(torch.cat([r for _, r in seen]), e.hidden)
    e.reset()
    vc.same(e.feed(IDS[:21]), lg, "the logits do not depend on the listener")


@needs_cl
def test_against_a_float_model(make, plain):
    h, want = ke.SmallModel().reference(IDS[:40])
    e = make(1, 8)
    e.reset()
    for t in range(0, 40, 8):
        lgs = e.step_verify_k(IDS[t], IDS[t + 1:t + 8], t)
        cos = torch.nn.functional.cosine_similarity(e.hidden, h[t:t + 8], dim=1)
        assert cos.min() > 0.9999  # another context or a neighbouring position gives less than 0.97 here
        for i, lg in enumerate(lgs):
            top = torch.topk(lg, 8).indices  # exact ones
            assert (lg[top] - want[t + i][top]).abs().max() < 0.05
            assert float(want[t + i].max() - want[t + i][lg.argmax()]) < 0.05



@needs_cl
def test_end_of_the_cache(make):
    """no pass may write behind the last position: smaller programs take the rest, then a clear error"""
    e = make(1, 8)
    ids = (IDS * 2)[:128]
    e.reset()
    e.feed(ids[:121])
    e.passes.clear()
    rows = e.step_verify_k(ids[121], ids[122:128], 121)
    assert len(rows) == 7 and [(k, t) for k, _, t, _, _ in e.passes] == [(1, t) for t in range(121, 128)]
    with pytest.raises(ValueError):
        e.step(1, 128)
    with pytest.raises(ValueError):
        e.step_verify_k(1, [2], 127)
    only8 = make(8)
    only8.reset()
    only8.feed(ids[:121])
    with pytest.raises(ValueError, match="KV cache full"):
        only8.step(1, 121)


@needs_cl
def test_refused_calls_reach_no_npu(make):
    e = make(1, 8)
    e.reset()
    n = len(e.npu.log)
    with pytest.raises(ValueError, match="holds only"):
        e.step(1, 3)
    with pytest.raises(ValueError, match="at most 7"):
        e.step_verify_k(1, [2] * 8, 0)
    s = e.streams[1]
    spoilt = kh.Streams(s.L, 1, lambda t: s.make(t) ^ (np.arange(len(s.base)) == np.flatnonzero(~s.free)[100]))
    with pytest.raises(RuntimeError, match="static check"):
        spoilt.get(0)
    spoilt.base, spoilt.free = s.base, s.free
    e.streams[1] = spoilt
    with pytest.raises(RuntimeError, match="differs from the checked"):
        e.step(1, 0)
    e.streams[1] = s
    assert len(e.npu.log) == n


@needs_cl
def test_rows_are_worked_out_when_read(make, plain, monkeypatch):
    """rows=lazy: the same bits as rows=all in any reading order, and nothing is fetched for a row that nobody reads"""
    e, synced = make(1, 8), []
    real = e.npu.from_device
    monkeypatch.setattr(e.npu, "from_device", lambda i, at=0, n=None: (synced.append(at), real(i, at, n))[1])

    def logits_read():
        first = e.L.act["LOG"]
        return sorted({(at - first) // e.L.vocab for at in synced if at >= first})

    e.reset()
    e.feed(IDS[:30])
    synced.clear()
    monkeypatch.setattr(e, "rows", "all")
    want = e.step_verify_k(IDS[30], IDS[31:38], 30)
    assert logits_read() == list(range(8))
    synced.clear()
    monkeypatch.setattr(e, "rows", "lazy")
    got = e.step_verify_k(IDS[30], IDS[31:38], 30)
    assert len(got) == 8 and logits_read() == []
    for i in (2, 0):
        vc.same(got[i], want[i], f"row {i}")
        vc.same(got[i], plain[30 + i], f"row {i}")
    assert logits_read() == [0, 2] and got[2] is got[2]
    assert len(synced) == 2 + 2  # hidden states and shares, then the two rows once each
    for i, lg in enumerate(got):
        vc.same(lg, want[i], f"row {i}")
    vc.same(got[-1], want[7], "the last row")
    with pytest.raises(IndexError):
        got[8]


@needs_cl
def test_row_tokens_are_the_greedy_tokens_and_make_no_logits(make, plain, monkeypatch):
    import host_work
    e = make(1, 8)
    monkeypatch.setattr(e, "rows", "lazy")
    made = []
    real = e._logits
    monkeypatch.setattr(e, "_logits", lambda i, h: (made.append(i), real(i, h))[1])
    fast = 0
    for t in (30, 41, 60):
        e.reset()
        e.feed(IDS[:t])
        made.clear()
        rows = e.step_verify_k(IDS[t], IDS[t + 1:t + 8], t)
        for i in (3, 0, 7, 3):
            assert rows.token(i) == host_work.greedy(plain[t + i])
        fast += 3 - len(made)
        assert set(made) <= {0, 3, 7}
        vc.same(rows[1], plain[t + 1], "a row read after its neighbours' tokens")
        assert rows.token(1) == host_work.greedy(plain[t + 1])
    assert fast >= 7       # the slow way only for the odd row
    from ngpu import head
    top = head.screen_top()
    if top is not None:    # the kernel's candidates in place of numpy's: the same tokens
        monkeypatch.setattr(e, "top", top)
        again = e.step_verify_k(IDS[60], IDS[61:68], 60)
        made.clear()
        assert [again.token(i) for i in range(8)] == [host_work.greedy(plain[60 + i]) for i in range(8)]
        assert len(made) <= 1
        monkeypatch.setattr(e, "top", None)
    e.step(IDS[0], 0)
    with pytest.raises(RuntimeError, match="later pass"):
        rows.token(2)
    assert rows.token(3) == host_work.greedy(plain[60 + 3])   # known already


@needs_cl
def test_the_accept_loop_with_row_tokens_gives_plain_tokens(make, plain):
    import host_work
    from ngpu.draft import spec_generate_k
    e = make(1, 8)
    P, n = 20, 40
    e.reset()
    lg = e.feed(IDS[:P])
    want, t = [host_work.greedy(lg)], P
    while len(want) < n:
        want.append(host_work.greedy(e.step(want[-1], t)))
        t += 1
    e.reset()
    st = {}
    got = spec_generate_k(e.step, e.step_verify_k, e.feed(IDS[:P]), P, n, host_work.greedy, vc.Guesses(IDS[:P], want, ke.VOCAB), 8,
                          tmax=e.L.tmax, stats=st)
    assert got == want and st["accepted"] > 0


@needs_cl
def test_a_row_cannot_be_read_after_the_next_pass(make, plain, monkeypatch):
    """the buffer then holds the next pass's logits: an error instead of wrong logits"""
    e = make(1, 8)
    monkeypatch.setattr(e, "rows", "lazy")
    e.reset()
    e.feed(IDS[:30])
    rows = e.step_verify_k(IDS[30], IDS[31:38], 30)
    first = rows[0]
    e.step(IDS[31], 31)
    assert rows[0] is first
    vc.same(first, plain[30], "row 0, read in time")
    with pytest.raises(RuntimeError, match="later pass"):
        rows[1]


@needs_cl
def test_more_rows_than_one_pass_takes_are_read_at_once(make, plain, monkeypatch):
    e = make(2, 4)
    monkeypatch.setattr(e, "rows", "lazy")
    e.reset()
    e.feed(IDS[:30])
    for i, lg in enumerate(e.step_verify_k(IDS[30], IDS[31:38], 30)):
        vc.same(lg, plain[30 + i], f"row {i}")


def test_the_rows_switch(monkeypatch):
    monkeypatch.delenv("NPU_ROWS", raising=False)
    assert kh.rows_from_env() == "lazy"
    for v in ("lazy", "all"):
        monkeypatch.setenv("NPU_ROWS", v)
        assert kh.rows_from_env() == v
    monkeypatch.setenv("NPU_ROWS", "some")
    with pytest.raises(ValueError, match="NPU_ROWS"):
        kh.rows_from_env()


def test_the_static_check_sees_a_wrong_stream(parts):
    m, streams, _ = parts
    s = streams[8]
    bad, _ = ke.kd.check_words(m.L, 8, 24, s.make(25))  # 24: one cache object, 25: two
    assert bad
    assert ke.kd.check_words(m.L, 8, 121, s.make(120))[0]  # outside the cache


def test_rescoring_puts_an_exact_logit_on_top():
    """the 2-bit screen is shifted as a whole; without a correction logits that were not recomputed would win"""
    rng = np.random.default_rng(0)
    rows = torch.from_numpy(rng.standard_normal((4096, 64)).astype(np.float32)).to(torch.bfloat16)
    h = torch.from_numpy(rng.standard_normal(64).astype(np.float32))
    exact = rows.float() @ h
    for shift in (-30.0, 0.0, 30.0):
        lg = exact + shift + torch.from_numpy(rng.standard_normal(4096).astype(np.float32))
        kh.rescore(lg, h, rows.view(torch.int16).numpy().view(np.uint16), True, 64)
        assert int(lg.argmax()) == int(exact.argmax()) and lg.max() == exact.max()


@pytest.mark.skipif(os.environ.get("NPU_TESTS") != "1", reason="uses the NPU; needs the owner's approval (NPU_TESTS=1)")
def test_on_the_npu():
    r = subprocess.run([sys.executable, str(ROOT / "engine" / "krow_engine.py"), "--check"], cwd=ROOT)
    assert r.returncode == 0, f"exit code {r.returncode} (4: an NPU run did not complete: do not retry)"
