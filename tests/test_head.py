"""The EAGLE-3 draft head on the CPU (ngpu/head.py): kernel, packing, cache and rollback. No NPU.

The head's sizes are fixed, so the tests use random weights of the real shapes (a small output layer) and the numpy path; the AVX-512
kernel is compared with numpy where this machine can build it. The last tests need the downloaded head and are skipped without it."""
import os

import numpy as np
import pytest

from ngpu import head as H

RNG = np.random.default_rng(7)
VOCAB, OUT = 600, 256


def random_mat(rows, cols, scale=0.02):
    return H.Mat(RNG.integers(0, 256, (rows, cols // 2), dtype=np.uint8), np.full((rows, cols // 128), scale / 4, np.float32))


@pytest.fixture(scope="module")
def weights(tmp_path_factory):
    d = {}
    for n, (r, c) in dict(kvq=(3072, 4096), o=(2048, 2048), gu=(8192, 2048), down=(2048, 4096), lm=(OUT, 2048),
                          map=(2048, 4096)).items():
        M = random_mat(r, c)
        d["nib_" + n], d["scale_" + n] = M.nib, M.scale
    R = H.Mat(d["nib_lm"], d["scale_lm"]).f32()
    d["lm_bits"], d["lm_rowscale"] = np.packbits(R > 0, axis=1, bitorder="little"), np.abs(R).mean(1).astype(np.float32)
    for n in ("hidden_norm", "input_layernorm", "post_attention_layernorm", "norm"):
        d[n] = (1 + 0.1 * RNG.standard_normal(2048)).astype(np.float32)
    d["map_bias"] = (0.1 * RNG.standard_normal(2048)).astype(np.float32)
    d["map_first"] = RNG.standard_normal(2048).astype(np.float32)
    d["d2t"] = RNG.permutation(VOCAB)[:OUT].astype(np.int32)
    path = tmp_path_factory.mktemp("head") / "head.npz"
    np.savez(path, **d)
    return str(path)


@pytest.fixture(scope="module")
def emb():
    return (0.05 * RNG.standard_normal((VOCAB, 2048))).astype(np.float32)


def make(weights, emb, kernel="numpy", **kw):
    return H.Eagle3Head(weights=weights, emb=emb, kernel=kernel, log=lambda *a: None, **kw)


def hidden(n, seed=1):
    return np.random.default_rng(seed).standard_normal((n, 2048)).astype(np.float32)


TOKS = [int(t) for t in np.random.default_rng(3).integers(0, VOCAB, 40)]


def test_pack_is_the_engines_int4():
    import torch
    from ngpu.eval import model as m
    W = (0.02 * RNG.standard_normal((16, 256))).astype(np.float32)
    assert np.array_equal(H.Mat.of(W).f32(), m.deq(torch.from_numpy(W)).numpy())


def test_bf16_bits():
    import torch
    x = torch.randn(64).bfloat16()
    assert np.array_equal(H.bf16_f32(x.view(torch.int16).numpy().view(np.uint16)), x.float().numpy())


def test_safetensors_map(tmp_path):
    import torch
    from safetensors.torch import save_file
    a, b = torch.randn(3, 4), torch.randn(5).bfloat16()
    save_file({"a": a, "b": b}, str(tmp_path / "x.safetensors"))
    r = H.st_arrays(str(tmp_path / "x.safetensors"))
    assert np.array_equal(r["a"], a.numpy()) and np.array_equal(H.as_f32(r["b"]), b.float().numpy())


def test_rope_is_the_targets():
    import torch
    from ngpu.eval import model as m
    x = RNG.standard_normal((5, 8, 64)).astype(np.float32)
    pos = np.array([0, 1, 7, 300, 4000])
    want = m.rope(torch.from_numpy(x).transpose(0, 1), torch.from_numpy(pos)).transpose(0, 1).numpy()
    assert np.allclose(H.rope(x, pos), want, atol=1e-3)   # f32 angles: at position 4000 the two differ by 1e-4


def avx512_kernel():
    if not H.cpu_has_avx512() or H.build_kernel() is None:
        pytest.skip("no AVX-512 or no compiler")
    return H.Kernel(3, "avx512")


@pytest.mark.parametrize("rows, cols, B", [(70, 128, 1), (513, 2048, 3), (300, 4096, 8), (9000, 256, 2)])
def test_kernel_equals_numpy(rows, cols, B):
    k = avx512_kernel()
    M = random_mat(rows, cols)
    x = RNG.standard_normal((B, cols)).astype(np.float32) * np.array([1e-3, 1, 50, 7, 1, 1, 1, 1], np.float32)[:B, None]
    want = x @ M.f32().T
    got = k.mv(M, x)
    assert got.shape == want.shape
    assert np.abs(got - want).max(1).tolist() <= (2e-4 * np.abs(want).max(1)).tolist()   # the vectors are rounded to int16
    assert np.array_equal(k.mv(M, x[:1], 7), got[:1, :7])


def test_kernel_more_than_8_vectors_and_zero():
    k = avx512_kernel()
    M = random_mat(64, 256)
    x = RNG.standard_normal((19, 256)).astype(np.float32)
    x[4] = 0
    got = k.mv(M, x)
    assert np.allclose(got, x @ M.f32().T, rtol=0, atol=2e-4 * np.abs(got).max())
    assert not got[4].any()


def test_kernel_from_many_threads_at_once():
    import threading
    k = avx512_kernel()
    M = random_mat(2048, 2048)
    x = RNG.standard_normal((1, 2048)).astype(np.float32)
    want, bad = k.mv(M, x), []

    def work():
        for _ in range(50):
            if not np.array_equal(k.mv(M, x), want):
                bad.append(1)
    th = [threading.Thread(target=work) for _ in range(3)]
    [t.start() for t in th]
    [t.join() for t in th]
    assert not bad


def test_sign_screen_equals_numpy():
    k = avx512_kernel()
    W = RNG.standard_normal((700, 2048)).astype(np.float32)
    bits, scale = np.packbits(W > 0, axis=1, bitorder="little"), np.abs(W).mean(1).astype(np.float32)
    x = RNG.standard_normal(2048).astype(np.float32) * 3
    want = (np.where(W > 0, 1, -1) * scale[:, None]) @ x
    assert np.allclose(k.sign(bits, scale, x), want, rtol=0, atol=0.01 * np.abs(want).max())   # x is rounded to 10 bits


def test_screened_output_layer_finds_the_best_row(weights, emb):
    avx512_kernel()
    a, b = make(weights, emb, kernel="avx512", screen=0), make(weights, emb, kernel="avx512", screen=64)
    assert a.screen == 0 and b.screen == 64
    same = 0
    for seed in range(20):
        x = hidden(1, seed)
        same += a._pick(x)[0] == b._pick(x)[0]
    assert same >= 12   # random weights: far harder than the trained ones, where 128 rows hold the best one 98 times in 100


def test_head_kernel_gives_numpy_guesses(weights, emb):
    avx512_kernel()
    a, b = make(weights, emb), make(weights, emb, kernel="avx512", screen=0)
    for h in (a, b):
        h.reset(TOKS[:20])
        h.observe(0, hidden(19))
    (ta, pa), (tb, pb) = a.draft(4), b.draft(4)
    assert ta == tb and np.allclose(pa, pb, rtol=0.05)


def test_draft_needs_all_hidden_states(weights, emb):
    h = make(weights, emb)
    h.reset(TOKS[:10])
    assert h.draft(3) == ([], [])
    h.observe(0, hidden(8))
    assert not h.ready() and h.draft(3) == ([], [])     # the state of position 8 is missing
    h.observe(8, hidden(9)[8:])
    toks, ps = h.draft(3)
    assert len(toks) == len(ps) == 3 and all(0 < p <= 1 for p in ps) and set(toks) <= set(h.d2t.tolist())
    with pytest.raises(ValueError):
        h.observe(11, hidden(1))                         # a gap


def test_drafts_leave_nothing_behind(weights, emb):
    """a head that drafted at every step, with guesses that were all thrown away, drafts like a head that only watched"""
    n0, Hs = 12, hidden(len(TOKS))
    busy, quiet = make(weights, emb), make(weights, emb)
    for h in (busy, quiet):
        h.reset(TOKS[:n0])
        h.observe(0, Hs[:n0 - 1])
    for t in range(n0, len(TOKS)):
        got = busy.draft(1 + t % 4)
        assert len(got[0]) == 1 + t % 4
        for h in (busy, quiet):
            h.push(TOKS[t])
            h.observe(t - 1, Hs[t - 1:t])
    a, b = busy.draft(5), quiet.draft(5)
    assert a[0] == b[0] and np.allclose(a[1], b[1], rtol=1e-4)
    assert busy.nkv == quiet.nkv == len(TOKS) - 1
    assert np.allclose(busy.K[:, :busy.nkv], quiet.K[:, :quiet.nkv], atol=1e-5)
    assert np.allclose(busy.V[:, :busy.nkv], quiet.V[:, :quiet.nkv], atol=1e-5)


def test_rows_in_batches_equal_rows_one_by_one(weights, emb):
    Hs = hidden(len(TOKS))
    a, b = make(weights, emb), make(weights, emb)
    a.reset(TOKS)
    a.observe(0, Hs[:len(TOKS) - 1])
    b.reset(TOKS[:2])
    b.observe(0, Hs[:1])
    for t in range(2, len(TOKS)):
        b.draft(1)
        b.push(TOKS[t])
        b.observe(t - 1, Hs[t - 1:t])
    x, y = a.draft(3), b.draft(3)
    assert x[0] == y[0] and np.allclose(x[1], y[1], rtol=1e-3)


def test_draft_is_repeatable_and_stop_cuts_it(weights, emb):
    h = make(weights, emb)
    h.reset(TOKS[:15])
    h.observe(0, hidden(14))
    full = h.draft(6)
    again = h.draft(6)
    assert again[0] == full[0] and np.allclose(again[1], full[1], rtol=1e-3)
    seen = []
    cut = h.draft(6, stop=lambda i, ps, toks: seen.append((i, list(ps))) or i == 2)
    assert cut[0] == full[0][:3] and [i for i, _ in seen] == [0, 1, 2] and np.allclose(seen[-1][1], cut[1])
    assert h.steps == 6 + 6 + 3 and h.calls == 3


def test_cache_grows(weights, emb):
    h = make(weights, emb)
    toks = [int(t) for t in np.random.default_rng(5).integers(0, VOCAB, 1100)]
    h.reset(toks[:1090])
    h.observe(0, hidden(1089))
    first = h.draft(2)
    for t in toks[1090:]:
        h.push(t)
    h.observe(1089, hidden(10, seed=2))
    assert len(h.draft(8)[0]) == 8 and h.nkv == 1099 and first[0]


def test_begin_of_text_uses_the_stored_input(weights, emb, monkeypatch):
    monkeypatch.setattr(H, "BOS", 3)
    h = make(weights, emb)
    h.reset([3, 5, 6])
    h.observe(0, hidden(2))
    assert np.array_equal(h._fuse(0, 2)[0], h.map_first)
    h.reset([7, 5, 6])
    h.observe(0, hidden(2))
    assert not np.array_equal(h._fuse(0, 2)[0], h.map_first)


# ---- the downloaded head ----
REAL = os.path.join(H.WORK, "head-int4-v2.npz")
HID = os.path.join(H.WORK, "hidden.pt")


@pytest.mark.skipif(not (os.path.exists(REAL) and os.path.exists(HID)), reason="needs ngpu.head_fit's files in cache/head-eagle3")
def test_real_head_guesses_as_the_reference_implementation():
    """fed with the head's own fused input (three hidden states through its fc layer), the int4 head guesses what
    ngpu/eval/model.py's Eagle3 with int4 weights guesses"""
    import torch
    from ngpu import head_fit as hf
    from ngpu.eval import model as m
    torch.set_num_threads(2)
    torch.set_grad_enabled(False)
    r = next(x for x in torch.load(HID, weights_only=True) if x["group"] == "ours" and x["set"] == "edit")
    toks = (r["prompt"] + r["answer"])[:120]
    fc, _ = hf.head_fc()
    g = torch.cat([r[f"h{i}"].float() for i in hf.LAYERS], 1)[:120] @ fc.T
    anchors = torch.arange(60, 119, 6)
    want = m.Eagle3(int4=True).draft(torch.tensor(toks), g, anchors, K=3)[0].tolist()
    h = H.Eagle3Head(weights=REAL, fused=True, kernel="numpy" if not H.cpu_has_avx512() else None, screen=0, log=lambda *a: None)
    got = []
    for a in anchors.tolist():
        h.reset(toks[:a + 1])
        h.observe(0, g[:a].numpy())
        got.append(h.draft(3)[0])
    same = sum(x == y for a, b in zip(got, want) for x, y in zip(a, b))
    assert same >= 27, (got, want)   # of 30: the reference rounds values to bf16, this one to int16


def test_head_in_the_accept_loop(weights, emb):
    """the real loop and drafter around the head: plain tokens come out, and after all the rejected guesses the head's cache is
    that of a head that only watched the accepted tokens"""
    from ngpu.draft import HeadDrafter, spec_generate_k
    seq = [int(t) for t in np.random.default_rng(11).integers(0, VOCAB, 60)]
    P, states = 10, hidden(60, seed=4)

    class Engine:
        def rows(self, toks, t):
            self.hidden, out, ok = states[t:t + len(toks)] + 0, [], True
            for i, x in enumerate(toks):
                ok = ok and x == seq[t + i]
                self.hidden[i] += 0 if ok else 9.0          # a rejected guess's state is of no use to anybody
                out.append(seq[t + i + 1] if ok and t + i + 1 < len(seq) else -1)
            return out

        def step(self, tok, t):
            return self.rows([tok], t)[0]

        def verify(self, tok, drafts, t):
            return self.rows([tok, *drafts], t)

    eng, head = Engine(), make(weights, emb)
    d = HeadDrafter(head, adaptive=False)
    d.start(seq[:P])
    d.observe(0, states[:P])
    st = {}
    out = spec_generate_k(eng.step, eng.verify, seq[P], P, len(seq) - P, lambda lg: lg, d, 8, stats=st, hidden=lambda: eng.hidden)
    assert out == seq[P:] and st["verifies"] > 10 and head.calls == d.counts["head"] > 10
    assert head.toks == seq[:-1]                 # the last token is not fed
    n = len(head.toks) - 1
    quiet = make(weights, emb)
    quiet.reset(head.toks)
    quiet.observe(0, states[:n])
    head.nh = n                                  # the last pass may have ended before its states were handed over
    assert head.draft(1)[0] == quiet.draft(1)[0] and head.nkv == quiet.nkv == n
    assert np.allclose(head.K[:, :n], quiet.K[:, :n], atol=1e-4)
    assert np.allclose(head.V[:, :n], quiet.V[:, :n], atol=1e-4)


def test_attention_kernel_equals_torch():
    import torch
    import torch.nn.functional as F
    k = avx512_kernel()
    rng = np.random.default_rng(8)
    cap = 300
    K, V = (rng.standard_normal((H.NKV, cap, H.HD)).astype(np.float32) for _ in range(2))
    q = (3 * rng.standard_normal((H.NH, H.HD))).astype(np.float32)
    for lo, n in ((0, 1), (0, 17), (5, 200), (0, 300), (299, 1)):
        want = F.scaled_dot_product_attention(torch.from_numpy(q.reshape(H.NKV, -1, H.HD)), torch.from_numpy(K[:, lo:lo + n]),
                                              torch.from_numpy(V[:, lo:lo + n])).numpy().reshape(H.NH, H.HD)
        assert np.allclose(k.attend(q, K, V, lo, n), want, rtol=0, atol=2e-5)
    with pytest.raises(ValueError):
        k.attend(q, K, V, 290, 11)


def test_warm_makes_the_rows_a_draft_would(weights, emb):
    """the prompt's rows made on the other thread, pass by pass, are the rows of a head that got all states at once"""
    avx512_kernel()
    Hs = hidden(len(TOKS))
    a, b = make(weights, emb, kernel="avx512"), make(weights, emb, kernel="avx512")
    a.reset(TOKS)
    a.observe(0, Hs[:len(TOKS) - 1])
    b.reset(TOKS)
    for t in range(0, len(TOKS) - 1, 8):
        b.observe(t, Hs[t:min(t + 8, len(TOKS) - 1)])
        b.warm()
    b.warm()                                     # nothing left to do
    b._wait()
    assert b.nkv == len(TOKS) - 2                # every row but the one the first draft makes with its token
    x, y = a.draft(3), b.draft(3)
    assert x[0] == y[0] and np.allclose(x[1], y[1], rtol=1e-3)
    assert np.allclose(a.K[:, :a.nkv], b.K[:, :b.nkv], atol=1e-5) and np.allclose(a.V[:, :a.nkv], b.V[:, :b.nkv], atol=1e-5)


def test_warm_s_failure_shows_at_the_next_call(weights, emb, monkeypatch):
    avx512_kernel()
    h = make(weights, emb, kernel="avx512")
    h.reset(TOKS)
    h.observe(0, hidden(len(TOKS) - 1))
    monkeypatch.setattr(h, "_catch_up", lambda a: 1 / 0)
    h.warm()
    with pytest.raises(ZeroDivisionError):
        h.draft(1)
    monkeypatch.undo()
    assert len(h.draft(2)[0]) == 2               # and the head goes on


def test_without_the_kernel_warm_does_nothing(weights, emb):
    h = make(weights, emb)
    h.reset(TOKS)
    h.observe(0, hidden(20))
    h.warm()
    assert h._job is None and h.nkv == 0
