"""upstream's 2-row engine behind the k-row engine's interface: a fake engine, no NPU, no model"""
import random
import sys
import types

import pytest

from ngpu import models
from ngpu.draft import LookupK, spec_generate_k

EOS = 0


class Eng:
    """its "logits" are the next token, a fixed function of the tokens at the positions before"""

    def __init__(self, rule, tmax=256):
        self.rule, self.tmax, self.calls = rule, tmax, []

    def reset(self):
        self.seq = []

    def feed(self, ids):
        self.seq = list(ids)
        return self.rule(self.seq)

    def _put(self, tok, t):
        assert t <= len(self.seq) and t < self.tmax
        self.seq[t:] = [tok]
        return self.rule(self.seq)

    def step(self, tok, t):
        self.calls.append(("step", t))
        return self._put(tok, t)

    def step_verify(self, tok0, tok1, t):
        assert t + 1 < self.tmax
        self.calls.append(("verify", t))
        return self._put(tok0, t), self._put(tok1, t + 1)


def cycle(seq):
    """goes on as the text did 5 tokens ago"""
    return seq[-5]


def mixed(seq):
    return (seq[-1] * 7 + seq[-2] * 3 + len(seq) // 9) % 11 + 1


def plain(rule, prompt, n, tmax, eos=()):
    seq, new = list(prompt), []
    while True:
        new.append(rule(seq))
        seq.append(new[-1])
        if new[-1] in eos or len(new) >= n or len(seq) > tmax:
            return new


def spec(rule, prompt, n, tmax=256, k=2, eos=()):
    eng = Eng(rule, tmax)
    r = models.Rows(eng, k)
    r.reset()
    st = {}
    new = spec_generate_k(r.step, r.step_verify_k, r.feed(prompt), len(prompt), n, lambda x: x, LookupK(prompt, 4, 2), k, eos=eos,
                          tmax=r.tmax, stats=st)
    return new, eng, st


def test_same_tokens_as_the_plain_loop():
    prompt = [1, 2, 3, 4, 5] * 4
    new, _, st = spec(cycle, prompt, 60)
    assert new == plain(cycle, prompt, 60, 256)
    assert st["accepted"] > 20
    rnd = random.Random(1)
    prompt = [rnd.randrange(1, 12) for _ in range(40)]
    new, _, st = spec(mixed, prompt, 80)
    assert new == plain(mixed, prompt, 80, 256)
    assert st["verifies"] > st["accepted"]


def test_no_verify_past_the_cache():
    prompt = [1, 2, 3, 4, 5] * 4
    for tmax in (31, 32):
        new, eng, _ = spec(cycle, prompt, tmax - len(prompt), tmax)
        assert new == plain(cycle, prompt, tmax - len(prompt), tmax)
        assert all(t + (kind == "verify") < tmax for kind, t in eng.calls)


def test_end_token_inside_a_kept_guess():
    prompt = [1, 2, 3, 4, 9] * 4
    for eos in (1, 2, 3, 4, 9):
        new, _, st = spec(cycle, prompt, 60, eos={eos})
        assert new == plain(cycle, prompt, 60, 256, {eos})
        assert new[-1] == eos and new.count(eos) == 1


def test_one_row_never_verifies():
    _, eng, st = spec(cycle, [1, 2, 3, 4, 5] * 4, 30, k=1)
    assert st["verifies"] == 0 and {kind for kind, _ in eng.calls} == {"step"}


@pytest.mark.parametrize("k, drafts", [(2, [1, 2]), (2, []), (1, [1])])
def test_only_one_guess(k, drafts):
    eng = Eng(cycle)
    r = models.Rows(eng, k)
    r.reset()
    r.feed([1, 2, 3, 4, 5])
    with pytest.raises(ValueError):
        r.step_verify_k(1, drafts, 5)
    assert eng.calls == []


def choice(engine, k):
    return models.Choice(engine, k, (), 1.0, 0.2, 5.5, False)


@pytest.fixture
def fakes(monkeypatch):
    """stand-ins for the engine modules; returns [free GB, engines made]"""
    state = types.SimpleNamespace(free=8.0, made=[])

    def upstream(model_dir, tune, log):
        state.made.append(("gen", model_dir, tune.batch, tune.shared_kv, tune.w4, tune.tmax))
        return Eng(cycle, tune.tmax)

    def krow(model_dir, sizes, tmax, log):
        state.made.append(("krow", model_dir, tuple(sizes), tmax))
        return "k-row engine"

    monkeypatch.setitem(sys.modules, "gen_engine", types.SimpleNamespace(avail_gb=lambda: state.free, Engine=upstream))
    monkeypatch.setitem(sys.modules, "krow_engine", types.SimpleNamespace(Engine=krow))
    return state


def test_open_engine_int8(fakes):
    models.open_engine("m", models.Choice("rows2", 2, (), 1.0, 0.2, 5.5, False, "int8"), 1024)
    assert fakes.made == [("gen", "m", 2, 1, 0, 1024)]


def test_open_engine(fakes):
    r = models.open_engine("m", choice("rows2", 2), 1024)
    assert (r.k, r.tmax, r.hidden) == (2, 1024, None)
    assert models.open_engine("m", choice("plain", 1)).k == 1
    assert models.open_engine("m", choice("krow", 8)) == "k-row engine"
    assert fakes.made == [("gen", "m", 2, 1, 1, 1024), ("gen", "m", 1, 0, 1, 4096), ("krow", "m", (1, 8), 4096)]


@pytest.mark.parametrize("engine, k", [("krow", 8), ("rows2", 2), ("plain", 1)])
def test_too_little_ram_makes_no_engine(fakes, engine, k):
    fakes.free = 5.0
    with pytest.raises(MemoryError, match=r"5\.0.*5\.5"):
        models.open_engine("m", choice(engine, k))
    assert fakes.made == []
