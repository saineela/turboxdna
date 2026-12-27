"""The wait for an NPU run (engine/host_work.py Waiter) with a fake run object and a fake clock: block mode is upstream's
single run.wait(timeout); poll mode sleeps and polls run.state(), then makes the same single wait. A run that does not
complete stops the engine step with NPUFault, without a second start."""
import sys
from types import SimpleNamespace

import pytest

import engine_stubs
from engine_stubs import State

sys.path.insert(0, str(engine_stubs.ENGINE))
import host_work  # noqa: E402


class Clock:
    def __init__(self):
        self.t, self.sleeps = 100.0, []

    def __call__(self):
        return self.t

    def sleep(self, s):
        assert s >= 0
        if s:  # sleep(0) between polls only yields
            self.sleeps.append(s)
        self.t += s


class Run:
    """finishes `dur` s after start() in state `end` (None: never). state() costs 10 us; wait(ms) as XRT's: returns the
    state at completion or after ms, and wait(0) would block for ever, so it is an error here. stale: state() never
    moves from NEW (a driver that updates the state only inside wait)"""

    def __init__(self, clock, dur=0.030, end=State.COMPLETED, stale=False):
        self.c, self.dur, self.end, self.stale = clock, dur, end, stale
        self.starts, self.waits, self.polls = 0, [], 0

    def start(self):
        self.starts += 1
        self.done = None if self.end is None else self.c.t + self.dur

    def _now(self):
        return self.end if self.done is not None and self.c.t >= self.done else State.RUNNING

    def state(self):
        self.polls += 1
        self.c.t += 1e-5
        return State.NEW if self.stale else self._now()

    def wait(self, ms=0):
        assert ms >= 1, "wait(0) blocks without a timeout"
        self.waits.append(ms)
        until = self.c.t + ms / 1000
        self.c.t = min(until, max(self.c.t, self.done)) if self.done is not None else until
        return self._now()


def waiter(c, mode, **kw):
    return host_work.Waiter(State.COMPLETED, mode=mode, clock=c, sleep=c.sleep, **kw)


def go(w, run, c, timeout_ms=30000, host_s=0.0):
    t = c()
    run.start()
    c.t += host_s  # work between start() and the wait (the next instruction stream)
    return w.wait(run, timeout_ms, t)


def test_block_is_the_upstream_call():
    c = Clock()
    w, r = waiter(c, "block"), Run(c)
    for _ in range(3):
        assert go(w, r, c) == State.COMPLETED
    assert r.waits == [30000] * 3 and r.polls == 0 and c.sleeps == []


def test_poll_first_run_blocks_then_sleeps_and_polls():
    c = Clock()
    w, r = waiter(c, "poll", lead_s=0.002), Run(c)
    assert go(w, r, c) == State.COMPLETED
    assert r.polls == 0 and c.sleeps == []  # no expected time yet
    t = c()
    assert go(w, r, c) == State.COMPLETED
    assert c.sleeps[0] == pytest.approx(0.028, abs=1e-4)
    assert 0 < r.polls <= 250
    assert c() - t == pytest.approx(0.030, abs=1e-4)
    assert len(r.waits) == 2  # one per run


def test_poll_counts_the_host_work_already_done():
    c = Clock()
    w, r = waiter(c, "poll", lead_s=0.002), Run(c)
    go(w, r, c)
    go(w, r, c, host_s=0.010)
    assert c.sleeps[0] == pytest.approx(0.018, abs=1e-4)
    go(w, r, c, host_s=0.050)  # longer than the run: nothing to sleep
    assert len(c.sleeps) == 1


def test_poll_expected_time_follows_shorter_and_longer_runs():
    c = Clock()
    w, r = waiter(c, "poll", lead_s=0.002, window_s=0.004, history=4), Run(c)
    for _ in range(2):
        go(w, r, c)
    r.dur = 0.020
    for _ in range(8):
        t = c()
        go(w, r, c)
    assert c() - t == pytest.approx(0.020, abs=1e-4)
    r.dur = 0.040  # past the window: the blocking wait takes over
    t = c()
    assert go(w, r, c) == State.COMPLETED
    assert c() - t == pytest.approx(0.040, abs=1e-3)
    for _ in range(5):
        go(w, r, c)
    n = r.polls
    go(w, r, c)
    assert r.polls > n and c.sleeps[-1] == pytest.approx(0.038, abs=1e-3)


def test_poll_state_that_never_updates_falls_back_to_the_wait():
    c = Clock()
    w, r = waiter(c, "poll", lead_s=0.002, window_s=0.004), Run(c, stale=True)
    go(w, r, c)
    t = c()
    assert go(w, r, c) == State.COMPLETED
    assert c() - t <= 0.0341 and r.polls <= 700 and len(r.waits) == 2


@pytest.mark.parametrize("mode", ["block", "poll"])
@pytest.mark.parametrize("end,want", [(State.ERROR, State.ERROR), (State.TIMEOUT, State.TIMEOUT),
                                      (None, State.RUNNING)])
def test_a_run_that_does_not_complete_keeps_its_state_and_the_timeout(mode, end, want):
    c = Clock()
    w, r = waiter(c, mode), Run(c)
    go(w, r, c)  # history, so poll mode really polls
    r.end = end
    t = c()
    assert go(w, r, c, timeout_ms=500) == want
    assert r.starts == 2 and len(r.waits) == 2
    took = c() - t
    if end is None:
        assert took == pytest.approx(0.5, abs=2e-3)
    else:  # a failed run is noticed by the wait: at most the polling window after it ended
        assert 0.029 < took < 0.035


def test_poll_timeout_shorter_than_the_expected_run():
    c = Clock()
    w, r = waiter(c, "poll"), Run(c)
    go(w, r, c)
    t = c()
    assert go(w, r, c, timeout_ms=10) == State.RUNNING
    assert c() - t == pytest.approx(0.010, abs=2e-3)


def test_polling_turns_itself_off_when_the_state_never_updates():
    c = Clock()
    w, r = waiter(c, "poll"), Run(c, stale=True)
    for _ in range(1 + host_work.Waiter.STALE_LIMIT):
        go(w, r, c)
    n, t = r.polls, c()
    assert go(w, r, c) == State.COMPLETED
    assert r.polls == n and r.waits[-1] == 30000 and c() - t == pytest.approx(0.030, abs=1e-4)


def test_host_work_longer_than_the_run_does_not_inflate_the_expected_time():
    c = Clock()
    w, r = waiter(c, "poll", lead_s=0.002), Run(c)
    go(w, r, c)
    for _ in range(10):
        go(w, r, c, host_s=0.080)
    c.sleeps.clear()
    go(w, r, c)
    assert not c.sleeps or c.sleeps[0] <= 0.028 + 1e-4


def test_a_failed_run_does_not_change_the_expected_time():
    c = Clock()
    w, r = waiter(c, "poll", lead_s=0.002), Run(c)
    go(w, r, c)
    r.end, r.dur = State.ERROR, 0.001
    go(w, r, c)
    r.end, r.dur = State.COMPLETED, 0.030
    c.sleeps.clear()
    go(w, r, c)
    assert c.sleeps[0] == pytest.approx(0.028, abs=1e-4)


def test_mode_from_the_environment(monkeypatch):
    monkeypatch.delenv("NPU_WAIT", raising=False)
    assert host_work.Waiter(State.COMPLETED).mode == "block"
    monkeypatch.setenv("NPU_WAIT", "poll")
    assert host_work.Waiter(State.COMPLETED).mode == "poll"
    monkeypatch.setenv("NPU_WAIT", "spin")
    with pytest.raises(ValueError):
        host_work.Waiter(State.COMPLETED)


# ---- in the engine ----
def engine(ge, mode, run, run_attr):
    """an Engine holding only what step() / _run2() read, around a fake run"""
    c = run.c
    e = object.__new__(ge.Engine)
    e.nseq, e.sub_ok, e.shared_kv, e.tmax, e.tune = 1, False, False, 4096, SimpleNamespace(prefetch=False)
    e.pref = e.pref2 = e.pref_x = None
    e.ib = e.ib2 = 0
    e.ins = e.ins2 = [SimpleNamespace(handle=lambda *a: None)] * 2
    e.usedq, e.nfed, e.t_insts, e.log = [0], [0], [], lambda *a: None
    e.write_token = lambda *a: None
    e.prepare = e.prepare2 = lambda *a: 64
    e.logits = lambda q: "logits"
    run.set_arg = lambda *a: None
    setattr(e, run_attr, run)
    e.waiter = e.waiter2 = waiter(c, mode)
    return e


@pytest.mark.parametrize("mode", ["block", "poll"])
@pytest.mark.parametrize("batch", [1, 2])
@pytest.mark.parametrize("end", [State.ERROR, State.TIMEOUT, None])
def test_engine_step_that_does_not_complete_raises_and_does_not_retry(monkeypatch, mode, batch, end):
    ge = engine_stubs.load(monkeypatch)
    c = Clock()
    r = Run(c)
    e = engine(ge, mode, r, "run" if batch == 1 else "run2")

    def step(t):
        return e.step(1, t) if batch == 1 else e._run2((1, 2), (t, t + 1), lambda ts: None)

    step(0)
    used, fed = list(e.usedq), list(e.nfed)
    r.end = end
    t = c()
    with pytest.raises(ge.NPUFault) as f:
        step(1)
    assert f.value.state == (State.RUNNING if end is None else end)
    assert r.starts == 2 and len(r.waits) == 2
    assert e.usedq == used and e.nfed == fed and e.pref is None
    assert c() - t <= 30.01
