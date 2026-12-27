"""The K-token speculative loop against a fake engine (no NPU)."""
import pytest

from ngpu.draft import LookupK, spec_generate_k

PROMPT = [1, 2, 3, 4]
ANSWER = [10, 11, 12, 13, 10, 11, 12, 13, 14, 10, 11, 12, 13, 14, 15, 16, 10, 11, 12, 13]
WRONG = 999


class FakeEngine:
    """A model that says PROMPT + ANSWER, with a KV cache: a row gives the right logits only if every position up to
    it holds the right token, so a wrong position or a rejected guess left in the cache changes the output.
    "Logits" are the best token itself (pick is the identity)."""

    def __init__(self, answer=ANSWER):
        self.seq = PROMPT + list(answer) + [0]
        self.kv = dict(enumerate(PROMPT[:-1]))  # the prompt pass, all but the last prompt token
        self.calls = []  # (name, position of the first row, rows)
        self.first = self._row(PROMPT[-1], len(PROMPT) - 1)

    def _row(self, tok, t):
        self.kv[t] = tok
        ok = all(self.kv.get(i) == self.seq[i] for i in range(t + 1))
        return self.seq[t + 1] if ok else -1

    def step(self, tok, t):
        self.calls.append(("step", t, 1))
        return self._row(tok, t)

    def verify_k(self, tok, drafts, t):
        self.calls.append(("verify", t, len(drafts) + 1))
        return [self._row(x, t + i) for i, x in enumerate([tok] + list(drafts))]


class Source:
    """A draft source: right for the first `good` guesses of each draft, wrong after. good=None: always right."""

    def __init__(self, good=None, answer=ANSWER):
        self.seq, self.good = PROMPT + list(answer), good
        self.hist = list(PROMPT)
        self.asked = []

    def push(self, tok):
        self.hist.append(tok)

    def draft_k(self, n):
        assert self.hist == self.seq[:len(self.hist)]  # told every accepted token, in order, once
        self.asked.append(n)
        L = len(self.hist)
        right = self.seq[L:L + n]
        good = len(right) if self.good is None else min(self.good, len(right))
        return right[:good] + [WRONG] * (n - good)


class NoDraft(Source):
    def draft_k(self, n):
        return []


def run(src, k, n=len(ANSWER), answer=ANSWER, **kw):
    eng, st = FakeEngine(answer), {}
    out = spec_generate_k(eng.step, eng.verify_k, eng.first, len(PROMPT), n, lambda lg: lg, src, k, stats=st, **kw)
    return out, eng, st


@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize("make", [Source, lambda: Source(good=0), lambda: Source(good=1), lambda: Source(good=2),
                                  NoDraft, lambda: LookupK(PROMPT), lambda: LookupK(PROMPT, min_n=3)],
                         ids=["right", "wrong", "one", "two", "none", "lookup2", "lookup3"])
def test_output_equals_plain_decoding(make, k):
    out, _, _ = run(make(), k)
    assert out == ANSWER


def test_right_drafts_fill_every_row():
    out, eng, st = run(Source(), k=4)
    assert out == ANSWER
    # 1 token from the prompt pass, then 4 per pass: 19 = 4 + 4 + 4 + 4 + 3
    assert [rows for _, _, rows in eng.calls] == [4, 4, 4, 4, 3]
    assert st == {"steps": 0, "verifies": 5, "accepted": 14}


def test_wrong_drafts_give_one_token_a_pass():
    out, eng, st = run(Source(good=0), k=4)
    assert out == ANSWER
    assert st["accepted"] == 0 and len(eng.calls) == len(ANSWER) - 1


def test_partly_right_drafts_keep_the_right_part():
    out, _, st = run(Source(good=2), k=8)
    assert out == ANSWER
    assert st == {"steps": 1, "verifies": 6, "accepted": 12}  # the last token needs no guess


def test_lookup_drafts_are_accepted():
    out, _, st = run(LookupK(PROMPT), k=4)
    assert out == ANSWER and st["accepted"] > 0 and st["verifies"] > 0 and st["steps"] > 0


def test_no_draft_only_steps():
    out, eng, st = run(NoDraft(), k=8)
    assert out == ANSWER
    assert {name for name, _, _ in eng.calls} == {"step"}
    assert st == {"steps": len(ANSWER) - 1, "verifies": 0, "accepted": 0}


def test_k1_never_asks_for_a_draft():
    src = Source()
    out, eng, _ = run(src, k=1)
    assert out == ANSWER and not src.asked
    assert {name for name, _, _ in eng.calls} == {"step"}


@pytest.mark.parametrize("at", [0, 1, 3, 5])
def test_nothing_after_eos(at):
    answer = ANSWER[:at] + [2] + ANSWER[at:]
    src = Source(answer=answer)
    out, _, _ = run(src, k=8, n=len(answer), answer=answer, eos=(2,))
    assert out == answer[:at + 1]
    assert 2 not in src.hist[len(PROMPT):]  # the end token is not fed


@pytest.mark.parametrize("n", [1, 2, 5, 6])
def test_stops_at_n_without_spare_rows(n):
    out, eng, _ = run(Source(), k=4, n=n)
    assert out == ANSWER[:n]
    assert sum(rows for _, _, rows in eng.calls) == n - 1


def test_n_zero():
    out, eng, _ = run(Source(), k=4, n=0)
    assert out == [] and not eng.calls


@pytest.mark.parametrize("room", [1, 2, 3, 6])
def test_no_verify_past_tmax(room):
    tmax = len(PROMPT) + room
    out, eng, _ = run(Source(), k=4, n=room + 1, tmax=tmax)
    assert out == ANSWER[:room + 1]
    assert all(t + rows <= tmax for _, t, rows in eng.calls)


def test_tmax_shortens_the_draft():
    tmax = len(PROMPT) + 6
    out, eng, _ = run(Source(), k=4, tmax=tmax)
    assert out == ANSWER  # past tmax it only steps (the caller limits n to the cache size)
    assert [c for c in eng.calls if c[0] == "verify"] == [("verify", 4, 4), ("verify", 8, 2)]
    assert all(name == "step" for name, t, _ in eng.calls if t >= tmax - 1)


def test_long_drafts_are_cut():
    class Long(Source):
        def draft_k(self, n):
            return super().draft_k(n + 5)

    out, eng, _ = run(Long(), k=4)
    assert out == ANSWER and max(rows for _, _, rows in eng.calls) == 4


def test_bad_k():
    with pytest.raises(ValueError):
        run(Source(), k=0)


def test_wrong_number_of_rows_is_an_error():
    eng = FakeEngine()
    with pytest.raises(ValueError):
        spec_generate_k(eng.step, lambda tok, d, t: eng.verify_k(tok, d, t)[:-1], eng.first, len(PROMPT), 8,
                        lambda lg: lg, Source(), 4)


# ---- a draft head in the loop ----
from ngpu.draft import HeadDrafter, copy_from  # noqa: E402

FRESH = list(range(100, 140))  # nothing repeats: lookup has no guess


class HiddenEngine(FakeEngine):
    """also gives "hidden states": (position, token) of every row of the last call, rejected guesses included"""

    def step(self, tok, t):
        self.hidden = [(t, tok)]
        return super().step(tok, t)

    def verify_k(self, tok, drafts, t):
        self.hidden = [(t + i, x) for i, x in enumerate([tok] + list(drafts))]
        return super().verify_k(tok, drafts, t)


class FakeHead:
    """right for the first `good` guesses. Checks what a head relies on: every accepted token and the hidden state of every position,
    once and in order, and never the row of a rejected guess"""

    def __init__(self, answer, good=None, probs=(0.9,) * 8, cost=0.0, clock=None):
        self.seq, self.good, self.probs, self.cost, self.clock = PROMPT + list(answer), good, probs, cost, clock
        self.calls = []

    def reset(self, prompt):
        self.toks, self.seen = list(prompt), 0

    def push(self, tok):
        self.toks.append(tok)

    def observe(self, t, rows):
        assert t == self.seen
        for i, (pos, tok) in enumerate(rows):
            assert pos == t + i and tok == self.seq[pos]
        self.seen += len(rows)

    def ready(self):
        return self.seen >= len(self.toks) - 1

    def draft(self, n, stop=None):
        assert self.ready() and self.toks == self.seq[:len(self.toks)]
        L, out, ps = len(self.toks), [], []
        for i in range(n):
            ok = L + i < len(self.seq) and (self.good is None or i < self.good)
            out.append(self.seq[L + i] if ok else WRONG)
            ps.append(self.probs[i])
            if self.clock:
                self.clock.t += self.cost
            if stop is not None and stop(i, ps, out):
                break
        self.calls.append(len(out))
        return out, ps


def run_head(head, k, answer=FRESH, n=None, **kw):
    eng, st = HiddenEngine(answer), {}
    d = HeadDrafter(head, PROMPT, **kw)
    d.observe(0, [(i, t) for i, t in enumerate(PROMPT)])
    out = spec_generate_k(eng.step, eng.verify_k, eng.first, len(PROMPT), n or len(answer), lambda lg: lg, d, k, stats=st,
                          hidden=lambda: eng.hidden)
    return out, eng, st, d


@pytest.mark.parametrize("k", [1, 2, 4, 8])
@pytest.mark.parametrize("good", [None, 0, 1, 2])
@pytest.mark.parametrize("answer", [FRESH, ANSWER], ids=["fresh", "repeating"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_head_output_equals_plain_decoding(k, good, answer, adaptive):
    head = FakeHead(answer, good)
    out, _, _, _ = run_head(head, k, answer, adaptive=adaptive)
    assert out == answer
    assert head.seen == len(PROMPT) + len(answer) - 1     # the last token is never fed


def test_head_drafts_where_lookup_has_nothing():
    head = FakeHead(FRESH)
    out, eng, st, d = run_head(head, 8, adaptive=False)
    assert out == FRESH
    assert [rows for _, _, rows in eng.calls][:3] == [4, 4, 4]      # keep = 3 guesses a pass
    assert st["steps"] == 0 and d.counts["head"] == len(head.calls) == st["verifies"] and d.counts["lookup"] == 0


def test_lookup_goes_first_and_the_head_is_not_run():
    answer = PROMPT[1:] + PROMPT + PROMPT      # after 3 tokens the history's end has occurred before
    head = FakeHead(answer, good=0)
    out, _, _, d = run_head(head, 8, answer, adaptive=False)
    assert out == answer and d.counts["lookup"] >= 1
    assert d.counts["head"] == len(head.calls) <= 4


def test_lookup_continues_the_heads_guesses():
    answer = [50, 51, 52, 53, 54, 55, 56, 57, 60, 61, 50, 51, 52, 53, 54, 55, 56, 57, 70]
    head = FakeHead(answer)
    eng, d = HiddenEngine(answer), HeadDrafter(head, PROMPT, adaptive=False)
    d.observe(0, [(i, t) for i, t in enumerate(PROMPT)])
    for t in answer[:11]:
        d.push(t)                               # the history ends in 61, 50: no 3 tokens that occurred before
    head.seen = len(PROMPT) + 10
    assert d.draft_k(7) == [51, 52, 53, 54, 55, 56, 57]    # 3 guesses of the head, then 50 51 52 53 is found and copied on
    assert head.calls == [3] and d.counts["extended"] == 1
    assert d.draft_k(2) == [51, 52]                        # no room to continue


def test_an_unlikely_first_guess_is_not_sent():
    head = FakeHead(FRESH, probs=(0.2,) * 8)
    out, eng, st, d = run_head(head, 8, adaptive=False, p_min=0.3)
    assert out == FRESH and st["verifies"] == 0 and d.counts["head_unsent"] == len(FRESH) - 2


def test_the_head_stops_when_it_is_unsure():
    head = FakeHead(FRESH, probs=(0.9, 0.5, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9))
    out, _, _, _ = run_head(head, 8, adaptive=False, keep=6, c_min=0.5)
    assert out == FRESH and set(head.calls[:-2]) == {2}    # 0.9 x 0.5 is below 0.5: the second guess is the last


class Clock:
    t = 0.0

    def __call__(self):
        return self.t


class TimedEngine(HiddenEngine):
    def __init__(self, answer, clock, step_s=0.020, verify_s=0.028):
        super().__init__(answer)
        self.clock, self.step_s, self.verify_s = clock, step_s, verify_s

    def step(self, tok, t):
        self.clock.t += self.step_s
        return super().step(tok, t)

    def verify_k(self, tok, drafts, t):
        self.clock.t += self.verify_s
        return super().verify_k(tok, drafts, t)


def timed(good, cost, n=400):
    answer, clock = list(range(1000, 1000 + n)), Clock()
    head = FakeHead(answer, good, cost=cost, clock=clock)
    eng, d = TimedEngine(answer, clock), HeadDrafter(head, PROMPT, clock=clock)
    d.observe(0, [(i, t) for i, t in enumerate(PROMPT)])
    out = spec_generate_k(eng.step, eng.verify_k, eng.first, len(PROMPT), n, lambda lg: lg, d, 8, hidden=lambda: eng.hidden)
    assert out == answer
    return d, clock.t


def test_a_useless_head_is_switched_off():
    d, seconds = timed(good=0, cost=0.003)
    assert d.counts["head"] < 0.15 * d.counts["nohead"]            # the first passes, then short tries further and further apart
    assert seconds < 400 * 0.020 * 1.05                            # at most 5 % slower than plain decoding


def test_a_good_head_stays_on():
    d, seconds = timed(good=3, cost=0.002)
    assert d.counts["nohead"] < 0.15 * d.counts["head"]
    assert seconds < 0.5 * 400 * 0.020


def test_a_head_that_costs_more_than_it_gives_is_switched_off():
    d, _ = timed(good=1, cost=0.012)       # 2 tokens in 28 + 36 ms against 2 in 40 ms
    assert d.counts["head"] < 0.15 * d.counts["nohead"]


def test_start_begins_a_new_text_and_keeps_the_timing():
    head = FakeHead(FRESH)
    out, _, _, d = run_head(head, 8)
    n = d.arms["head"].n
    d.start(PROMPT)
    assert d.hist == PROMPT and head.toks == PROMPT and head.seen == 0 and d.arms["head"].n == n > 0
    assert d.draft_k(3) == []              # no hidden states yet: the head is not asked


def test_copy_reads_into_itself():
    assert copy_from([1, 2, 3], 1, 5) == [2, 3, 2, 3, 2]


def test_without_a_head_it_is_lookup():
    out, _, st, d = run_head(None, 4, ANSWER)
    assert out == ANSWER and st["accepted"] > 0 and d.counts["head"] == 0


def test_one_known_token_is_enough_to_fill_the_rows():
    """the head's guesses are continued after a single token that occurred before: rows without a guess would be lost"""
    answer = [50, 51, 52, 53, 60, 61, 62, 52, 70, 71]
    head = FakeHead(answer, good=1)
    d = HeadDrafter(head, PROMPT, adaptive=False, keep=1)
    d.observe(0, [(i, t) for i, t in enumerate(PROMPT)])
    for t in answer[:7]:
        d.push(t)                               # .. 52 53 60 61 62; the head will guess 52
    head.seen = len(PROMPT) + 6
    assert d.draft_k(7) == [52, 53, 60, 61, 62, 52, 53]    # 52 occurred once: what followed it is copied, and read on into itself
    assert d.counts["extended"] == 1
    strict = HeadDrafter(FakeHead(answer, good=1), PROMPT, adaptive=False, keep=1, ext=4)
    strict.observe(0, [(i, t) for i, t in enumerate(PROMPT)])
    for t in answer[:7]:
        strict.push(t)
    strict.head.seen = len(PROMPT) + 6
    assert strict.draft_k(7) == [52]
    with pytest.raises(ValueError, match="ext"):
        HeadDrafter(None, PROMPT, ext=0)


def test_lookup_alone_still_needs_two_tokens():
    d = HeadDrafter(None, [1, 2, 3, 4, 9, 2])
    assert d.match() == (0, 0) and d.match(least=1) == (1, 2)
    assert d.draft_k(3) == []


class CostlyHead(FakeHead):
    """counts its steps and seconds as ngpu.head.Eagle3Head does"""
    steps, seconds = 0, 0.0

    def draft(self, n, stop=None):
        out, ps = super().draft(n, stop)
        self.steps += len(out)
        self.seconds += self.cost * len(out)
        return out, ps


@pytest.mark.parametrize("cost,most", [(0.0005, 3), (0.006, 2)])
def test_a_guess_must_pay_for_its_step(cost, most):
    """probabilities 0.9, 0.2, 0.9: after two guesses the product is 0.18. At 2 tokens in 30 to 46 ms a step of 0.5 ms pays from
    0.03 on, so the third guess is made; one of 6 ms pays from 0.26 on, so it is not"""
    answer, clock = list(range(1000, 1400)), Clock()
    head = CostlyHead(answer, 1, probs=(0.9, 0.2, 0.9) + (0.9,) * 5, cost=cost, clock=clock)
    eng, d = TimedEngine(answer, clock), HeadDrafter(head, PROMPT, clock=clock, adaptive=False)
    d.observe(0, [(i, t) for i, t in enumerate(PROMPT)])
    out = spec_generate_k(eng.step, eng.verify_k, eng.first, len(PROMPT), 400, lambda lg: lg, d, 8, hidden=lambda: eng.hidden)
    assert out == answer
    late = head.calls[len(head.calls) // 2:-2]
    assert set(late) == {most}
    off = HeadDrafter(CostlyHead(answer, 1, cost=0.006, clock=Clock()), PROMPT, pay=False)
    assert off._pays() == 0.0


def test_copying_goes_on_behind_a_replaced_token():
    """an edit: the answer repeats the prompt's text with one token replaced. The copy is wrong there; when the head's first guess
    is the token behind the replaced one, the rest is copied from there and the head makes no second guess"""
    old = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31]
    prompt = [1, 2, 3] + old
    answer = [20, 21, 22, 23, 77, 25, 26, 27, 28, 29, 30, 31]       # 24 became 77
    seq = prompt + answer

    class Head(FakeHead):
        def __init__(self):
            self.seq, self.good, self.probs, self.cost, self.clock, self.calls = seq, None, (0.9,) * 8, 0.0, None, []

    head = Head()
    d = HeadDrafter(head, prompt, adaptive=False)
    for t in answer[:3]:
        d.push(t)                                   # .. 20 21 22: three tokens that occurred before
    assert d.draft_k(7) == [23, 24, 25, 26, 27, 28, 29] and d.counts["lookup"] == 1
    d.push(23)
    d.push(77)                                      # the pass kept 23 and gave 77 instead of 24
    head.toks, head.seen = list(d.hist), len(d.hist) - 1
    assert d.draft_k(7) == [25, 26, 27, 28, 29, 30, 31]
    assert head.calls == [1] and d.counts["resumed"] == 1 and d.counts["head"] == 1
    for t in (25, 26, 27, 28, 29, 30, 31, 99):
        d.push(t)                                   # all seven were right: nothing to go on from
    assert d._behind() is None


def test_no_resuming_when_the_head_disagrees_or_the_guess_was_the_heads_own():
    prompt = [1, 2, 3, 20, 21, 22, 23, 24, 25, 26, 27, 28]
    answer = [20, 21, 22, 23, 77, 90, 91, 92, 93, 94, 95, 96]       # after 77 the text is new
    seq = prompt + answer

    class Head(FakeHead):
        def __init__(self):
            self.seq, self.good, self.probs, self.cost, self.clock, self.calls = seq, None, (0.9,) * 8, 0.0, None, []

    head = Head()
    d = HeadDrafter(head, prompt, adaptive=False)
    for t in answer[:3]:
        d.push(t)
    d.draft_k(7)
    d.push(23)
    d.push(77)
    head.toks, head.seen = list(d.hist), len(d.hist) - 1
    assert d._behind() == prompt.index(25)
    assert d.draft_k(7)[:3] == [90, 91, 92] and head.calls == [3] and d.counts["resumed"] == 0
    d.push(90)
    d.push(55)                                      # the head's own guess 91 was wrong: it was not copied from anywhere
    assert d._behind() is None


class WarmHead(FakeHead):
    warmed = 0

    def warm(self):
        self.warmed += 1


def test_feed_prompt_hands_the_states_over_pass_by_pass():
    from ngpu.draft import feed_prompt

    class Rows(HiddenEngine):
        feed_rows = True

        def feed(self, ids, on_rows=None):
            for t in range(0, len(ids), 3):
                on_rows(t, [(t + i, x) for i, x in enumerate(ids[t:t + 3])])
            return self.first

    head = WarmHead(FRESH)
    eng, d = Rows(FRESH), HeadDrafter(head, adaptive=False)
    assert feed_prompt(eng, d, PROMPT) == eng.first
    assert head.seen == len(PROMPT) and head.warmed == 2 and d.hist == PROMPT

    class Whole(HiddenEngine):                   # an engine that only has all states at the end
        def feed(self, ids):
            self.hidden = [(i, x) for i, x in enumerate(ids)]
            return self.first

    head = WarmHead(FRESH)
    eng, d = Whole(FRESH), HeadDrafter(head, adaptive=False)
    assert feed_prompt(eng, d, PROMPT) == eng.first
    assert head.seen == len(PROMPT) and head.warmed == 0 and d.hist == PROMPT
