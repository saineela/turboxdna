"""Task 6's checks of a k-row engine, the same for the NPU (engine/krow_engine.py --check) and the emulated cores
(tests/test_verify_k.py). eng: step, step_verify_k, feed, reset as in engine/krow_host.RowEngine. Every check raises
AssertionError with the first difference; "identical" means every bit of every logit."""
import torch

from ngpu.draft import spec_generate_k


def same(got, want, what):
    if not torch.equal(got, want):
        cos = float(torch.nn.functional.cosine_similarity(got.double(), want.double(), dim=0))
        raise AssertionError(f"{what}: {int((got != want).sum())} of {len(want)} logits differ, cosine {cos:.6f}, best token "
                             f"{int(got.argmax())} instead of {int(want.argmax())}")


def rows_equal_steps(eng, ids, positions=65, guesses=None):
    """row i of a pass at t = the single step at t + i, for t = 0 .. positions - 1 and every guess count 1 .. 7 in turn. The cache
    behind t holds the entries of the real next tokens, so a mask that lets a row look ahead shows. Returns the single steps' logits"""
    n = positions + 7
    assert len(ids) >= n
    eng.reset()
    plain = [eng.step(ids[t], t) for t in range(n)]
    for t in range(positions):
        g = guesses or 1 + t % 7
        rows = eng.step_verify_k(ids[t], ids[t + 1:t + 1 + g], t)
        assert len(rows) == g + 1, f"{len(rows)} rows for {g} guesses"
        assert eng.hidden.shape[0] == g + 1
        for i, lg in enumerate(rows):
            same(lg, plain[t + i], f"position {t}, row {i} of {g + 1}")
    return plain


def wrong_guess(eng, ids, t, plain, wrong_at=1, more=6):
    """a pass at t whose row wrong_at is a wrong token; decoding then goes on at t + wrong_at as if nothing had happened.
    plain: logits of single steps over ids"""
    toks = list(ids[t:t + 8])
    toks[wrong_at] = (toks[wrong_at] + 1) % len(plain[0])
    eng.reset()
    eng.feed(ids[:t])
    rows = eng.step_verify_k(toks[0], toks[1:], t)
    for i in range(wrong_at):
        same(rows[i], plain[t + i], f"row {i} before the wrong guess")
    assert not torch.equal(rows[wrong_at], plain[t + wrong_at]), "the wrong guess changed nothing"
    for p in range(t + wrong_at, t + wrong_at + more):
        same(eng.step(ids[p], p), plain[p], f"single step at {p} after a wrong guess at {t + wrong_at}")


class Guesses:
    """a draft source that knows the answer and spoils it: in pass number n the guess n % 8 is wrong (7: all are right)"""

    def __init__(self, prompt, answer, vocab):
        self.all, self.at, self.vocab, self.n = [*prompt, *answer], len(prompt), vocab, 0

    def push(self, tok):
        self.at += 1

    def draft_k(self, n):
        d = self.all[self.at:self.at + n]
        i, self.n = self.n % 8, self.n + 1
        if i < len(d):
            d[i] = (d[i] + 1) % self.vocab
        return d


def speculative_equals_plain(eng, prompt, n):
    """greedy generation with 8-row passes over right and wrong guesses gives the tokens of plain decoding"""
    def pick(lg):
        assert torch.isfinite(lg).all(), "logits that are not finite"
        return int(lg.argmax())

    eng.reset()
    lg = eng.feed(prompt)
    plain, t = [pick(lg)], len(prompt)
    while len(plain) < n:
        plain.append(pick(eng.step(plain[-1], t)))
        t += 1
    eng.reset()
    stats = {}
    got = spec_generate_k(eng.step, eng.step_verify_k, eng.feed(prompt), len(prompt), n, pick,
                          Guesses(prompt, plain, len(lg)), 8, tmax=eng.L.tmax, stats=stats)
    assert got == plain, f"tokens differ: {got} instead of {plain}"
    return plain, stats
