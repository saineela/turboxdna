"""K-token drafter and accept loop: greedy generation where one verify pass checks several guessed tokens.

A draft source is any object with
    draft_k(n) -> up to n guesses for the tokens after the history ([] when it has none)
    push(tok)     one more accepted token of the history
    observe(t, rows)   only if the loop is given `hidden`: the final hidden states of positions t, t + 1, .. (accepted tokens only)
LookupK (prompt lookup) is one; the history it is built with is the prompt. HeadDrafter adds a trained draft head (ngpu/head.py).
"""
import time

from ngpu.sim import LookupK  # noqa: F401  (re-exported: the lookup the simulation measured)


def spec_generate_k(step, verify_k, lg, t, n, pick, lookup, k, eos=(), tmax=None, stats=None, hidden=None, on_token=None):
    """The same tokens as the plain loop (pick(lg), then step(tok, t)), as long as each row of verify_k gives the logits
    that step would.
      step(tok, t) -> logits after tok at position t
      verify_k(tok, drafts, t) -> len(drafts) + 1 logits, after tok at t and after drafts[i] at t + 1 + i
      lg: the logits that pick the token at position t; lookup: a draft source holding positions 0 .. t - 1
      pick: must be deterministic (greedy)
      k: most rows in one pass, so at most k - 1 guesses; 1 is plain decoding
    Returns at most n new tokens; the last one may be an end token, which is not fed. No verify pass reaches position
    tmax. stats (a dict) counts steps, verifies and accepted guesses.
      hidden: None, or a function giving the final hidden states of the rows of the last step or verify_k call ([rows, width]);
      the rows of the fed token and of the accepted guesses then go to lookup.observe. Rows of rejected guesses never do."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    st = stats if stats is not None else {}
    for key in ("steps", "verifies", "accepted"):
        st.setdefault(key, 0)
    out = []
    if n < 1:
        return out
    tok = pick(lg)
    while True:
        out.append(tok)
        if on_token is not None:
            on_token(out)
        if tok in eos or len(out) >= n:
            return out
        lookup.push(tok)
        # a pass with m guesses gives up to m + 1 tokens and writes positions t .. t + m
        room = min(k - 1, n - len(out) - 1)
        if tmax is not None:
            room = min(room, tmax - t - 1)
        drafts = list(lookup.draft_k(room))[:room] if room > 0 else []
        if not drafts:
            tok = pick(step(tok, t))
            st["steps"] += 1
            if hidden is not None:
                lookup.observe(t, hidden()[:1])
            t += 1
            continue
        rows = verify_k(tok, drafts, t)
        if len(rows) != len(drafts) + 1:
            raise ValueError(f"verify_k returned {len(rows)} rows for {len(drafts)} guesses")
        st["verifies"] += 1
        tok, used = pick(rows[0]), 0
        # a guess is kept when it is the token picked from the row before it
        while used < len(drafts) and tok == drafts[used]:
            st["accepted"] += 1
            out.append(tok)
            if on_token is not None:
                on_token(out)
            if tok in eos or len(out) >= n:
                return out
            lookup.push(tok)
            used += 1
            tok = pick(rows[used])
        if hidden is not None:
            lookup.observe(t, hidden()[:used + 1])
        t += used + 1  # later slots hold rejected guesses; the next pass overwrites them


def copy_from(seq, at, n):
    """n tokens from seq[at] on; past the end it reads on into its own output"""
    out = []
    for i in range(at, at + n):
        out.append(seq[i] if i < len(seq) else out[i - len(seq)])
    return out


class _Arm:
    """tokens and seconds per pass of one way of drafting: plain mean of the first passes, then a moving one"""

    def __init__(self, memory):
        self.n, self.tok, self.sec, self.memory = 0, 0.0, 0.0, memory

    def add(self, tokens, seconds):
        self.n += 1
        a = max(1.0 / self.n, 1.0 / self.memory)
        self.tok += a * (tokens - self.tok)
        self.sec += a * (seconds - self.sec)

    def rate(self):
        return self.tok / self.sec if self.sec > 0 else 0.0


class HeadDrafter(LookupK):
    """Prompt lookup first, a draft head where lookup has little to offer.

      least or more tokens of the history's end occurred before: copy what followed (the head is not run)
      else, if the head is in use: `keep` guesses of the head at most. It stops earlier once the product of its probabilities
        is below c_min. If its guesses plus the history end in `ext` or more tokens that occurred before, copying continues them.
        A first guess with probability below p_min is not sent at all.
      else: today's lookup rule (2 or more tokens).

    adaptive: the head must earn its time. Passes with the head are timed (tokens and seconds, moving means over `memory` passes),
    and so are plain passes (one token each). The head is switched off when, after `warm` passes, its tokens per second fall below
    `slack` x those of plain passes. It is then tried again for `burst` passes after `probe` occasions, and after twice as many each
    time it fails again (512 at most); a new text tries at once. A plain pass is made on purpose only if none has been timed yet,
    and again after `refresh` occasions. The timing lives as long as the object, start() begins a new text.
    head: reset(prompt), push(tok), observe(t, rows), ready(), draft(n, stop) -> (tokens, probabilities); None: lookup only."""

    def __init__(self, head, prompt=(), least=3, keep=3, ext=4, c_min=0.0, p_min=0.0, adaptive=True, probe=32, warm=8, burst=4,
                 slack=0.95, memory=32, refresh=256, max_n=8, clock=time.perf_counter):
        self.head, self.least, self.keep, self.ext, self.c_min, self.p_min = head, least, keep, ext, c_min, p_min
        self.adaptive, self.probe, self.warm, self.burst, self.slack = adaptive, probe, warm, burst, slack
        self.memory, self.refresh, self.clock = memory, refresh, clock
        self.arms = {"head": _Arm(memory), "plain": _Arm(8)}
        self.turn = self.plain_at = self.retry = 0
        self.on, self.gap, self.need = True, probe, warm
        self.counts = dict(lookup=0, head=0, nohead=0, head_steps=0, head_unsent=0, extended=0)
        super().__init__((), max_n, 2)
        self.start(prompt)

    def start(self, prompt):
        """a new text"""
        head, self.head = self.head, None   # reset() pushes the prompt; the head gets it as a whole
        self.reset(prompt)
        self.head = head
        self._open = None      # (kind, start time, history length) of the pass being timed
        if not self.on:
            self.retry, self.gap = self.turn, self.probe
        if head is not None:
            head.reset(prompt)

    def push(self, tok):
        super().push(tok)
        if self.head is not None:
            self.head.push(tok)

    def observe(self, t, rows):
        if self.head is not None:
            self.head.observe(t, rows)

    def match(self, tail=()):
        """the longest end of history + tail (max_n .. 2 tokens) that occurred in the history before: (its length, the index
        in history + tail of the token that followed its latest occurrence); (0, 0) if none"""
        h = self.hist
        L = len(h) + len(tail)
        end = (h[-self.max_n:] + list(tail))[-self.max_n:] if tail else h[-self.max_n:]
        for m in range(min(self.max_n, L - 1), 1, -1):
            e = self.idx[m].get(tuple(end[len(end) - m:]))
            if e is not None:
                return m, e
        return 0, 0

    def _use_head(self):
        """True: the head drafts; False: today's lookup rule; None: a plain pass, to time it"""
        if self.head is None or not self.head.ready():
            return False
        if not self.adaptive:
            return True
        self.turn += 1
        h, o = self.arms["head"], self.arms["plain"]
        if o.n < 2 or self.turn - self.plain_at > self.refresh:
            self.plain_at = self.turn
            return None
        if self.on:
            if h.n >= self.need and h.rate() < self.slack * o.rate():
                self.on, self.retry = False, self.turn + self.gap
                self.gap = min(2 * self.gap, 512)
            elif h.n >= self.memory:
                self.gap = self.probe
        elif self.turn >= self.retry:
            self.on, self.need = True, self.burst
            self.arms["head"] = _Arm(self.memory)
        return self.on

    def _stop(self, i, ps):
        c = 1.0
        for p in ps:
            c *= p
        return c < self.c_min

    def draft_k(self, n):
        now = self.clock()
        if self._open is not None:
            kind, t0, length = self._open
            if kind in self.arms:
                self.arms[kind].add(len(self.hist) - length, now - t0)
        m, at = self.match()
        use = None
        if n < 1:
            kind, d = "none", []
        elif m >= self.least:
            kind, d = "lookup", copy_from(self.hist, at, n)
        else:
            use = self._use_head()
            if use:
                kind = "head"
                d, ps = self.head.draft(min(self.keep, n), self._stop)
                d = list(d)
                self.counts["head_steps"] += len(d)
                if ps and ps[0] < self.p_min:
                    d = []
                    self.counts["head_unsent"] += 1
                elif d and len(d) < n:
                    m2, at2 = self.match(d)
                    if m2 >= self.ext:
                        d += copy_from(self.hist + d, at2, n - len(d))
                        self.counts["extended"] += 1
            else:
                kind, d = "nohead", (copy_from(self.hist, at, n) if m >= 2 and use is not None else [])
        if kind in self.counts:
            self.counts[kind] += 1
        # a pass without guesses is a plain pass, whatever led to it; with the head's time in it, it counts for the head
        self._open = ("plain" if not d and kind != "head" else kind, now, len(self.hist))
        return d
