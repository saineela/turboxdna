"""Offline simulation of prompt-lookup drafting: how many tokens would one verify pass of k rows yield?

  scripts\\py.cmd -m ngpu.sim          all prompt sets from the saved reference answers, k = 2, 4, 8

A pass checks k rows: the token already known plus k - 1 guesses, copied from behind the latest earlier occurrence of
the history's last 4, 3 or 2 tokens (upstream's PromptLookup rule). It yields the guesses that match the reference
answer plus one token of the target's own, so at least 1. The first answer token comes from the prompt pass and is
not counted, as in ngpu.bench. Lookup only; the trained heads are in ngpu/eval (results/draft-eval.md).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(ROOT / "upstream" / "phoenix-npu-llm" / "src"))
from spec_draft import PromptLookup  # noqa: E402  (upstream, Apache-2.0 WITH LLVM-exception)


class LookupK(PromptLookup):
    def draft_k(self, n):
        """up to n guesses; the copy may read on into its own guesses"""
        h, L = self.hist, len(self.hist)
        for m in range(self.max_n, self.min_n - 1, -1):
            e = self.idx[m].get(tuple(h[L - m:])) if L > m else None
            if e is not None:
                out = []
                for i in range(e, e + n):
                    out.append(h[i] if i < L else out[i - L])
                return out
        return []


def passes(ref, prompt, k):
    """(tokens produced by verify passes, number of passes)"""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    look = LookupK(list(prompt) + list(ref[:1]))
    pos, n = 1, 0
    while pos < len(ref):
        guesses = look.draft_k(min(k - 1, len(ref) - pos - 1))
        took = 0
        while took < len(guesses) and guesses[took] == ref[pos + took]:
            took += 1
        look.extend(ref[pos:pos + took + 1])
        pos += took + 1
        n += 1
    return max(len(ref) - 1, 0), n


def accepted_per_pass(ref: list[int], prompt: list[int], k: int) -> float:
    tokens, n = passes(ref, prompt, k)
    return tokens / n if n else 1.0


def main():
    print("| set | k = 2 | k = 4 | k = 8 |\n|---|---|---|---|")
    for name in ("chat", "edit", "repeat"):
        run = json.loads((ROOT / "results" / f"bench-baseline-{name}.json").read_text(encoding="utf-8"))
        cells = []
        for k in (2, 4, 8):
            t = [passes(ref, p["prompt_ids"], k) for ref, p in zip(run["tokens"], run["prompts"])]
            cells.append(f"{sum(a for a, _ in t) / sum(b for _, b in t):.2f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
