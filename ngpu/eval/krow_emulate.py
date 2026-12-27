"""The k-row engine with the real model on the emulated cores (tests/aie_emu); no NPU use. Slow: about 15 s per pass.

  scripts\\py.cmd -m ngpu.eval.krow_emulate ref             writes tests/data/krow-smoke.npz, what krow_engine.py --smoke compares with
  scripts\\py.cmd -m ngpu.eval.krow_emulate tokens [N]      a saved chat prompt and N tokens of its saved answer (upstream's engine
                                                           on the NPU), 8 rows a pass: is every token the one our logits pick?
"""
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT / "tests")]
import krow_emu as emu  # noqa: E402
import krow_engine as ke  # noqa: E402


def engine(sizes):
    tmp = Path(tempfile.mkdtemp(prefix="krow-emu-"))

    class Npu(emu.EmuNpu):
        def __init__(self, L, _paths):
            super().__init__(L, {k: emu.lane_run(tmp, L, k) for k in sizes})
            self.device[:3] = self.host[:3]  # the weights once in RAM

        def run(self, *a):
            t0 = time.perf_counter()
            super().run(*a)
            return time.perf_counter() - t0

    return ke.Engine(sizes=sizes, npu=Npu)


def main():
    if sys.argv[1] == "ref":
        eng, ids = engine([8]), ke.prompt_ids(8)
        lgs = eng.step_verify_k(ids[0], ids[1:], 0)
        ke.SMOKE_REF.parent.mkdir(exist_ok=True)
        np.savez(ke.SMOKE_REF, ids=ids, hidden=eng.hidden.numpy().astype(np.float16), best=[int(lg.argmax()) for lg in lgs])
        print("wrote", ke.SMOKE_REF, ke.compare_smoke(eng.hidden, lgs) or "ok")
        return 0
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 40
    with open(ROOT / "results" / "bench-baseline-chat.json", encoding="utf-8") as f:
        d = json.load(f)
    prompt, answer = d["prompts"][0]["prompt_ids"], d["tokens"][0][:n]
    margins = d["prompts"][0]["margins"]
    eng, ids, picks = engine([8]), prompt + answer[:-1], []
    for t in range(0, len(ids), 8):
        picks += [int(lg.argmax()) for lg in eng.step_verify_k(ids[t], ids[t + 1:t + 8], t)]
        print(f"position {t}: pass {eng.passes[-1][3]:.1f} s", flush=True)
    got = picks[len(prompt) - 1:]
    bad = [(i, a, b, margins[i]) for i, (a, b) in enumerate(zip(answer, got)) if a != b]
    print(f"{len(answer) - len(bad)} of {len(answer)} tokens equal upstream's; others (index, upstream, ours, upstream's margin): {bad}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
