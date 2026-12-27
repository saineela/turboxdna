"""Probes 3 and 4 (npu-kernels.md 3.2): our real one-token decode with its arithmetic removed or doubled.

  scripts\\py.cmd kernels\\probe_decode.py [--compile-only] [--variants base,nomath,mac2,tile2] [--steps 64]

Variants differ only inside the core function d_tile (one weight object: 64 rows x 256 int4):
  base    upstream's kernel, unchanged
  nomath  d_tile returns at once: every transfer and every other phase stays, no weight arithmetic -> transfer time
  mac2    the MAC loop runs twice (the sums are shifted back by one bit, so results stay bit-identical)
  tile2   the whole tile step runs twice, the first time into a dummy buffer (results bit-identical): the work of
          four rows, without their extra transfers and memory. mmul<2,8,8> always computes two rows
Each variant runs from its own patched copy of the pinned upstream sources in cache/probe_decode/ (git-ignored);
upstream/ is only read. The patched code is from phoenix-npu-llm, Apache-2.0 WITH LLVM-exception.

Before a run, the instruction stream of every position is checked (queue depth, tokens, buffer bounds) and must cause
exactly the same transfers as the unpatched design. Tokens are fixed, so all variants get the same input.
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

import probe_common as pc
from probe_common import ROOT, log

SRC = ROOT / "upstream" / "phoenix-npu-llm" / "src"
WORK = ROOT / "cache" / "probe_decode"
MODEL = str(ROOT / "models" / "llama-3.2-1b-instruct")
VARIANTS = ("base", "nomath", "mac2", "tile2")
TMAX = 4096

SEG_START = "// int8 and int4 weights (DEC_W4, the format per phase in st[S_FMT])."
SEG_END = "#else\n// int8 weights, one bf16 scale per row per 64 k"
HEAD = "void d_tile(bfloat16 *__restrict wv, bfloat16 *__restrict x, float *__restrict part, int32_t *st) {\n"
ONLY_W4 = "#if !GK_W4_ALL || GK_B != 1\n#error \"probe: one sequence, int4 only\"\n#endif\n"
LOOP = """        AIE_LOOP_NO_UNROLL
        for (int kb = 0; kb < 16; kb++) {
          mm.mac(aie::load_v<16>(pa), aie::unpack(aie::load_v<32>(pw).cast_to<int4>()));
          pa += 16;
          pw += 32;
        }
"""
TILE_END = "  st[S_K] += w4 ? 256 : 128;\n}\n"


def replace1(text, old, new):
    if text.count(old) != 1:
        raise RuntimeError(f"probe patch: expected exactly one match, found {text.count(old)}: {old[:70]!r}")
    return text.replace(old, new)


def patch(text, variant):
    """gen_kern.cc for a variant"""
    if variant == "base":
        return text
    a, b = text.index(SEG_START), text.index(SEG_END)
    seg = text[a:b]
    if variant == "nomath":
        seg = replace1(seg, HEAD, ONLY_W4 + HEAD + "  st[S_K] += 256; // probe: take the object, do nothing with it\n"
                                                   "  return;\n")
    elif variant == "mac2":
        seg = replace1(seg, HEAD, ONLY_W4 + HEAD)
        seg = replace1(seg, LOOP, "        AIE_LOOP_NO_UNROLL\n        for (int rep = 0; rep < 2; rep++) { // probe\n"
                                  "          pa = abuf;\n          pw = wb + nb * 512;\n" + LOOP + "        }\n")
        # sums_f32 gets 2 C: one more bit of shift gives the same integers (|C| <= 128 * 32640 * 8 < 2^25)
        text = replace1(text, "mm.template to_vector<int32_t>(0);", "mm.template to_vector<int32_t>(1); // probe")
        text = replace1(text, "mm.template to_vector<int32_t>(16);", "mm.template to_vector<int32_t>(17); // probe")
        a, b = text.index(SEG_START), text.index(SEG_END)
    elif variant == "tile2":
        seg = replace1(seg, HEAD, ONLY_W4 + "static __attribute__((noinline)) void d_tile_body(bfloat16 *__restrict wv, "
                       "bfloat16 *__restrict x, float *part, int32_t *st, float *out) {\n")
        seg = replace1(seg, "float *__restrict o = part + nb * 16;", "float *__restrict o = out + nb * 16;")
        seg = replace1(seg, TILE_END, "}\nalignas(64) float probe_dummy[64];\n" + HEAD +
                       "  d_tile_body(wv, x, part, st, probe_dummy);\n  d_tile_body(wv, x, part, st, part);\n"
                       "  st[S_K] += 256;\n}\n")
    else:
        raise ValueError(variant)
    return text[:a] + seg + text[b:]


def make_tree(variant):
    """the upstream sources with a patched kernel, in a folder of their own"""
    d = WORK / variant
    d.mkdir(parents=True, exist_ok=True)
    for f in sorted(SRC.iterdir()):
        if f.suffix in (".py", ".cc") and f.name != "gen_kern.cc":
            shutil.copyfile(f, d / f.name)
    text = (SRC / "gen_kern.cc").read_text(encoding="utf-8")
    (d / "gen_kern.cc").write_text(patch(text, variant), encoding="utf-8")
    return d


def compile_variant(variant, steps):
    """Build the design of a variant and check the stream of every position; returns (gen_engine, tune, info)"""
    os.environ["KMP_BLOCKTIME"] = "0"  # as upstream gen_run.py
    sys.path.insert(0, str(make_tree(variant)))
    import aie.utils as aie_utils
    import gen_design as gd
    import gen_engine as ge
    import gen_spec as gs
    from aie.utils import txn_trace
    from ml_dtypes import bfloat16

    # prefetch=0: otherwise the engine builds the next instruction stream between start() and wait(), inside the timing
    tune = gs.Tune.parse([], tmax=TMAX, w8=1, w4=1, prefetch=0)
    spec = gs.Spec(MODEL)
    PL = gs.Plan(spec, tune)
    if not PL.W4_ALL:
        pc.stop(2, "the plan is not all int4")
    ens = getattr(aie_utils, "ensure_current_device", None)
    if ens is not None:
        ens()
    n = dict(WA=PL.WAN, WB=PL.WBN, LM=PL.W_SIZE_LM, ACT=PL.ACTN, ST=PL.STN)
    d = gd.gen_token.specialize(**{k: np.ndarray[(v,), np.dtype[bfloat16]] for k, v in n.items()},
                                plan=gd.plan_json(MODEL, tune))
    kernel = pc.build(d)
    pc.enforce(pc.check_cores(kernel), f"{variant} cores")
    geo = ge.Engine.__new__(ge.Engine)  # only for sc_of, which reads these three
    geo.PL, geo.spec, geo.tmax = PL, spec, TMAX
    sizes = [2 * v for v in n.values()]
    WORK.mkdir(parents=True, exist_ok=True)
    worst, weight_words = 0, 0
    digest = {}
    for t in range(steps):
        w = kernel.instructions(**geo.sc_of(t))
        bad, info = pc.check_stream(w, sizes)
        pc.enforce(bad, f"{variant} position {t}")
        worst = max(worst, info["max_pending"])
        weight_words = sum(v for (arg, way), v in info["arg_words"].items() if arg < 3 and way == "MM2S")
        digest[str(t)] = hashlib.sha256("\n".join(map(str, txn_trace.trace(w))).encode()).hexdigest()
    ref = WORK / "events-base.json"
    if variant == "base":
        ref.write_text(json.dumps(digest))
    else:
        base = json.loads(ref.read_text()) if ref.exists() else {}
        diff = [t for t in digest if base.get(t) != digest[t]]
        pc.enforce([f"position {t}: transfers differ from the unpatched design (run base first)" for t in diff], variant)
    log(f"BUILT {variant}: {steps} streams checked, at most {worst} transfers pending per channel"
        + ("" if variant == "base" else ", transfers identical to the unpatched design"))
    return ge, tune, dict(weight_bytes=weight_words * 4, max_pending=worst)


class TimedRun:
    """pyxrt.run stand-in that records the time from start() to the end of wait()"""

    def __init__(self, run, label):
        self.run, self.label, self.times = run, label, []

    def set_arg(self, *a):
        self.run.set_arg(*a)

    def start(self):
        log(f"RUN: decode {self.label}, position {len(self.times)}")
        self.t0 = time.perf_counter()
        try:
            self.run.start()
        except Exception as e:
            pc.fault(e)

    def wait(self, ms):
        try:
            st = self.run.wait(min(ms, 10000))
        except Exception as e:
            pc.fault(e)
        self.times.append(time.perf_counter() - self.t0)
        return st


def child(variant, steps, compile_only):
    pc.memory_guard()
    if compile_only:
        compile_variant(variant, steps)
        pc.stop(0, f"compiled {variant}")
    mode = pc.require_default_mode()
    ge, tune, info = compile_variant(variant, steps)
    try:
        log(f"RUN: decode {variant}, the engine's two start-up runs: 'compiled + first token' below ends the first, "
            "'engine ready' the second")
        eng = ge.Engine(MODEL, tune, log)
        eng.run = run = TimedRun(eng.run, variant)
        ids = np.random.default_rng(1).integers(0, eng.spec.V, steps)
        whole, digests, top = [], [], []
        for t, tok in enumerate(ids):
            t0 = time.perf_counter()
            lg = eng.step(int(tok), t)
            whole.append(time.perf_counter() - t0)
            if not bool(np.isfinite(lg.numpy()).all()):
                pc.stop(1, f"WRONG DATA {variant}: non-finite logits at position {t}")
            digests.append(hashlib.sha256(lg.numpy().tobytes()).hexdigest())
            top.append(int(lg.argmax()))
    except ge.NPUFault as e:
        pc.stop(4, f"NPU FAULT: {e}. Stop here and report; do not retry.")
    except Exception as e:
        if "Kernel returned" in str(e):  # IRON's own error for the engine's first run
            pc.stop(4, f"NPU FAULT: {e}. Stop here and report; do not retry.")
        raise
    skip = min(8, steps // 4)  # warm-up
    npu, step = np.array(run.times[skip:]) * 1e3, np.array(whole[skip:]) * 1e3
    res = dict(variant=variant, npu_power_mode=mode, steps=steps, timed_steps=len(npu), npu_ms_median=round(float(np.median(npu)), 3),
               npu_ms_min=round(float(npu.min()), 3), npu_ms_max=round(float(npu.max()), 3),
               step_ms_median=round(float(np.median(step)), 3), weight_bytes=info["weight_bytes"],
               weight_gbs=round(info["weight_bytes"] / float(np.median(npu)) / 1e6, 2), top_tokens=top, logits_sha256=digests)
    if variant in ("mac2", "tile2"):  # these must not change a single bit
        ref = json.loads((ROOT / "results" / "probe-decode-base.json").read_text())
        res["identical_to_base"] = ref["logits_sha256"][:steps] == digests
    pc.write_result(f"probe-decode-{variant}.json", res)
    log(f"RESULT decode {variant}: NPU {res['npu_ms_median']} ms median ({res['npu_ms_min']} min) per token, step "
        f"{res['step_ms_median']} ms, weights at {res['weight_gbs']} GB/s"
        + (f", logits identical to base: {res['identical_to_base']}" if "identical_to_base" in res else ""))
    pc.stop(0 if res.get("identical_to_base", True) else 1, f"done {variant}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variants", default=",".join(VARIANTS), help="base must come first")
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--compile-only", action="store_true", help="build and check every variant; no NPU use")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        child(a.child, a.steps, a.compile_only)
    vs = a.variants.split(",")
    if set(vs) - set(VARIANTS) or vs[0] != "base" or not 8 <= a.steps <= 512:
        ap.error("--variants: base first, then any of nomath, mac2, tile2; --steps 8 to 512")
    for only in ([True] if a.compile_only else [True, False]):  # build and check all, then run
        for v in vs:
            rc = pc.supervise(__file__, ["--child", v, "--steps", str(a.steps)] + (["--compile-only"] if only else []),
                              600 if only else 300)
            if rc:
                log(f"stopped at {v}, exit {rc}")
                return rc
    return 0


if __name__ == "__main__":
    sys.exit(main())
