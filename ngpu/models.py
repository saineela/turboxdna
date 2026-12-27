"""Which engine runs a model, decided from its config.json alone (no weights, no NPU, no compiler):

  python -m ngpu.models FOLDER [--tmax N]     prints the choice and why; exit code 2 if no engine takes the model

  krow   our k-row engine (engine/krow_engine.py), up to 8 token rows per pass
  rows2  upstream's engine (engine/gen_engine.py), up to 2 rows per pass: attention-only models
  plain  the same, 1 row per pass

Weights are int4, but int8 (rows2 or plain) for a model whose int4 weights would be under INT4_MIN_GB: results/int4-quality.md
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
HOST_GB, GUARD_GB = 1.8, 2.5            # Python and buffers; what the memory guard keeps free
INT4_MIN_GB = 0.5                       # between Qwen2.5-0.5B (0.30, int4 too far from float) and Llama 3.2 1B (0.64)
HEAD_MODEL = ("llama", 16, 128256)      # arch, layers and vocabulary the EAGLE-3 head on disk was made for


@dataclass(frozen=True)
class Choice:
    engine: str       # "krow" | "rows2" | "plain"
    k: int            # most rows per pass: 8, 2, 1
    why: tuple        # one reason per faster engine that was passed over
    packed_gb: float  # layers + LM head
    kv_gb: float
    need_gb: float    # free RAM at the start
    head: bool        # the EAGLE-3 head on disk belongs to this model
    weights: str = "int4"  # "int4" | "int8"


def _tune(engine, tmax, weights="int4"):
    """gen_spec.Tune's knobs for rows2 and plain; a Tune belongs to one Plan, which writes to it"""
    return dict(w4=int(weights == "int4"), w8=1, tmax=tmax, **(dict(batch=2, shared_kv=1) if engine == "rows2" else {}))


def _packed_gb(spec, PL):
    return (sum(PL.W_SIZE[kind] for kind in spec.kinds) + PL.W_SIZE_LM) * 2 / 1e9


def choose(model_dir, tmax=4096):
    """the fastest engine that is correct for the model. ValueError with the reason when none takes it"""
    if ENGINE not in sys.path:
        sys.path.insert(0, ENGINE)
    import gen_spec as gs
    import krow_accept

    path = os.path.join(str(model_dir), "config.json")
    if not os.path.isfile(path):
        raise ValueError(f"no model there: {path} does not exist")
    try:
        spec = gs.Spec(str(model_dir))
        PL = gs.Plan(spec, gs.Tune(**_tune("plain", tmax)))
    except ValueError as e:
        raise ValueError(f"{path}: {e}") from e
    except (AttributeError, KeyError, TypeError, ZeroDivisionError) as e:
        raise ValueError(f"{path} is incomplete or not a model's ({type(e).__name__}: {e})") from e
    engine, k, why, weights = "krow", 8, [], "int4"
    small = _packed_gb(spec, PL)
    if small < INT4_MIN_GB:
        weights = "int8"
        PL = gs.Plan(spec, gs.Tune(**_tune("plain", tmax, weights)))
    try:
        if weights == "int8":
            raise ValueError(f"int4 only, and int4 loses too much in a model this small ({small:.2f} GB, the limit is {INT4_MIN_GB} GB)")
        krow_accept.layout(PL)
    except ValueError as e:
        why.append(f"krow: {e}")
        engine, k = "rows2", 2
        try:
            gs.Plan(spec, gs.Tune(**_tune("rows2", tmax, weights)))
        except ValueError as e2:
            why.append(f"rows2: {e2}")
            engine, k = "plain", 1
    packed = _packed_gb(spec, PL)
    kv = PL.STS * 2 / 1e9
    return Choice(engine, k, tuple(why), packed, kv, packed + kv + HOST_GB + GUARD_GB,
                  engine == "krow" and (spec.arch, spec.NL, spec.V) == HEAD_MODEL, weights)


def model_path(name):
    """the folder of --model NAME_OR_FOLDER: models/<name>, or the folder itself"""
    p = os.path.join(ROOT, "models", name)
    return os.path.normpath(name) if os.path.isdir(name) and not os.path.isdir(p) else os.path.normpath(p)


def eos_ids(model_dir):
    """the end tokens of a model: config.json's and, if there is one, generation_config.json's"""
    eos = set()
    for name in ("config.json", "generation_config.json"):
        path = os.path.join(model_dir, name)
        if name == "generation_config.json" and not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            e = json.load(f).get("eos_token_id")
        eos |= set(e) if isinstance(e, list) else ({e} if e is not None else set())
    return eos


class Rows:
    """upstream's engine with the k-row engine's methods"""
    hidden = None   # no draft head on this path

    def __init__(self, eng, k):
        self.eng, self.k, self.tmax = eng, k, eng.tmax

    def reset(self):
        self.eng.reset()

    def feed(self, ids):
        return self.eng.feed(ids)

    def step(self, tok, t):
        return self.eng.step(tok, t)

    def step_verify_k(self, tok, drafts, t):
        """2 logits: after tok at position t and after the one guess at t + 1"""
        if self.k != 2 or len(drafts) != 1:
            raise ValueError(f"{len(drafts)} guesses for an engine with {self.k} rows per pass (2 rows take exactly one)")
        return self.eng.step_verify(tok, drafts[0], t)


def check_ram(choice, free):
    """MemoryError when less RAM is free than the choice needs"""
    if free < choice.need_gb:
        raise MemoryError(f"NOT STARTED, the NPU was not opened: {free:.2f} GB of RAM available, {choice.need_gb:.2f} GB needed. "
                          "Close programs and run again.")


def open_engine(model_dir, choice, tmax=4096, log=print):
    """the engine of a choice, on the NPU. The caller holds npu_lock"""
    if ENGINE not in sys.path:
        sys.path.insert(0, ENGINE)
    import gen_engine as ge
    check_ram(choice, ge.avail_gb())
    if choice.engine == "krow":
        import krow_engine
        return krow_engine.Engine(model_dir, sizes=(1, choice.k), tmax=tmax, log=log)
    import gen_spec as gs
    return Rows(ge.Engine(model_dir, gs.Tune(**_tune(choice.engine, tmax, choice.weights)), log), choice.k)


def describe(c):
    """the choice in lines of text"""
    lines = [f"engine {c.engine}, at most {c.k} rows per pass{', EAGLE-3 draft head' if c.head else ''}",
             f"{c.weights} weights {c.packed_gb:.2f} GB, KV cache {c.kv_gb:.2f} GB, free RAM needed at the start {c.need_gb:.1f} GB"]
    return "\n".join(lines + [f"not {w}" for w in c.why])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder")
    ap.add_argument("--tmax", type=int, default=4096, help="KV cache positions")
    args = ap.parse_args(argv)
    try:
        print(describe(choose(args.folder, args.tmax)))
    except ValueError as e:
        print(e)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
