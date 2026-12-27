"""Speed benchmark on fixed prompt sets. Run it in the NPU environment: scripts\\py.cmd -m ngpu.bench ...

  python -m ngpu.bench --engine baseline|ours --set chat|edit|repeat [--spec] [--tune knob=value]
  python -m ngpu.bench --engine ours --verify-k 1|2|4|8 [--drafter lookup|eagle3] --set ...
  python -m ngpu.bench --model NAME_OR_FOLDER [--plain] [--drafter lookup|eagle3] --set ...
--model: any model folder (a name means models/<name>) on the fastest engine that is correct for it (python -m ngpu.models FOLDER
shows which), speculative where it can be, or --plain. Writes results/bench-<folder name>-<set>-ours-k<k>[-eagle3].json.
--verify-k: the k-row engine (engine/krow_engine.py); 1 is plain decoding, else up to k - 1 guesses per pass. Its
reference for ngpu.check --ref is its own k = 1 run.
--drafter: where the guesses come from. lookup (default): prompt lookup alone. eagle3: prompt lookup where 3 or more tokens match,
else the EAGLE-3 draft head on the CPU (ngpu/head.py; needs cache/head-eagle3/map.safetensors from ngpu.head_fit), switched off by
itself while it does not pay (ngpu/draft.py). The tokens are the same with either.
Writes results/bench-<engine>-<set>[-spec][-k<k>][-eagle3][-tune-<knobs>].json; only a run without --spec and --tune writes the
reference file bench-baseline-<set>.json. New tokens per prompt are set per prompt set in ngpu/prompts.json.

tok_s is decode speed: tokens produced by decode runs / their seconds, over all prompts of the set. The first token of
an answer comes out of the prompt pass, so it is in prompt_tok_s's time and is not counted in tok_s. With --drafter eagle3 the
draft head reads the prompt during the prompt's passes (on the CPU, while the NPU runs), which is prompt time too.
Greedy, no repetition penalty, stops at an end-of-turn token. Every prompt is run twice:
  1. the timed pass, with nothing else of ours running: all speeds come from it;
  2. the power pass, the same generations with the upstream hw_sampler.py running (it costs CPU time and slows the
     decode, so it is kept out of pass 1). apu_watts is the mean APU power (AMD ADL) during its decode windows; it
     includes the sampler's own draw. It also checks that the tokens repeat and, in plain mode, records the top-1 minus
     top-2 logit of every token.
cpu_busy_pct is the whole machine's CPU load over the timed pass (our process plus everything else running).
The NPU power mode is not touched.
Exit codes: 2 engine not built, 3 free RAM below 2.5 GB, 4 an NPU run did not complete (do not retry).
"""
import argparse
import csv
import ctypes
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import asdict

from ngpu import models

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE_DIRS = {"baseline": os.path.join(ROOT, "upstream", "phoenix-npu-llm", "src"),
               "ours": os.path.join(ROOT, "engine")}
SAMPLER = os.path.join(ENGINE_DIRS["baseline"], "hw_sampler.py")
MODEL = os.path.join(ROOT, "models", "llama-3.2-1b-instruct")
# the chat template puts today's date into the system prompt unless told otherwise: fixed, so token ids do not change
DATE_STRING = "26 Jul 2024"
MIN_FREE_GB = 2.5
XRT_SMI = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "AMD", "xrt-smi.exe")


def tok_per_s(n_tokens: int, seconds: float) -> float:
    if seconds <= 0:
        raise ValueError(f"seconds must be positive, got {seconds}")
    return n_tokens / seconds


def log(*a):
    print(*a, flush=True)


def load_set(name):
    """(prompts, new tokens per prompt) of a prompt set"""
    with open(os.path.join(ROOT, "ngpu", "prompts.json"), encoding="utf-8") as f:
        pset = json.load(f)
    return pset["sets"][name], pset["max_new_tokens"][name]


def result_name(engine, set_name, spec, tune, k=0, drafter="lookup", model=None):
    """file name of a result; `tune` is the user's --tune list"""
    knobs = "-tune-" + re.sub(r"[^A-Za-z0-9=.,_-]", "-", "_".join(tune)) if tune else ""
    head = f"-{drafter}" if drafter != "lookup" else ""
    if model:
        return f"bench-{model}-{set_name}-{engine}-k{k}{head}.json"
    return f"bench-{engine}-{set_name}{'-spec' if spec else ''}{f'-k{k}' if k else ''}{head}{knobs}.json"


def parse_power_mode(text):
    m = re.search(r"Power Mode\s*:\s*(\S+)", text)
    return m.group(1) if m else None


def npu_power_mode():
    """the NPU's current power mode, by xrt-smi examine (a query; nothing is changed), None if it cannot be read"""
    try:
        r = subprocess.run([XRT_SMI, "examine", "-r", "platform"], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_power_mode(r.stdout)


def cpu_times():
    """(idle, total) processor time of the whole machine since boot"""
    idle, kernel, user = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint64()  # FILETIMEs; kernel includes idle
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))
    return idle.value, kernel.value + user.value


class PowerSampler:
    """upstream hw_sampler.py as a child process; we only read its CSV"""

    def __init__(self, interval=0.5):
        self.interval = interval
        self.dir = tempfile.mkdtemp(prefix="ngpu-power-")
        self.csv, self.stopf, self.hotf = (os.path.join(self.dir, n) for n in ("hw.csv", "stop", "hot"))
        self.proc = subprocess.Popen([sys.executable, "-B", SAMPLER, "--out", self.csv, "--stop-file", self.stopf,
                                      "--hot-file", self.hotf, "--interval", str(interval), "--max-seconds", "900"],
                                     stdout=subprocess.DEVNULL)

    def wait_ready(self):
        """wait until the sampler writes rows. Separate from the start so that the caller holds the object (and the
        memory guard can kill the process) while it is still starting"""
        t0 = time.time()
        while time.time() - t0 < 15 and self.proc.poll() is None:
            if os.path.exists(self.csv) and os.path.getsize(self.csv) > 0:
                return
            time.sleep(0.1)
        log("WARNING: the power sampler did not start; apu_watts will be null")

    def kill(self):
        """end the sampler at once, discarding its rows"""
        self.proc.kill()
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            log(f"WARNING: the power sampler (process {self.proc.pid}) did not end")
        shutil.rmtree(self.dir, ignore_errors=True)

    def stop(self):
        """end the sampler and return its rows"""
        with open(self.stopf, "w"):
            pass
        try:
            self.proc.wait(10)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        try:
            with open(self.csv, encoding="utf-8") as f:
                return list(csv.DictReader(f))
        except OSError:
            return []
        finally:
            shutil.rmtree(self.dir, ignore_errors=True)


def mean_in_windows(rows, column, windows, interval):
    """mean of the samples whose whole sampling interval lies inside a decode window: (mean or None, samples)"""
    v = [float(r[column]) for r in rows if r.get(column) not in (None, "")
         and any(a + interval <= float(r["t"]) <= b for a, b in windows)]
    return (round(sum(v) / len(v), 2) if v else None), len(v)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", choices=sorted(ENGINE_DIRS), help="required without --model")
    ap.add_argument("--set", required=True, choices=["chat", "edit", "repeat"], dest="set_name")
    ap.add_argument("--spec", action="store_true", help="prompt-lookup drafts with 2-token verify steps")
    ap.add_argument("--tune", action="append", default=[], help="knob=value passed to the engine")
    ap.add_argument("--spec-ngram", default="2:4", help="MIN:MAX suffix lengths of the drafter")
    ap.add_argument("--verify-k", type=int, default=0, choices=[1, 2, 4, 8], help="the k-row engine, at most k rows per pass")
    ap.add_argument("--drafter", default="lookup", choices=["lookup", "eagle3"], help="with --verify-k 2, 4 or 8")
    ap.add_argument("--head-threads", type=int, default=3, help="CPU threads of the draft head, 1 to 4")
    ap.add_argument("--head-always", action="store_true", help="the head drafts even while it does not pay")
    ap.add_argument("--model", help="model folder, or its name under models/; goes with --engine ours")
    ap.add_argument("--plain", action="store_true", help="with --model: no guesses, one row per pass")
    args = ap.parse_args(argv)
    if not args.model and (args.plain or not args.engine):
        ap.error("--plain goes with --model" if args.plain else "--engine or --model is required")
    choice, model_dir = None, MODEL
    if args.model:
        if args.engine == "baseline" or args.verify_k or args.spec or args.tune:
            ap.error("--model goes with --engine ours, without --verify-k, --spec and --tune")
        args.engine, model_dir = "ours", models.model_path(args.model)
        try:
            choice = models.choose(model_dir)
        except ValueError as e:
            log(str(e))
            return 2
        if args.drafter == "eagle3" and (args.plain or not choice.head):
            ap.error("--drafter eagle3 " + ("does not go with --plain" if args.plain else "needs a model that the draft head was made for"))
        args.verify_k = 1 if args.plain else choice.k
    if args.verify_k and (args.engine != "ours" or args.spec or args.tune):
        ap.error("--verify-k goes with --engine ours, without --spec and --tune")
    if args.drafter != "lookup" and args.verify_k < 2:
        ap.error("--drafter eagle3 goes with --verify-k 2, 4 or 8")
    if not 1 <= args.head_threads <= 4:
        ap.error("--head-threads from 1 to 4")

    src = ENGINE_DIRS[args.engine]
    if not os.path.exists(os.path.join(src, "gen_engine.py")):
        log(f"engine '{args.engine}' is not built: {os.path.join(src, 'gen_engine.py')} does not exist")
        return 2
    if "PHOENIX_NPU_LLM_HOME" not in os.environ:
        log("the NPU environment is not loaded: run this through scripts\\py.cmd -m ngpu.bench ...")
        return 2
    if args.engine == "ours":
        from ngpu import npu_lock
        try:
            npu_lock.acquire()
        except npu_lock.NPUBusy as e:
            log(str(e))
            return 2
    prompts, max_new = load_set(args.set_name)

    os.environ["KMP_BLOCKTIME"] = "0"  # as upstream gen_run.py; read when torch is loaded
    sys.path.insert(0, src)
    import gen_engine as ge
    import gen_spec as gs
    import spec_draft as sd

    sampler = [None]
    lowest = [ge.avail_gb()]

    def abort(code, msg):
        log(msg)
        if sampler[0]:
            sampler[0].kill()
        sys.stdout.flush()
        os._exit(code)  # tearing down XRT objects after a fault can hang

    def guard():
        while True:
            a = ge.avail_gb()
            lowest[0] = min(lowest[0], a)
            if a < MIN_FREE_GB:
                abort(3, f"MEMORY GUARD: available {a:.2f} GB < {MIN_FREE_GB} GB -> stopping")
            time.sleep(0.25)

    threading.Thread(target=guard, daemon=True).start()
    import torch
    from transformers import AutoTokenizer

    try:
        tune_items = (["batch=2", "shared_kv=1"] if args.spec else []) + args.tune
        tune = gs.Tune.parse(tune_items, tmax=4096, w8=1, w4=1)
        log(f"bench engine={args.engine} set={args.set_name} spec={args.spec} tune={tune_items}; "
            f"available memory {ge.avail_gb():.2f} GB")
        tok = AutoTokenizer.from_pretrained(model_dir)
        template = dict(enable_thinking=False) if choice else {}  # Qwen3 answers directly; other templates ignore it
        ids = [tok.apply_chat_template([{"role": "user", "content": p["text"]}], add_generation_prompt=True,
                                       date_string=DATE_STRING, tokenize=True, return_dict=True, **template)["input_ids"]
               for p in prompts]
        eos = models.eos_ids(model_dir)
        power_mode = npu_power_mode()
        log(f"NPU power mode: {power_mode}")
        if args.verify_k:
            from ngpu.draft import LookupK, feed_prompt, spec_generate_k
        if choice:
            log(f"model {model_dir}: {models.describe(choice)}")
            try:
                eng = models.open_engine(model_dir, choice, log=log)
            except MemoryError as e:
                log(str(e))
                return 3
        elif args.verify_k:
            import krow_engine
            eng = krow_engine.Engine(MODEL, sizes=sorted({1, args.verify_k}), log=log)
        else:
            eng = ge.Engine(MODEL, tune, log)
        mn, mx = (int(x) for x in args.spec_ngram.split(":"))
        speculate = args.spec or args.verify_k > 1
        settings = {}

        def pick(lg):
            if not torch.isfinite(lg).all():
                raise RuntimeError("non-finite logits from the NPU")
            return int(lg.argmax())

        if args.verify_k:
            import host_work
            pick = host_work.pick_from_env()  # noqa: F811
            settings = dict(rows=getattr(eng, "rows", args.verify_k), threads=torch.get_num_threads(),
                            **{v: os.environ.get(v) for v in ("NPU_WAIT", "NPU_STREAMS", "NPU_PICK", "NPU_HOST_THREADS")})
            log(f"host settings (None: the default): {settings}")
        drafter = None
        if args.drafter == "eagle3":
            from ngpu.draft import HeadDrafter
            from ngpu.head import Eagle3Head
            head = Eagle3Head(threads=args.head_threads, log=log)
            drafter = HeadDrafter(head, adaptive=not args.head_always)
            settings.update(drafter=args.drafter, head_threads=args.head_threads, head_kernel=head.k.kind, head_screen=head.screen,
                            head_always=args.head_always)
            log(f"draft head: EAGLE-3, kernel {head.k.kind}, {args.head_threads} threads")

        def generate(prompt_ids, n, spec, margins=None):
            """returns (new tokens, prompt seconds, decode seconds, decode wall window, speculation counters)"""
            eng.reset()
            p0 = time.perf_counter()
            if spec and drafter is not None:
                # the head's cache rows of the prompt are made while the prompt's passes run: prompt time, as the passes
                c0, s0 = dict(drafter.counts), head.seconds
                lg = feed_prompt(eng, drafter, prompt_ids)
            else:
                lg = eng.feed(prompt_ids)
            p1 = time.perf_counter()
            stats = {}
            w0, t0 = time.time(), time.perf_counter()
            if spec and drafter is not None:
                new = spec_generate_k(eng.step, eng.step_verify_k, lg, len(prompt_ids), n, pick, drafter, args.verify_k, eos=eos,
                                      tmax=eng.tmax, stats=stats, hidden=lambda: eng.hidden)
                stats["drafter"] = dict({key: v - c0[key] for key, v in drafter.counts.items()}, head_s=round(head.seconds - s0, 4))
            elif spec and args.verify_k:
                new = spec_generate_k(eng.step, eng.step_verify_k, lg, len(prompt_ids), n, pick, LookupK(prompt_ids, mx, mn),
                                      args.verify_k, eos=eos, tmax=eng.tmax, stats=stats)
            elif spec:
                new = sd.spec_generate(eng.step, eng.step_verify, lg, len(prompt_ids), n, pick,
                                       sd.PromptLookup(prompt_ids, mx, mn), eos=eos, tmax=eng.tmax, stats=stats)
            else:
                new, t = [], len(prompt_ids)
                while True:
                    x = pick(lg)
                    if margins is not None:
                        top = torch.topk(lg.float(), 2).values
                        margins.append(round(float(top[0] - top[1]), 4))
                    new.append(x)
                    if x in eos or len(new) >= n:
                        break
                    lg = eng.step(x, t)
                    t += 1
            t1, w1 = time.perf_counter(), time.time()
            return new, p1 - p0, t1 - t0, (w0, w1), stats

        longest = max(ids, key=len)
        generate(longest, 8, False)  # warm-up: compile / load every program before anything is timed
        if speculate:
            generate(longest, 8, True)

        out, tokens = [], []
        idle0, total0 = cpu_times()
        for p, pid in zip(prompts, ids):  # timed pass
            new, ps, ds, _, st = generate(pid, max_new, speculate)
            n_dec = len(new) - 1
            r = dict(id=p["id"], prompt_tokens=len(pid), new_tokens=len(new), prompt_s=round(ps, 4),
                     decode_s=round(ds, 4), tok_s=round(tok_per_s(n_dec, ds), 2) if n_dec else None,
                     prompt_ids=pid, text=tok.decode(new, skip_special_tokens=True))
            if speculate:
                r.update(steps=st["steps"], verifies=st["verifies"], accepted=st["accepted"])
                if "drafter" in st:
                    r["drafter"] = st["drafter"]
            out.append(r)
            tokens.append(new)
            log(f"  {p['id']}: prompt {len(pid)} tokens in {ps:.2f} s, {len(new)} new, {r['tok_s']} tok/s"
                + (f", {st['accepted']}/{st['verifies']} drafts kept" if speculate else "")
                + (f", head {st['drafter']['head']} drafts in {st['drafter']['head_s']:.2f} s" if "drafter" in st else ""))
        idle1, total1 = cpu_times()
        busy = round(100 * (1 - (idle1 - idle0) / max(1, total1 - total0)), 1)

        sampler[0] = PowerSampler()
        sampler[0].wait_ready()
        windows = []
        for r, pid, new in zip(out, ids, tokens):  # power pass
            if os.path.exists(sampler[0].hotf):
                abort(1, "temperature limit reached (hw_sampler hot file): stopping")
            m = None if speculate else []
            again, _, _, win, _ = generate(pid, max_new, speculate, margins=m)
            windows.append(win)
            if m is not None:
                r["margins"] = m
            r["repeatable"] = again == new
            if again != new:
                log(f"WARNING: {r['id']}: the second run gave different tokens")
        rows = sampler[0].stop()
        interval, sampler[0] = sampler[0].interval, None
        watts, n_watts = mean_in_windows(rows, "adl_asic_power", windows, interval)
        rapl, _ = mean_in_windows(rows, "rapl_pkg_W", windows, interval)

        dec_tokens = sum(len(t) - 1 for t in tokens)
        dec_s = sum(r["decode_s"] for r in out)
        res = dict(engine=args.engine, set=args.set_name, spec=args.spec, verify_k=args.verify_k, tune=tune_items, host=settings,
                   spec_ngram=args.spec_ngram if speculate else None, date=time.strftime("%Y-%m-%d %H:%M:%S"),
                   max_new_tokens=max_new, npu_power_mode=power_mode, tok_s=round(tok_per_s(dec_tokens, dec_s), 2),
                   prompt_tok_s=round(tok_per_s(sum(map(len, ids)), sum(r["prompt_s"] for r in out)), 1),
                   apu_watts=watts, apu_watts_samples=n_watts, rapl_pkg_watts=rapl,
                   cpu_busy_pct=busy, repeatable=all(r["repeatable"] for r in out),
                   decode_tokens=dec_tokens, decode_s=round(dec_s, 3), n_tokens=sum(map(len, tokens)),
                   min_available_gb=round(lowest[0], 2), tokens=tokens, prompts=out)
        if choice:
            res.update(model=os.path.basename(model_dir), choice=asdict(choice))
        path = os.path.join(ROOT, "results", result_name(args.engine, args.set_name, args.spec, args.tune, args.verify_k,
                                                           args.drafter, os.path.basename(model_dir) if choice else None))
        with open(path, "w", encoding="utf-8") as f:
            json.dump(res, f, indent=1, ensure_ascii=False)
        if drafter is not None:
            res["drafter"] = {key: sum(r["drafter"][key] for r in out) for key in out[0]["drafter"]}
            res["drafter"]["head_s"] = round(res["drafter"]["head_s"], 3)
        log(f"RESULT {os.path.basename(model_dir) + ' ' if choice else ''}{args.engine} {args.set_name}{' spec' if args.spec else ''}{f' k={args.verify_k}' if args.verify_k else ''}"
            f"{' ' + args.drafter if drafter is not None else ''}: {res['tok_s']} tok/s decode "
            f"({dec_tokens} tokens in {dec_s:.2f} s), prompt {res['prompt_tok_s']} tok/s, APU {watts} W "
            f"({n_watts} samples), CPU busy {busy} %, lowest free memory {res['min_available_gb']} GB -> {os.path.relpath(path, ROOT)}")
        return 0
    except ge.NPUFault as e:
        abort(4, f"NPU FAULT: {e}")
    finally:
        if sampler[0]:
            sampler[0].stop()


if __name__ == "__main__":
    sys.exit(main())
