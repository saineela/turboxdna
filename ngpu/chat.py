"""Chat with Llama 3.2 1B, or with --model another model, on the NPU: greedy, speculative decoding on. Run it in the NPU environment:

  scripts\\py.cmd -m ngpu.chat [--max-new N] [--head-threads 1..4] [--model NAME_OR_FOLDER]

The engine is the one measured in results/v1.md (ngpu.bench --engine ours --verify-k 8 --drafter eagle3).
--model: a folder, or a name under models/, on the fastest engine that is correct for it (python -m ngpu.models FOLDER shows which).
/reset starts a new conversation; /exit, Ctrl+Z then Enter, or Ctrl+C end the chat. An answer appears when it is complete.
Exit codes: 0 done, 1 wrong data or a failed static check, 2 setup or the NPU in use, 3 free RAM below 5 GB at the start or 2.5 GB while running,
4 opening the NPU failed or a run did not complete: stop and report, do not retry. Nothing else may use the NPU.
"""
import argparse
import os
import sys

from ngpu import models, npu_lock
from ngpu.draft import HeadDrafter, LookupK, feed_prompt, spec_generate_k

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "engine")
MODEL = os.path.join(ROOT, "models", "llama-3.2-1b-instruct")
START_FREE_GB = 5.0  # krow_engine.START_FREE_GB; here so that it is checked before torch is loaded
K = 8
for _p in (ENGINE, os.path.join(ROOT, "kernels")):
    if _p not in sys.path:
        sys.path.append(_p)

import probe_common as pc  # noqa: E402
from gen_spec import NPUFault  # noqa: E402


class Setup(Exception):
    """something is missing: exit code 2"""


def load_engine(args, out):
    """(engine, tokenizer, drafter, pick, end tokens)"""
    if "PHOENIX_NPU_LLM_HOME" not in os.environ:
        raise Setup("the NPU environment is not loaded: run this through scripts\\py.cmd -m ngpu.chat")
    choice = args.choice
    model_dir = args.model_dir if choice else MODEL
    if not os.path.exists(os.path.join(model_dir, "config.json")):
        raise Setup(f"the model is not there: {model_dir}")
    npu_lock.acquire()
    os.environ["KMP_BLOCKTIME"] = "0"  # as ngpu.bench; read when torch is loaded
    pc.memory_guard()
    from transformers import AutoTokenizer

    import host_work

    tok = AutoTokenizer.from_pretrained(model_dir)
    eos = models.eos_ids(model_dir)
    if choice:
        out(models.describe(choice))
        eng = models.open_engine(model_dir, choice, log=out)
    else:
        import krow_engine
        eng = krow_engine.Engine(model_dir, sizes=(1, K), log=out)
    pick = host_work.pick_from_env()
    if choice and not choice.head:
        return eng, tok, LookupK([], 4, 2), pick, eos
    from ngpu.head import Eagle3Head
    try:
        head = Eagle3Head(threads=args.head_threads, log=out)
    except OSError as e:
        raise Setup(f"the draft head is not there ({e}): run ngpu.head_fit first") from e
    return eng, tok, HeadDrafter(head), pick, eos


def answer(eng, drafter, pick, ids, n, eos, k=K, on_start=None, on_token=None):
    """at most n new tokens after the prompt ids, as ngpu.bench makes them"""
    eng.reset()
    if not isinstance(drafter, HeadDrafter):
        lg = eng.feed(ids)
        if on_start:
            on_start()
        drafter.reset(ids)
        return spec_generate_k(eng.step, eng.step_verify_k, lg, len(ids), n, pick, drafter, k, eos=eos, tmax=eng.tmax,
                               on_token=on_token)
    lg = feed_prompt(eng, drafter, ids)
    if on_start:
        on_start()
    return spec_generate_k(eng.step, eng.step_verify_k, lg, len(ids), n, pick, drafter, k, eos=eos, tmax=eng.tmax,
                           hidden=lambda: eng.hidden, on_token=on_token)


def converse(eng, tok, drafter, pick, eos, max_new, read, out, k=K, template=None):
    """the chat loop, until /exit or the end of the input. Engine errors are the caller's. template: more arguments for the chat template"""
    messages = []
    while True:
        try:
            text = read("> ").strip()
        except EOFError:
            return
        if text == "/exit":
            return
        if text == "/reset":
            messages = []
            out("(new conversation)")
            continue
        if not text:
            continue
        turn = messages + [{"role": "user", "content": text}]
        ids = tok.apply_chat_template(turn, add_generation_prompt=True, tokenize=True, return_dict=True,
                                      **(template or {}))["input_ids"]
        if len(ids) >= eng.tmax:
            out(f"context_length_exceeded: the conversation is {len(ids)} tokens, the KV cache holds {eng.tmax}. "
                "Type /reset to start a new one, or send a shorter message.")
            continue
        n = min(max_new, eng.tmax - len(ids))
        new = answer(eng, drafter, pick, ids, n, eos, k)
        reply = tok.decode(new, skip_special_tokens=True)
        out(reply)
        if len(new) >= n and new[-1] not in eos:
            out("(cut off: the context is full, type /reset)" if n < max_new else f"(cut off at {max_new} tokens)")
        messages = turn + [{"role": "assistant", "content": reply}]


def main(argv=None, load=load_engine, read=input, out=pc.log, avail=pc.avail_gb):
    """returns the exit code"""
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--max-new", type=int, default=1024, help="most tokens of one answer")
    ap.add_argument("--head-threads", type=int, default=3, choices=[1, 2, 3, 4])
    ap.add_argument("--model", help="model folder, or its name under models/")
    args = ap.parse_args(argv)
    if args.max_new < 1:
        ap.error("--max-new at least 1")
    args.choice = args.model_dir = None
    free = avail()
    if args.model:
        args.model_dir = models.model_path(args.model)
        try:
            args.choice = models.choose(args.model_dir)
            models.check_ram(args.choice, free)
        except (ValueError, MemoryError) as e:
            out(str(e))
            return 2 if isinstance(e, ValueError) else 3
    elif free < START_FREE_GB:
        out(f"NOT STARTED, the NPU was not opened: {free:.2f} GB of RAM available, {START_FREE_GB:g} GB needed. "
            "Close programs and run again.")
        return 3
    try:
        eng, tok, drafter, pick, eos = load(args, out)
        out("Ready. /reset starts a new conversation, /exit ends.")
        converse(eng, tok, drafter, pick, eos, args.max_new, read, out,
                 **(dict(k=args.choice.k, template=dict(enable_thinking=False)) if args.choice else {}))
    except NPUFault as e:
        out(f"NPU FAULT: {e}")
        return 4
    except (Setup, npu_lock.NPUBusy) as e:
        out(str(e))
        return 2
    except OSError as e:
        out(f"a file is missing or cannot be read: {e}")
        return 2
    except MemoryError as e:
        out(str(e) or "out of memory: close programs and run again.")
        return 3
    except (AssertionError, ValueError, RuntimeError) as e:
        out(f"FAILED: {type(e).__name__}: {e}")
        return 1
    except KeyboardInterrupt:
        out("")
    return 0


if __name__ == "__main__":
    for s in (sys.stdin, sys.stdout):
        s.reconfigure(errors="replace")  # the console may not have every character
    pc.stop(main(), "bye")  # ends the process at once: tearing down XRT objects after a fault can hang
