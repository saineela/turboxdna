"""The engine behind the TurboXDNA window (gui/turboxdna.cpp): ngpu.chat's Llama 3.2 1B setup, spoken to over pipes.
  scripts\\py.cmd -u -m ngpu.serve
stdin, one command a line: "say TEXT", "stop", "reset", "exit" (or the end of the input).
stdout: lines "@TX KIND TEXT" (ready, part, done, info, error); any other line is a log line. In TEXT, a backslash and a
line end are written \\\\ and \\n. Exit codes are ngpu.chat's."""
import argparse
import queue
import sys
import threading
import time

from ngpu import chat, npu_lock
import probe_common as pc  # ngpu.chat has put kernels/ and engine/ on the path
from gen_spec import NPUFault

MAX_NEW = 1024
PART_SECONDS = 0.08  # how often a growing answer is sent: decoding it costs CPU time the engine also needs


class Stopped(Exception):
    pass


def escape(s):
    return s.replace("\\", "\\\\").replace("\r", "").replace("\n", "\\n")


def unescape(s):
    return "\\".join(p.replace("\\n", "\n") for p in s.split("\\\\"))


def send(kind, text=""):
    try:
        sys.stdout.write(f"\n@TX {kind} {escape(text)}\n")
        sys.stdout.flush()
    except OSError:  # the window is gone; the reader thread then ends the loop
        pass


def listen(commands, stop, lines):
    for line in lines:
        cmd, _, text = line.rstrip("\r\n").partition(" ")
        if cmd in ("stop", "reset", "exit"):
            stop.set()
        if cmd != "stop":
            commands.put((cmd, unescape(text)))
        if cmd == "exit":
            return
    stop.set()
    commands.put(("exit", ""))


def converse(eng, tok, drafter, pick, eos, commands, stop):
    messages = []
    while True:
        cmd, text = commands.get()
        if cmd == "exit":
            return
        if cmd == "reset":
            messages = []
        if cmd != "say" or not text.strip():
            continue
        stop.clear()
        turn = messages + [{"role": "user", "content": text}]
        ids = tok.apply_chat_template(turn, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]
        if len(ids) >= eng.tmax:
            send("error", f"The conversation is full ({len(ids)} of {eng.tmax} tokens). Start a new chat.")
            continue
        n = min(MAX_NEW, eng.tmax - len(ids))
        times = {"asked": time.perf_counter(), "sent": 0.0}
        got = []

        def started():
            times["start"] = time.perf_counter()

        def token(out):
            got[:] = out
            if stop.is_set():
                raise Stopped
            now = time.perf_counter()
            if now - times["sent"] >= PART_SECONDS:
                times["sent"] = now
                send("part", tok.decode(out, skip_special_tokens=True))

        try:
            got[:] = chat.answer(eng, drafter, pick, ids, n, eos, on_start=started, on_token=token)
        except Stopped:
            pass
        end = time.perf_counter()
        reply = tok.decode(got, skip_special_tokens=True)
        messages = turn + [{"role": "assistant", "content": reply}]
        start = times.get("start", end)
        speed = len(got) / (end - start) if end > start else 0.0
        send("part", reply)
        send("done", f"{len(got)} tokens at {speed:.1f} tok/s · reading the chat took {start - times['asked']:.1f} s")


def main():
    free = pc.avail_gb()
    if free < chat.START_FREE_GB:
        send("error", f"Not started: {free:.1f} GB of RAM is free and {chat.START_FREE_GB:g} GB is needed. Close programs.")
        return 3
    args = argparse.Namespace(choice=None, model_dir=None, head_threads=3)
    commands, stop = queue.Queue(), threading.Event()
    try:
        eng, tok, drafter, pick, eos = chat.load_engine(args, pc.log)
        send("ready")
        threading.Thread(target=listen, args=(commands, stop, sys.stdin), daemon=True).start()
        converse(eng, tok, drafter, pick, eos, commands, stop)
    except NPUFault as e:
        send("error", f"NPU fault: {e}. Do not retry; check the NPU first.")
        return 4
    except (chat.Setup, npu_lock.NPUBusy) as e:
        send("error", str(e))
        return 2
    except Exception as e:  # anything else: show it in the window instead of a silent exit
        send("error", f"{type(e).__name__}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.stdin.reconfigure(encoding="utf-8", errors="replace")
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    pc.stop(main(), "bye")  # as ngpu.chat: tearing down XRT objects after a fault can hang
