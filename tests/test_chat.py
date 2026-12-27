"""ngpu.chat with a fake engine: no NPU, no model"""
import os
import re

import pytest

from ngpu import chat
from ngpu.draft import HeadDrafter
from ngpu.npu_lock import NPUBusy

EOS = 0


class Tok:
    """one token per character of the messages; decode gives the characters back"""

    def apply_chat_template(self, messages, **_):
        return {"input_ids": [ord(c) for m in messages for c in m["content"]]}

    def decode(self, ids, **_):
        return "".join(chr(i) for i in ids if i != EOS)


class Eng:
    """answers "ok" to every prompt; its "logits" are the next token itself"""

    def __init__(self, tmax=64, fail=None):
        self.tmax, self.fail, self.hidden, self.fed = tmax, fail, [None] * 8, []
        self.reply = [ord("o"), ord("k"), EOS]

    def reset(self):
        pass

    def feed(self, ids):
        if self.fail:
            raise self.fail
        self.n = len(ids)
        self.fed.append(list(ids))
        return self.reply[0]

    def _after(self, t):
        return self.reply[min(t - self.n + 1, 2)]

    def step(self, tok, t):
        assert t < self.tmax
        return self._after(t)

    def step_verify_k(self, tok, drafts, t):
        assert t + len(drafts) < self.tmax
        return [self._after(t + i) for i in range(len(drafts) + 1)]


def talk(lines, eng=None, free=8.0, max_new=16):
    eng = eng or Eng()
    said, it = [], iter(lines)

    def read(_prompt):
        try:
            return next(it)
        except StopIteration:
            raise EOFError from None

    def load(args, out):
        return eng, Tok(), HeadDrafter(None), lambda x: x, {EOS}

    code = chat.main(["--max-new", str(max_new)], load=load, read=read, out=said.append, avail=lambda: free)
    return code, "\n".join(map(str, said)), eng


def test_reply_and_history():
    code, said, eng = talk(["hi", "again"])
    assert code == 0
    assert said.count("ok") == 2
    assert eng.fed[1] == [ord(c) for c in "hiokagain"]


def test_over_long_history():
    code, said, eng = talk(["x" * 40, "y" * 40, "/reset", "z"], Eng(tmax=64))
    assert code == 0
    assert said.count("context_length_exceeded") == 1
    assert [len(f) for f in eng.fed] == [40, 1]  # the long turn was not fed, and the chat went on


def test_reply_stops_at_the_end_of_the_cache():
    code, said, _ = talk(["x" * 63], Eng(tmax=64))
    assert code == 0
    assert "context is full" in said


def test_npu_fault():
    from gen_spec import NPUFault
    code, said, _ = talk(["hi", "more"], Eng(fail=NPUFault("run 3 did not complete")))
    assert code == 4
    assert "run 3 did not complete" in said


def test_bad_data():
    code, said, _ = talk(["hi"], Eng(fail=RuntimeError("non-finite logits from the NPU")))
    assert code == 1
    assert "non-finite" in said


def test_low_ram_does_not_load():
    eng = Eng()
    code, said, _ = talk(["hi"], eng, free=4.0)
    assert code == 3
    assert "4.00 GB" in said and "5 GB" in said
    assert eng.fed == []


def test_start_requirement_is_the_engines():
    with open(os.path.join(chat.ROOT, "engine", "krow_engine.py"), encoding="utf-8") as f:
        assert float(re.search(r"^START_FREE_GB = (\S+)", f.read(), re.M).group(1)) == chat.START_FREE_GB


@pytest.mark.parametrize("error,code,word", [
    (NPUBusy("NOT STARTED: the NPU is in use"), 2, "in use"),
    (OSError("no such folder"), 2, "no such folder"),
    (MemoryError(), 3, "out of memory"),
])
def test_load_failures_are_plain(error, code, word):
    said = []

    def load(args, out):
        raise error

    assert chat.main([], load=load, out=said.append, avail=lambda: 8.0) == code
    assert word in said[-1] and "Traceback" not in said[-1]


def test_missing_model(monkeypatch, tmp_path):
    monkeypatch.setenv("PHOENIX_NPU_LLM_HOME", "x")
    monkeypatch.setattr(chat, "MODEL", str(tmp_path / "gone"))
    said = []
    assert chat.main([], out=said.append, avail=lambda: 8.0) == 2
    assert "model is not there" in said[-1]


# ---- --model ----
def model_args(monkeypatch, engine, k, head, need=5.5):
    from ngpu import models
    monkeypatch.setattr(models, "choose", lambda d, tmax=4096: models.Choice(engine, k, (), 1.0, 0.2, need, head))
    return ["--model", "m"]


@pytest.mark.parametrize("engine, k, head, drafter", [("rows2", 2, False, "LookupK"), ("plain", 1, False, "LookupK"),
                                                      ("krow", 8, False, "LookupK"), ("krow", 8, True, "HeadDrafter")])
def test_model_choice_decides_the_drafter(monkeypatch, tmp_path, engine, k, head, drafter):
    """load_engine itself, with stand-ins for everything it opens; then a conversation"""
    import sys
    import types

    from ngpu import models
    heads, kw, widths = [], [], []

    class ModelTok(Tok):
        def apply_chat_template(self, messages, **k):
            kw.append(k)
            return super().apply_chat_template(messages)

    class ModelEng(Eng):
        def step_verify_k(self, tok, drafts, t):
            widths.append(len(drafts) + 1)
            return super().step_verify_k(tok, drafts, t)

    class Head:
        def __init__(self, **_):
            heads.append(1)

        def reset(self, prompt): pass
        def push(self, tok): pass
        def observe(self, t, rows): pass
        def ready(self): return False

    eng = ModelEng(tmax=64)
    (tmp_path / "config.json").write_text('{"eos_token_id": 0}', encoding="utf-8")
    argv = model_args(monkeypatch, engine, k, head)
    monkeypatch.setenv("PHOENIX_NPU_LLM_HOME", "x")
    monkeypatch.setenv("KMP_BLOCKTIME", "0")
    monkeypatch.setattr(chat.npu_lock, "acquire", lambda: None)
    monkeypatch.setattr(chat.pc, "memory_guard", lambda: None)
    monkeypatch.setattr(models, "model_path", lambda m: str(tmp_path))
    monkeypatch.setattr(models, "open_engine", lambda d, c, tmax=4096, log=print: eng)
    monkeypatch.setitem(sys.modules, "transformers",
                        types.SimpleNamespace(AutoTokenizer=types.SimpleNamespace(from_pretrained=lambda d: ModelTok())))
    monkeypatch.setitem(sys.modules, "ngpu.head", types.SimpleNamespace(Eagle3Head=Head))
    monkeypatch.setitem(sys.modules, "host_work", types.SimpleNamespace(pick_from_env=lambda: lambda x: x))
    used = []
    answer = chat.answer
    monkeypatch.setattr(chat, "answer", lambda e, d, *a, **q: used.append(type(d).__name__) or answer(e, d, *a, **q))
    said, lines = [], iter(["ok ok ok", "ok ok ok", "/exit"])
    assert chat.main(argv, read=lambda _: next(lines), out=said.append, avail=lambda: 8.0) == 0
    assert said.count("ok") == 2
    assert used == [drafter] * 2 and len(heads) == head
    assert all(q["enable_thinking"] is False for q in kw) and len(kw) == 2
    assert all(w <= k for w in widths) and bool(widths) == (k > 1)


def test_refused_model_does_not_touch_the_npu(monkeypatch, tmp_path):
    monkeypatch.setattr(chat.npu_lock, "acquire", lambda: pytest.fail("the NPU lock was taken"))
    said = []
    assert chat.main(["--model", str(tmp_path)], out=said.append, avail=lambda: 8.0) == 2
    assert "config.json" in said[-1]


def test_a_models_own_ram_need(monkeypatch):
    said = []
    argv = model_args(monkeypatch, "rows2", 2, False, need=6.5)
    assert chat.main(argv, load=lambda a, o: pytest.fail("loaded"), out=said.append, avail=lambda: 6.0) == 3
    assert "6.00 GB" in said[-1] and "6.50 GB" in said[-1]
