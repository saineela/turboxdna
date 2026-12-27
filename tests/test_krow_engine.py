"""engine/krow_engine.py without the NPU: the XRT calls of a run, faults, the watchdog, and the exit codes of the command line."""
import argparse
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "engine"), str(ROOT)]
pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
import krow_engine as ke  # noqa: E402

DONE = "COMPLETED"


class Stop(Exception):
    pass


@pytest.fixture
def xrt(monkeypatch):
    """a stand-in for pyxrt; .result is what wait() returns (an exception is raised), .calls what was called"""
    x = types.ModuleType("pyxrt")
    x.calls, x.result = [], DONE

    class Bo:
        host_only, cacheable = "host_only", "cacheable"

        def __init__(self, dev, n, flags, group):
            self.mem = bytearray(n)

        def map(self):
            return self.mem

        def sync(self, direction, n, at):
            assert isinstance(n, int) and 0 <= at and at + n <= len(self.mem)
            x.calls.append(("sync", direction, n, at))

    class Run:
        def __init__(self, kernel):
            self.args = {}

        def set_arg(self, i, v):
            self.args[i] = v

        def start(self):
            assert sorted(self.args) == list(range(8)) and self.args[0] == 3
            x.calls.append(("start", bytes(self.args[1].mem[:self.args[2]])))

        def wait(self, ms):
            assert 0 < ms <= ke.RUN_MS
            if isinstance(x.result, Exception):
                raise x.result
            return x.result

    x.bo, x.run, x.device = Bo, Run, lambda i: types.SimpleNamespace(register_xclbin=lambda b: None)
    x.xclbin = lambda path: types.SimpleNamespace(get_uuid=lambda: path)
    x.hw_context = lambda dev, uuid: uuid
    x.kernel = lambda ctx, name: types.SimpleNamespace(group_id=lambda i: i)
    x.xclBOSyncDirection = types.SimpleNamespace(XCL_BO_SYNC_BO_TO_DEVICE="to", XCL_BO_SYNC_BO_FROM_DEVICE="from")
    x.ert_cmd_state = types.SimpleNamespace(ERT_CMD_STATE_COMPLETED=DONE)
    monkeypatch.setitem(sys.modules, "pyxrt", x)
    monkeypatch.delenv("NPU_WAIT", raising=False)
    return x


@pytest.fixture
def npu(xrt, tmp_path):
    L = types.SimpleNamespace(words=lambda: (64, 64, 64, 256, 128))
    return ke.Npu(L, {1: "a", 8: "b"}, ke.RunLog(tmp_path / "run.log"))


def starts(xrt):
    return [c[1] for c in xrt.calls if c[0] == "start"]


def test_a_run_sends_its_stream_and_is_logged_first(npu, xrt):
    for k, words in ((8, np.arange(10, dtype=np.uint32)), (1, np.arange(6, dtype=np.uint32)), (8, np.arange(20000, dtype=np.uint32))):
        npu.run(k, words, f"k={k}")
        assert starts(xrt)[-1] == words.tobytes()
    text = npu.runlog.path.read_text(encoding="utf-8")
    assert text.index("RUN 1: k=8") < text.index("done") < text.index("RUN 2: k=1")
    npu.to_device(3, 16, 32)
    assert xrt.calls[-1] == ("sync", "to", 128, 64)
    npu.from_device(3)
    assert xrt.calls[-1] == ("sync", "from", 1024, 0)


@pytest.mark.parametrize("result", ["TIMEOUT", RuntimeError("driver")])
def test_after_a_fault_nothing_is_started_again(npu, xrt, result):
    xrt.result = result
    with pytest.raises(ke.NPUFault):
        npu.run(1, np.arange(4, dtype=np.uint32), "first")
    xrt.result = DONE
    for k in (1, 8):
        with pytest.raises(ke.NPUFault, match="refused"):
            npu.run(k, np.arange(4, dtype=np.uint32), "second")
    assert len(starts(xrt)) == 1
    assert "FAULT" in npu.runlog.path.read_text(encoding="utf-8")


def test_the_watchdog_ends_the_process(tmp_path, monkeypatch):
    def stop(code, msg):
        raise Stop(code)

    monkeypatch.setattr(ke.pc, "stop", stop)
    hung = types.SimpleNamespace(deadline=0.0, runlog=ke.RunLog(tmp_path / "run.log"))  # not a real Npu: its own thread watches too
    with pytest.raises(Stop) as e:
        ke.Npu._watch(hung)
    assert e.value.args == (4,)


@pytest.fixture
def smoke(monkeypatch):
    """runs `--smoke` in this process with a stand-in for the engine; returns (exit code, message, number of passes)"""
    ref = np.load(ke.SMOKE_REF)

    def run(spoil=None, tokens=None, avail=8.0):
        """tokens: {row: the token that row's logits put first instead of the reference's best}"""
        said = {**dict(enumerate(ref["best"].tolist())), **(tokens or {})}
        eng = types.SimpleNamespace(passes=[], npu=types.SimpleNamespace(runlog=types.SimpleNamespace(path="log")))

        def verify(tok, drafts, t):
            assert [tok, *drafts] == ref["ids"].tolist() and t == 0
            eng.passes.append((8, 8, 0, 0.03, 0.04))
            if spoil == "fault":
                raise ke.NPUFault("timeout")
            eng.hidden = torch.from_numpy(ref["hidden"].astype(np.float32))
            if spoil == "hidden":
                eng.hidden[3] = eng.hidden[4]
            return [torch.nn.functional.one_hot(torch.tensor(int(said[i])), 128256).float() for i in range(8)]

        def stop(code, msg):
            raise Stop(code, msg)

        eng.step_verify_k = verify
        monkeypatch.setattr(ke, "Engine", lambda **kw: eng)
        monkeypatch.setattr(ke.pc, "stop", stop)
        monkeypatch.setattr(ke.pc, "memory_guard", lambda: None)
        monkeypatch.setattr(ke.pc, "avail_gb", lambda: avail)
        monkeypatch.setattr(ke.pc, "require_default_mode", lambda: "Default")
        with pytest.raises(Stop) as e:
            ke.child(argparse.Namespace(smoke=True, check=False, time=False, repeats=1), [8])
        return (*e.value.args, len(eng.passes))
    return run


def test_smoke_is_one_run(smoke):
    code, msg, n = smoke()
    assert code == 0 and msg.startswith("SMOKE OK") and n == 1


@pytest.mark.parametrize("spoil,code", [("hidden", 1), ("fault", 4)])
def test_smoke_reports_wrong_data_and_faults(smoke, spoil, code):
    got, msg, n = smoke(spoil)
    assert got == code and n == 1 and "SMOKE OK" not in msg


# the reference's two highest logits: rows 0 and 2 are 0.03 and 0.016 apart, every other row at least 0.33
TIED, CLEAR = (0, 2), (1, 3, 4, 5, 6, 7)


def test_the_reference_holds_the_two_highest_tokens_of_every_row():
    r = np.load(ke.SMOKE_REF)
    assert r["top2"].shape == r["top2_logit"].shape == (8, 2)
    assert r["top2"][:, 0].tolist() == r["best"].tolist()
    margin = r["top2_logit"][:, 0] - r["top2_logit"][:, 1]
    assert [i for i in range(8) if margin[i] <= ke.CLEAR_MARGIN] == list(TIED)


@pytest.mark.parametrize("row", TIED)
def test_smoke_accepts_the_other_token_of_a_near_tie(smoke, row):
    code, msg, _ = smoke(tokens={row: np.load(ke.SMOKE_REF)["top2"][row, 1]})
    assert code == 0 and msg.startswith("SMOKE OK")


@pytest.mark.parametrize("row", TIED)
def test_smoke_rejects_a_third_token_in_a_near_tie(smoke, row):
    code, msg, _ = smoke(tokens={row: 0})
    assert code == 1 and f"row {row}" in msg


@pytest.mark.parametrize("row", CLEAR)
def test_smoke_demands_the_best_token_where_the_margin_is_clear(smoke, row):
    code, msg, _ = smoke(tokens={row: np.load(ke.SMOKE_REF)["top2"][row, 1]})
    assert code == 1 and f"row {row}" in msg


def test_the_child_does_not_start_with_little_ram(smoke):
    code, msg, n = smoke(avail=4.9)
    assert code == 3 and n == 0 and "4.90 GB" in msg and "5 GB" in msg


@pytest.mark.parametrize("call", ["device", "hw_context", "bo"])
def test_an_error_while_opening_the_device_is_a_fault(xrt, tmp_path, call):
    class broken:
        host_only, cacheable = "host_only", "cacheable"

        def __init__(self, *a):
            raise RuntimeError("driver")

    setattr(xrt, call, broken)
    L = types.SimpleNamespace(words=lambda: (64, 64, 64, 256, 128))
    with pytest.raises(ke.NPUFault, match="driver"):
        ke.Npu(L, {1: "a", 8: "b"}, ke.RunLog(tmp_path / "run.log"))
