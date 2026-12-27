"""engine/gen_engine.py imported with every NPU module replaced by an empty stand-in: no XRT, no IRON, no device.
Tests build an Engine with object.__new__ and set only what the method under test reads."""
import importlib
import sys
import types
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1] / "engine"


class State:
    """the values of pyxrt.ert_cmd_state the host code can see"""
    NEW, RUNNING, COMPLETED, ERROR, TIMEOUT = "NEW", "RUNNING", "COMPLETED", "ERROR", "TIMEOUT"


def load(monkeypatch):
    """gen_engine, freshly imported; monkeypatch removes it and the stand-ins again after the test"""
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        monkeypatch.setitem(sys.modules, name, m)
        return m

    pyxrt = mod("pyxrt",
                xclBOSyncDirection=types.SimpleNamespace(XCL_BO_SYNC_BO_TO_DEVICE=0, XCL_BO_SYNC_BO_FROM_DEVICE=1),
                ert_cmd_state=types.SimpleNamespace(ERT_CMD_STATE_COMPLETED=State.COMPLETED))
    iron = mod("aie.iron")
    utils = mod("aie.utils")
    mod("aie", iron=iron, utils=utils, __path__=[])
    mod("aie.utils.hostruntime", __path__=[])
    mod("aie.utils.hostruntime.xrtruntime", __path__=[])
    mod("aie.utils.hostruntime.xrtruntime.tensor", XrtTransport=None)
    mod("gen_design")
    mod("prefill_gemm")
    monkeypatch.syspath_prepend(str(ENGINE))
    monkeypatch.delitem(sys.modules, "gen_engine", raising=False)
    ge = importlib.import_module("gen_engine")
    monkeypatch.delitem(sys.modules, "gen_engine")
    assert ge.pyxrt is pyxrt
    return ge
