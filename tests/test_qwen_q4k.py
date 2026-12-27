"""kernels/probe_qwen_q4k.py without the NPU: the compiled instruction stream moves the data, the kernel code runs on the CPU through
tests/aie_emu. Results against numpy from the GGUF bytes, rows independent of k, exit codes, and that --smoke is one single run."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kernels"), str(ROOT / "tests" / "aie_emu")]
pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
import host  # noqa: E402
import probe_common as pc  # noqa: E402
import probe_qwen_q4k as pq  # noqa: E402

needs_cl = pytest.mark.skipif(not shutil.which("cl"), reason="needs cl.exe (scripts\\py.cmd)")
HASHES = {}


class Stop(Exception):
    pass


@pytest.fixture(autouse=True)
def stop(monkeypatch):
    def raise_(code, msg):
        raise Stop(code, msg)

    monkeypatch.setattr(pc, "stop", raise_)


def test_objects_hold_the_packed_groups():
    raw = pq.random_q4k(1024, 3)
    o, p = pq.objects(raw), pq.pack.pack_q4k(raw, 1024, 2560)
    assert o.shape == (8, 2, 4, 5, 4736)
    lane, unit, panel, obj, core, g = 5, 1, 2, 3, 1, 1
    got, want = o[lane, unit, panel, obj], p[16 * lane + 8 * unit + 4 * core + panel, 2 * obj + g]
    i = 2 * core + g
    assert np.array_equal(got[1024 * i:][:1024], want[:1024])
    assert np.array_equal(got[4096 + 128 * i:][:128], want[1024:1152])
    assert np.array_equal(got[4608 + 32 * i:][:32], want[1152:])


def test_negative_scales_are_refused():
    raw = pq.random_q4k(512, 3)
    raw[9, 4, 1] |= 0x80
    with pytest.raises(ValueError):
        pq.objects(raw)


@needs_cl
@pytest.mark.parametrize("k", pq.KS)
def test_gate(k):
    HASHES[k] = pq.emulate(k, "gate", "random")
    assert pq.differing(HASHES) == []


@needs_cl
def test_layer_both_phases():
    pq.emulate(8, "layer", "random")


@needs_cl
@pytest.mark.skipif(not pq.MODEL.exists(), reason="model file not downloaded")
def test_the_models_own_weights():
    pq.emulate(2, "gate", "model")


def test_verify_notices_one_changed_value():
    """numpy's own results pass, and one of them a rounding step or two away does not"""
    s, raws = pq.shape(1, "gate"), pq.make_weights("gate", "random")
    act = pq.make_inputs(s)
    x = pq.quantize(act[s["x_at"][0]:][:1280].view(pq.bfloat16))
    y = pq.outputs(act, s, 0)
    w = pq.gguf.dequantize(raws[0].reshape(-1), pq.gguf.Q4_K).reshape(-1, 2560)
    y[0] = (w.astype(np.float64) @ x).astype(np.float32).astype(pq.bfloat16)
    assert pq.verify(raws, act, s) == 1
    act[s["y_at"][0] + 700] ^= 4
    with pytest.raises(ValueError):
        pq.verify(raws, act, s)


@pytest.fixture
def fake(monkeypatch, tmp_path):
    """child() with an emulated NPU: run(smoke, repeats, spoil) -> (exit code, message, runs, written results)"""
    lane_run = host.build(tmp_path, str(pq.EMU), "child", QK_K=1, QK_U0=8, QK_U1=0)

    def run(smoke, repeats=2, spoil=None):
        labels, written = [], {}

        class Npu:
            def __init__(self, xclbin, sizes):
                self.host = [np.zeros(n, np.uint8) for n in sizes]
                self.device = [np.zeros(n, np.uint8) for n in sizes]

            runs = property(lambda self: len(labels))

            def to_device(self, i):
                self.device[i][:] = self.host[i]

            def from_device(self, i):
                self.host[i][:] = self.device[i]

            def load_stream(self, words):
                self.words = words

            def run(self, label):
                assert label in logs[-1]        # written down before it starts
                labels.append(label)
                bufs = [d.view(np.int32) for d in self.device]
                host.execute(self.words, bufs, lane_run, pq.OBJ, 32)
                if spoil == len(labels):
                    bufs[1][-1] ^= 0x00200020
                return 0.001

        logs = []
        monkeypatch.setattr(pc, "Npu", Npu)
        monkeypatch.setattr(pc, "memory_guard", lambda: None)
        monkeypatch.setattr(pc, "require_default_mode", lambda: "Default")
        monkeypatch.setattr(pc, "write_result", lambda name, data: written.update({name: data}))
        monkeypatch.setattr(pq.RunLog, "line", lambda self, text: logs.append(text))
        with pytest.raises(Stop) as e:
            pq.child(1, "gate", "random", repeats, smoke)
        return (*e.value.args, labels, written)
    return run


@needs_cl
def test_child(fake):
    code, msg, labels, written = fake(True)
    assert code == 0 and msg.startswith("SMOKE OK") and len(labels) == 1 and not written
    code, _, labels, written = fake(False)
    r = written["probe-qwen-q4k-gate-k1.json"]
    assert code == 0 and len(labels) == 3 and len(r["times_ms"]) == 2 and r["weight_mb"] == 6.1
    for spoil in (1, 2):
        code, msg, labels, written = fake(False, spoil=spoil)
        assert code == 1 and msg.startswith("WRONG DATA") and len(labels) == spoil and not written
