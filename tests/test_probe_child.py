"""The run loops of kernels/probe_att.py and probe_lm2.py with the NPU replaced by tests/aie_emu: order of runs, checks, results,
exit codes, and that --smoke is one single run."""
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "kernels"), str(ROOT / "tests" / "aie_emu")]
pytest.importorskip("aie.iron", reason="needs the NPU toolchain")
import host  # noqa: E402
import probe_att as pa  # noqa: E402
import probe_common as pc  # noqa: E402
import probe_lm2 as pl  # noqa: E402

pytestmark = pytest.mark.skipif(not shutil.which("cl"), reason="needs cl.exe (scripts\\py.cmd)")


class Stop(Exception):
    pass


@pytest.fixture
def fake(monkeypatch):
    """returns run(lane_run, k, child, *args, spoil=None) -> (exit code, message, labels of the NPU runs, written results)"""
    def run(lane_run, k, child, *args, spoil=None):
        labels, written = [], {}

        class Npu:
            def __init__(self, xclbin, sizes):
                self.host = [np.zeros(n, np.uint8) for n in sizes]
                self.device = [np.zeros(n, np.uint8) for n in sizes]

            def to_device(self, i):
                self.device[i][:] = self.host[i]

            def from_device(self, i):
                self.host[i][:] = self.device[i]

            def load_stream(self, words):
                self.words = words

            def run(self, label):
                labels.append(label)
                bufs = [d.view(np.int32) for d in self.device]
                host.execute(self.words, bufs, lane_run, pc_obj, k * 32)
                if spoil == len(labels):
                    bufs[0 if child is pa.child else 1][-1] ^= 0x00200020
                return 0.001

        def stop(code, msg):
            raise Stop(code, msg)

        monkeypatch.setattr(pc, "Npu", Npu)
        monkeypatch.setattr(pc, "stop", stop)
        monkeypatch.setattr(pc, "memory_guard", lambda: None)
        monkeypatch.setattr(pc, "require_default_mode", lambda: "Default")
        monkeypatch.setattr(pc, "write_result", lambda name, data: written.update({name: data}))
        with pytest.raises(Stop) as e:
            child(k, *args)
        return (*e.value.args, labels, written)
    pc_obj = pa.OBJ
    return run


@pytest.fixture(scope="module")
def att(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("att")
    return {k: host.build(tmp, "att_core.cc", f"child_att{k}", KR_K=k, KR_LAYERS=1, KR_LM=0) for k in (1, 8)}


def test_att(att, fake):
    rows = {}
    for k in (1, 8):
        code, _, labels, written = fake(att[k], k, pa.child, "layer", [500, 508], 2, False)
        assert code == 0 and len(labels) == 2 * (8 // k + 3)  # first runs, then repeats 0 (untimed), 1 and 2
        r = written[f"probe-att-layer-k{k}.json"]
        assert all(len(p["times_ms"]) == 2 for p in r["positions"].values())
        rows[k] = [p["row_hashes"] for p in r["positions"].values()]
    assert rows[1] == rows[8]


def test_att_smoke_is_one_run(att, fake):
    code, msg, labels, written = fake(att[8], 8, pa.child, "layer", [500], 20, True)
    assert code == 0 and msg.startswith("SMOKE OK") and len(labels) == 1 and not written


@pytest.mark.parametrize("spoil", [1, 3])
def test_att_stops_at_wrong_data(att, fake, spoil):
    code, msg, labels, written = fake(att[8], 8, pa.child, "layer", [500], 5, False, spoil=spoil)
    assert code == 1 and msg.startswith("WRONG DATA") and len(labels) == spoil and not written


def test_lm2(tmp_path, fake):
    lane_run = host.build(tmp_path, "lm2_core.cc", "child_lm2", KR_K=1, KR_LAYERS=0, KR_LM=1, KR_LM2=1)
    code, msg, labels, written = fake(lane_run, 1, pl.child, "lm", 1, True)
    assert code == 0 and msg.startswith("SMOKE OK") and len(labels) == 1 and not written
    code, _, labels, written = fake(lane_run, 1, pl.child, "lm", 1, False)
    assert code == 0 and len(labels) == 2 and len(written["probe-lm2-lm-k1.json"]["times_ms"]) == 1
    code, msg, labels, _ = fake(lane_run, 1, pl.child, "lm", 1, False, spoil=2)
    assert code == 1 and msg.startswith("WRONG DATA") and len(labels) == 2
