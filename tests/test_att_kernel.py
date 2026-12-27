"""kernels/probe_att.py on the host: the compiled streams move the data, the kernel code runs through tests/aie_emu, and
the probe's own numpy comparison judges the result. Builds the designs (no NPU use); needs cl.exe from scripts\\py.cmd."""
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

pytestmark = pytest.mark.skipif(not shutil.which("cl"), reason="needs cl.exe (scripts\\py.cmd)")
# 0: empty cache; 25: the rows cross from one 32-position object into the next (and end exactly at 32 + 1);
# 40: they end exactly with a block of 16; 500: one block; 508: they cross an object at the size to be timed
POSITIONS = [0, 25, 40, 500, 508]
HASHES = {}


@pytest.fixture(scope="module", params=pa.KS)
def built(request, tmp_path_factory):
    k = request.param
    _, streams, _ = pa.prepare(k, "layer", [t + r for t in POSITIONS for r in range(0, pa.ROWS, k)])
    return k, streams, host.build(tmp_path_factory.mktemp("att"), "att_core.cc", f"att{k}", KR_K=k, KR_LAYERS=1, KR_LM=0)


def run_rows(built, t):
    """the 8 rows after position t, k at a time as decoding would; returns (shape, buffers of the last pass, hashes)"""
    k, streams, lane_run = built
    s = pa.shape(k, "layer")
    data = pa.make_data(s, t)
    act, kv = np.empty(s["act_words"], np.int32), np.empty(s["kv_words"], np.int32)
    pa.fill_cache(kv, s, data, t)
    hashes = []
    for r in range(0, pa.ROWS, k):
        pa.fill_act(act, s, data, t, r)
        host.execute(streams[t + r], [act, kv], lane_run, pa.OBJ, k * 32)
        share = pa.verify(act, kv, s, data, t, r)
        assert share > 0.97
        hashes += pa.row_hashes(act, kv, s, t + r)
    return s, data, act, kv, hashes


@pytest.mark.parametrize("t", POSITIONS)
def test_rows_match_numpy_and_do_not_depend_on_k(built, t):
    *_, hashes = run_rows(built, t)
    assert len(set(hashes)) == pa.ROWS
    assert hashes == HASHES.setdefault(t, hashes)  # 8 at once = 4 + 4 = 2 + 2 + 2 + 2 = one by one, bit for bit


def test_nothing_else_in_the_cache_is_written(built):
    k, t = built[0], 25
    s, data, _, kv, _ = run_rows(built, t)
    before = np.empty(s["kv_words"], np.int32)
    pa.fill_cache(before, s, data, t)
    changed = np.unique(np.flatnonzero(before != kv) % (pa.TMAX * 64) // 64)
    assert changed.min() == t and changed.max() == t + pa.ROWS - 1


@pytest.mark.parametrize("where", ["output", "key", "value"])
def test_verify_notices_a_wrong_value(built, where):
    k, t = built[0], 40
    s, data, act, kv, _ = run_rows(built, t)
    r = pa.ROWS - k
    pa.verify(act, kv, s, data, t, r)
    slot = (t + r) * 64
    if where == "output":
        act[s["AP"][0] + 7] ^= 0x00200020
    else:
        kv[slot + (3 if where == "key" else 35)] ^= 0x00200020
    with pytest.raises(ValueError):
        pa.verify(act, kv, s, data, t, r)


@pytest.mark.parametrize("shift", [-1, 1])
def test_verify_notices_a_wrong_mask(built, shift):
    """outputs computed with one cached position too few or too many are rejected"""
    k, t = built[0], 40
    s, data, act, kv, _ = run_rows(built, t)
    r = pa.ROWS - k
    out = pa.reference(kv, s, data, t, r, shift=shift)[0]
    pa.put_output(act, s, out)
    if shift == 1:  # the position after the last row holds NaN: look only at rows that have a later row
        if k == 1:
            return
    with pytest.raises(ValueError):
        pa.verify(act, kv, s, data, t, r)


def test_full_pass(tmp_path):
    """16 layers in one stream: every layer uses its own cache and regions; the check of the timed runs passes on it"""
    k, t = 8, 508
    _, streams, _ = pa.prepare(k, "full", [t])
    s = pa.shape(k, "full")
    data = pa.make_data(s, t)
    act, kv = np.empty(s["act_words"], np.int32), np.empty(s["kv_words"], np.int32)
    pa.fill_cache(kv, s, data, t)
    lane_run = host.build(tmp_path, "att_core.cc", "att_full", KR_K=k, KR_LAYERS=16, KR_LM=0)
    hashes = []
    for _ in range(2):  # the second time the cache holds the rows' own entries already, as in the timing runs
        pa.fill_act(act, s, data, t, 0)
        host.execute(streams[t], [act, kv], lane_run, pa.OBJ, k * 32)
        assert pa.verify(act, kv, s, data, t, 0) > 0.97
        hashes.append(pa.row_hashes(act, kv, s, t))
    assert hashes[0] == hashes[1]
