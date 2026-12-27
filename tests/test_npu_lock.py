"""one NPU user at a time (ngpu/npu_lock.py) and the kernel build of ngpu/head.py. No NPU"""
import os
import subprocess
import sys
import types

import pytest

from ngpu import head as H
from ngpu import npu_lock

ROOT = npu_lock.ROOT
IDLE = "AIE Partitions\n  No hardware contexts running on device\n"
RUNNING = "AIE Partitions\n  Partition Index: 0\n    Columns: [0, 1, 2, 3]\n    HW Contexts:\n      |PID |Ctx ID |\n"


def smi(text):
    return lambda *a, **k: types.SimpleNamespace(stdout=text, returncode=0)


def test_second_process_is_refused():
    name = f"Local\\ngpu-test-{os.getpid()}"
    npu_lock.acquire(name, run=smi(IDLE))
    npu_lock.acquire(name, run=smi(IDLE))  # this process already has it
    code = ("from ngpu import npu_lock as n\n"
            f"try: n.acquire({name!r}, run=lambda *a, **k: type('R', (), dict(stdout=''))())\n"
            "except n.NPUBusy as e: print(e); raise SystemExit(2)")
    r = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 2 and "NOT STARTED" in r.stdout


def test_running_context_is_refused(tmp_path):
    tool = tmp_path / "xrt-smi.exe"
    tool.write_bytes(b"")
    with pytest.raises(npu_lock.NPUBusy, match="hardware context"):
        npu_lock.acquire(f"Local\\ngpu-test-a-{os.getpid()}", str(tool), smi(RUNNING))
    npu_lock.acquire(f"Local\\ngpu-test-b-{os.getpid()}", str(tool), smi(IDLE))


def test_missing_tool_is_skipped(tmp_path):
    npu_lock.acquire(f"Local\\ngpu-test-c-{os.getpid()}", str(tmp_path / "none.exe"), smi(RUNNING))


def busy():
    raise npu_lock.NPUBusy("NOT STARTED: taken")


def test_bench_exits_2(monkeypatch):
    from ngpu import bench
    monkeypatch.setenv("PHOENIX_NPU_LLM_HOME", "x")
    monkeypatch.setattr(npu_lock, "acquire", busy)
    assert bench.main(["--engine", "ours", "--set", "chat"]) == 2


def test_krow_engine_exits_2(monkeypatch):
    sys.path.append(os.path.join(ROOT, "engine"))
    import krow_engine
    monkeypatch.setattr(npu_lock, "acquire", busy)
    monkeypatch.setattr(krow_engine, "Engine", lambda *a, **k: pytest.fail("opened"))
    monkeypatch.setattr(krow_engine.pc, "avail_gb", lambda: 16.0)
    said = []

    def stop(code, msg):
        said.append((code, msg))
        raise SystemExit(code)

    monkeypatch.setattr(krow_engine.pc, "stop", stop)
    with pytest.raises(SystemExit):
        krow_engine.child(types.SimpleNamespace(), [8])
    assert said == [(2, "NOT STARTED: taken")]


class Proc:
    pid = 0

    def __init__(self, cmd, cwd, hang):
        self.hang, self.returncode = hang, 0
        with open(cmd[-1]) as f:
            out = f.read().split('/Fe:"')[1].split('"')[0]
        self.out = out
        with open(out, "w") as f:
            f.write("dll")

    def communicate(self, timeout=None):
        if self.hang and timeout:
            raise subprocess.TimeoutExpired("cl", timeout)
        return "", ""

    def kill(self):
        pass


@pytest.mark.parametrize("hang", [False, True])
def test_kernel_is_built_aside(monkeypatch, tmp_path, hang):
    made = []
    monkeypatch.setattr(H, "WORK", str(tmp_path))
    monkeypatch.setattr(H.shutil, "which", lambda n: "cl")
    monkeypatch.setattr(H.subprocess, "Popen", lambda cmd, cwd=None, **k: made.append(Proc(cmd, cwd, hang)) or made[-1])
    monkeypatch.setattr(H.subprocess, "run", lambda *a, **k: None)  # taskkill
    dll = H.build_kernel()
    assert made[0].out != str(dll)
    finals = [n for n in os.listdir(tmp_path) if n.endswith(".dll") and ".tmp" not in n]
    assert (dll is None and not finals) if hang else (os.path.basename(dll) in finals)


@pytest.mark.parametrize("f,bw,want", [(True, True, True), (True, False, False), (False, True, False)])
def test_avx512_needs_f_and_bw(monkeypatch, f, bw, want):
    monkeypatch.setattr(H, "cpu_features", lambda: {"AVX512F": f, "AVX512BW": bw})
    assert H.cpu_has_avx512() is want
