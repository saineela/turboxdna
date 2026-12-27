import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "kernels"))
import probe_common as pc  # noqa: E402

# a line of the faulted MAC probe: a register read inside a bundle with other operations
READ = "      7e: 77 28 3b \tlda.tm\tr17, [p1];\t\tvst\twh0, [p7, #0x20];\t\tmov\tp1, p2\n"
PLAIN = "      e: b5 76 \tlda\tr1, [p0], #64;\t\tst\tp6, [sp, #-32]\n"


def test_register_access_is_found():
    assert pc.register_accesses(PLAIN + READ) == [READ.strip()]
    assert pc.register_accesses("  14: st.tm r0, [p0];  movxm p1, #0x1\n")


def test_plain_code_passes():
    assert pc.register_accesses(PLAIN) == []


def make_build(tmp_path, monkeypatch, disassembly, objects=("k.o",)):
    (tmp_path / "input_with_addresses.mlir").write_text('} {link_files = ["k.o"], stack_size = 2048 : i32}')
    for o in objects:
        (tmp_path / o).write_bytes(b"")
    monkeypatch.setattr(pc, "disassemble", lambda path: disassembly)
    return type("Kernel", (), dict(xclbin_path=str(tmp_path / "final.xclbin")))


@pytest.mark.parametrize("disassembly,objects,bad", [(PLAIN, ("k.o",), 0), (READ, ("k.o",), 1), (PLAIN, (), 1)])
def test_check_cores(tmp_path, monkeypatch, disassembly, objects, bad):
    assert len(pc.check_cores(make_build(tmp_path, monkeypatch, disassembly, objects))) == bad
