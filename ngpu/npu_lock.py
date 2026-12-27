"""One NPU user at a time. acquire() before the NPU is opened: a named mutex held until this process ends (Windows frees it
however the process ends), then xrt-smi's list of hardware contexts, which also shows programs that do not take the mutex."""
import ctypes
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "Global\\ngpu-npu"
XRT_SMI = os.path.join(os.environ.get("SystemRoot", r"C:\Windows"), "System32", "AMD", "xrt-smi.exe")
_held = {}


class NPUBusy(Exception):
    """exit code 2"""


def acquire(name=NAME, smi=XRT_SMI, run=subprocess.run):
    if name in _held:
        return
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateMutexW.restype = ctypes.c_void_p
    k32.CreateMutexW.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_wchar_p]
    k32.CloseHandle.argtypes = [ctypes.c_void_p]
    handle = k32.CreateMutexW(None, False, name)
    err = ctypes.get_last_error()
    if not handle or err == 183:  # ERROR_ALREADY_EXISTS; no handle: another account holds it
        if handle:
            k32.CloseHandle(handle)
        raise NPUBusy("NOT STARTED, the NPU was not opened: another chat, benchmark or engine run of this project is using it. "
                      "Close it and run again.")
    try:
        if os.path.exists(smi):
            try:
                text = run([smi, "examine", "-r", "aie-partitions"], capture_output=True, text=True, timeout=60).stdout
            except (OSError, subprocess.TimeoutExpired) as e:
                raise NPUBusy(f"NOT STARTED, the NPU was not opened: xrt-smi did not answer ({e}).") from e
            if "No hardware contexts running" not in text and ("HW Contexts" in text or "Partition Index" in text):
                raise NPUBusy("NOT STARTED, the NPU was not opened: xrt-smi shows a running hardware context, so another program "
                              "is using the NPU. Close it and run again.")
    except NPUBusy:
        k32.CloseHandle(handle)
        raise
    _held[name] = handle
