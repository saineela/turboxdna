@echo off
rem NGPU environment. Copy to scripts\env.cmd (git-ignored). Paths are relative to this file; only VCVARS is absolute.
for %%i in ("%~dp0..") do set "PHOENIX_NPU_LLM_HOME=%%~fi"
set "MLIR_AIE_DIR=%PHOENIX_NPU_LLM_HOME%\tools\mlir-aie"
set "VCVARS=C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
rem The AIE linker script does not quote paths, so the NPU compile cache must sit in a folder without spaces.
rem It is small; the packed weights (large) stay in the project.
set "NPU_CACHE_HOME=C:\ngpu-cache"
set "NPU_PACK_CACHE=%PHOENIX_NPU_LLM_HOME%\cache\packed"
set "HF_HOME=%PHOENIX_NPU_LLM_HOME%\cache\hf"
set "HF_HUB_DISABLE_TELEMETRY=1"
if not exist "%PHOENIX_NPU_LLM_HOME%\results" mkdir "%PHOENIX_NPU_LLM_HOME%\results"
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
rem keep the upstream checkout unmodified (no __pycache__)
set "PYTHONDONTWRITEBYTECODE=1"
set "PIP_NO_CACHE_DIR=1"
set "VSCMD_SKIP_SENDTELEMETRY=1"
rem vcvars64 looks for vswhere.exe on PATH
set "PATH=%PATH%;C:\Program Files (x86)\Microsoft Visual Studio\Installer"
call "%VCVARS%" >nul
if errorlevel 1 echo vcvars64 failed
set "CXX=cl"
set "VSLANG=1033"
call "%MLIR_AIE_DIR%\iron_env.cmd"
