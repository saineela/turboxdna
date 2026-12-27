@echo off
rem Run a script in the NPU environment: scripts\run.cmd gen_run.py --model ... [args]
rem Runs from engine\ once it exists, else from the pinned upstream src\.
setlocal
if not exist "%~dp0env.cmd" (echo copy scripts\env.example.cmd to scripts\env.cmd & exit /b 1)
call "%~dp0env.cmd"
set "SRC=%~dp0..\engine"
if not exist "%SRC%\gen_run.py" set "SRC=%~dp0..\upstream\phoenix-npu-llm\src"
cd /d "%SRC%"
python %*
exit /b %ERRORLEVEL%
