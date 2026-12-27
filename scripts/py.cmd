@echo off
rem Python in the NPU environment, from the project root: scripts\py.cmd -m ngpu.bench --engine baseline --set chat
setlocal
if not exist "%~dp0env.cmd" (echo copy scripts\env.example.cmd to scripts\env.cmd & exit /b 1)
call "%~dp0env.cmd"
cd /d "%~dp0.."
python %*
exit /b %ERRORLEVEL%
