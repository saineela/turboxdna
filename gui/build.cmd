@echo off
rem Builds gui\turboxdna.exe with MSVC.
setlocal
cd /d "%~dp0"
where cl >nul 2>nul || call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat" >nul
cl /nologo /O2 /EHsc /MT /W3 turboxdna.cpp /Fe:turboxdna.exe /link /SUBSYSTEM:WINDOWS /MANIFEST:EMBED
if errorlevel 1 exit /b 1
del turboxdna.obj
