@echo off
setlocal EnableExtensions

rem ---------------------------------------------------------------------------
rem Build NInfer on Windows - a thin wrapper around scripts\build.ps1 so you can
rem build from a plain cmd window or by double-clicking, with no Developer Prompt.
rem build.ps1 picks the toolchain this project requires: VS 2022 (MSVC 14.4x) +
rem CUDA 12.8 + Ninja. VS 2026 will NOT work (its MSVC 14.50 is rejected by CUDA
rem 12.8), and build.ps1 fails loudly if it is the one that wins on PATH.
rem
rem Common invocations:
rem   build.bat                          configure + build everything (server + cli)
rem   build.bat -Target ninfer-serve     build just the server
rem   build.bat -Target ninfer           build just the CLI
rem   build.bat -Target ninfer,ninfer-serve   build both
rem   build.bat -Clean                   delete the build tree first, then build
rem   build.bat -Test                    build, then run the test suite
rem   build.bat -Package                 build, then make the release archive
rem   build.bat -Benchmarks              also build bench\
rem
rem All arguments are passed straight through to build.ps1, so any of its
rem switches (-Arch 86, -BuildDir, ...) work unchanged.
rem
rem NOTE: you cannot rebuild the server while it is running - a live
rem ninfer-serve.exe holds the output file and the final link fails with
rem LNK1104. Stop the server first if the only thing changing is the server.
rem ---------------------------------------------------------------------------

powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0build.ps1" %*

set "RESULT=%ERRORLEVEL%"

rem Double-clicked: keep the window open so the result can be read.
setlocal EnableDelayedExpansion
set "CALLER=!cmdcmdline:"=!"
if "%~1"=="" if not "!CALLER:%~f0=!"=="!CALLER!" (
    echo.
    if "%RESULT%"=="0" (echo Build finished.) else (echo Build FAILED: the reason is above.)
    pause
)
exit /b %RESULT%
