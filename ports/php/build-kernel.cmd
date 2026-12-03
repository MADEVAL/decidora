@echo off
REM Build the optional C kernel for the Decidora PHP port.
REM Needs a C compiler; zig (https://ziglang.org) is the smallest one that works
REM on Windows without Visual Studio. Any of these work too:
REM   clang -O3 -shared -o kernel.dll kernel.c
REM   cl /O2 /LD kernel.c
setlocal
cd /d "%~dp0"

where zig >nul 2>nul
if errorlevel 1 (
    echo zig not found. Install it or build kernel.dll with clang/cl.
    exit /b 1
)

zig cc -O3 -shared -o kernel.dll kernel.c
if errorlevel 1 (
    echo build failed
    exit /b 1
)
echo built kernel.dll
