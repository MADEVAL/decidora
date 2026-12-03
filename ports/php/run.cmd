@echo off
REM Xdebug makes pure-PHP inference ~10x slower. JIT keeps a forward pass under a second.
REM Builds kernel.dll on first run when zig is installed (optional C accelerator).
REM ext-ffi + OpenBLAS is optional; set DECIDORA_BLAS=none to force the pure-PHP matmul,
REM DECIDORA_KERNEL=none to skip the C kernel.
setlocal
cd /d "%~dp0"

if not exist kernel.dll (
    where zig >nul 2>nul && call build-kernel.cmd
)

php -d xdebug.mode=off ^
    -d ffi.enable=1 ^
    -d opcache.enable_cli=1 ^
    -d opcache.jit_buffer_size=64M ^
    -d opcache.jit=1255 ^
    -d memory_limit=512M ^
    example.php %*
