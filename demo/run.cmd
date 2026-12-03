@echo off
setlocal
set "HERE=%~dp0"
set "DECIDORA_BLAS=none"
set "DECIDORA_KERNEL=none"
php ^
  -d xdebug.mode=off ^
  -d ffi.enable=0 ^
  -d opcache.enable_cli=1 ^
  -d opcache.jit_buffer_size=64M ^
  -d opcache.jit=1255 ^
  -d memory_limit=512M ^
  -S 127.0.0.1:8082 ^
  -t "%HERE%public"
endlocal
