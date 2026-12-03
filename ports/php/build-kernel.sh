#!/bin/sh
# Build the optional C kernel for the Decidora PHP port.
# Needs a C compiler; zig (https://ziglang.org) is the smallest portable option.
# Any of these work too:
#   clang -O3 -shared -fPIC -ldl -o libdecidora_kernel.so kernel.c
#   gcc   -O3 -shared -fPIC -ldl -o libdecidora_kernel.so kernel.c
set -eu
cd "$(dirname "$0")"

CC=${CC:-zig cc}
EXT=so
FLAGS="-O3 -shared -fPIC -ldl"
case "$(uname -s)" in
    Darwin) EXT=dylib; FLAGS="-O3 -dynamiclib -fPIC" ;;
esac

# shellcheck disable=SC2086
$CC $FLAGS -o "libdecidora_kernel.$EXT" kernel.c
echo "built libdecidora_kernel.$EXT"
