#!/bin/bash
# Build cuda/colors.cu for JAX: colors.sh JAX_INCLUDE_DIR OUTPUT.so [-DUNIFORM]
# -DUNIFORM is for color_uniform, the ablation without attention scores in the actor.
# JAX_INCLUDE_DIR is jax.ffi.include_dir(). Training uses the libraries named by
# COLORS_CUDA. The ablation keeps attention in the critic: COLORS_CUDA=uniform.so:colors.so.
set -euo pipefail
cd "$(dirname "$0")"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
# Compilers on glibc 2.38 or later refer to a symbol that older runtime images lack.
cat > "$work/compat.c" <<'E'
unsigned long old(const char *, char **, int);
__asm__(".symver old,strtoul@GLIBC_2.2.5");
__attribute__((visibility("hidden"))) unsigned long __isoc23_strtoul(const char *s, char **e, int b) {
  return old(s, e, b);
}
E
gcc -O2 -fPIC -c "$work/compat.c" -o "$work/compat.o"
nvcc -O3 -use_fast_math -std=c++17 -arch=sm_86 -shared \
  -Xcompiler -fPIC,-static-libstdc++,-static-libgcc -Xlinker --exclude-libs,ALL \
  -diag-suppress 940,2473 -Xcompiler -w "-I$1" colors.cu "$work/compat.o" -o "$2" "${@:3}"
