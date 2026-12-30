#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# Rebuilds jpeg_gray.mjs / jpeg_gray.wasm (decode_gray and decode_rgb) from pinned inputs:
#   - libjpeg-turbo 3.1.2 (the version cv2 5.1.0 bundles), source tarball checked by sha256,
#   - emscripten 7.0.3 (checked with `emcc --version`), built with SIMD off (WebAssembly has no libjpeg
#     SIMD path). Output matches cv2 on the colour samples (src/runtime/jpeg_gray.test.ts).
# Needs: emcc, emcmake and cmake on PATH (emsdk: `source emsdk_env.sh`), curl, sha256sum.
# Set JPEG_BUILD_CACHE to keep the source between runs (default: a temp directory).
set -euo pipefail

LIBJPEG_VERSION="3.1.2"
LIBJPEG_SHA256="560f6338b547544c4f9721b18d8b87685d433ec78b3c644c70d77adad22c55e6"
EMSCRIPTEN_VERSION="7.0.3"

here="$(cd "$(dirname "$0")" && pwd)"
work="${JPEG_BUILD_CACHE:-$(mktemp -d)}"
mkdir -p "$work"

for tool in emcc emcmake cmake curl sha256sum; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool (install emsdk and cmake)" >&2; exit 1; }
done
emscripten_found="$(emcc --version | head -n 1 | grep -o '[0-9][0-9.]*' | head -n 1)"
if [ "$emscripten_found" != "$EMSCRIPTEN_VERSION" ]; then
  echo "emscripten $EMSCRIPTEN_VERSION is pinned; found $emscripten_found" >&2
  exit 1
fi

tarball="$work/libjpeg-turbo-$LIBJPEG_VERSION.tar.gz"
if [ ! -f "$tarball" ] || ! echo "$LIBJPEG_SHA256  $tarball" | sha256sum --check --status; then
  curl -fsSL -o "$tarball" "https://github.com/libjpeg-turbo/libjpeg-turbo/archive/refs/tags/$LIBJPEG_VERSION.tar.gz"
fi
echo "$LIBJPEG_SHA256  $tarball" | sha256sum --check --status || {
  echo "libjpeg-turbo checksum mismatch for $tarball" >&2
  exit 1
}

source_dir="$work/libjpeg-turbo-$LIBJPEG_VERSION"
build_dir="$work/build-libjpeg-$LIBJPEG_VERSION"
if [ ! -d "$source_dir" ]; then
  tar xzf "$tarball" -C "$work"
fi
emcmake cmake -S "$source_dir" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DWITH_SIMD=OFF \
  -DENABLE_SHARED=OFF -DENABLE_STATIC=ON -DWITH_TURBOJPEG=OFF -DWITH_JPEG8=OFF \
  -DWITH_ARITH_ENC=ON -DWITH_ARITH_DEC=ON >/dev/null
cmake --build "$build_dir" --target jpeg-static -j "$(nproc 2>/dev/null || echo 4)" >/dev/null

emcc "$here/decode_gray.c" -I "$build_dir" -I "$source_dir/src" "$build_dir/libjpeg.a" -O2 \
  -sEXPORTED_FUNCTIONS=_decode_gray,_decode_rgb,_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8 \
  -sALLOW_MEMORY_GROWTH=1 -sENVIRONMENT=web,node -sMODULARIZE=1 -sEXPORT_ES6=1 \
  -sEXPORT_NAME=createJpegGray -o "$here/jpeg_gray.mjs"
echo "built jpeg_gray.wasm: libjpeg-turbo $LIBJPEG_VERSION, emscripten $EMSCRIPTEN_VERSION"
