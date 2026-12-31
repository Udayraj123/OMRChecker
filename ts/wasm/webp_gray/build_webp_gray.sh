#!/usr/bin/env bash
# Copyright (c) 2024-present Udayraj Deshmukh and other contributors
# SPDX-License-Identifier: MIT
# Rebuilds webp_gray.mjs / webp_gray.wasm from pinned inputs: libwebp 1.5.0 (source tarball checked by
# sha256, static, wasm32) plus decode_gray.c. emscripten must be 7.0.3 (the version jpeg_gray is pinned to).
# Needs: emcc, emcmake, emmake and cmake on PATH (emsdk: `source emsdk_env.sh`), curl, sha256sum.
# Set WEBP_BUILD_CACHE to keep the source between runs (default: a temp directory).
set -euo pipefail

WEBP_VERSION="1.5.0"
WEBP_SHA256="668c9aba45565e24c27e17f7aaf7060a399f7f31dba6c97a044e1feacb930f37"
EMSCRIPTEN_VERSION="7.0.3"

here="$(cd "$(dirname "$0")" && pwd)"
work="${WEBP_BUILD_CACHE:-$(mktemp -d)}"
mkdir -p "$work"

for tool in emcc emcmake emmake cmake curl sha256sum; do
  command -v "$tool" >/dev/null || { echo "missing tool: $tool (install emsdk and cmake)" >&2; exit 1; }
done
emscripten_found="$(emcc --version | head -n 1 | grep -o '[0-9][0-9.]*' | head -n 1)"
if [ "$emscripten_found" != "$EMSCRIPTEN_VERSION" ]; then
  echo "emscripten $EMSCRIPTEN_VERSION is pinned; found $emscripten_found" >&2
  exit 1
fi

tarball="$work/libwebp-$WEBP_VERSION.tar.gz"
if [ ! -f "$tarball" ] || ! echo "$WEBP_SHA256  $tarball" | sha256sum --check --status; then
  curl -fsSL -o "$tarball" "https://github.com/webmproject/libwebp/archive/refs/tags/v$WEBP_VERSION.tar.gz"
fi
echo "$WEBP_SHA256  $tarball" | sha256sum --check --status || {
  echo "libwebp checksum mismatch for $tarball" >&2
  exit 1
}

webp_src="$work/libwebp-$WEBP_VERSION"
build_dir="$work/build-libwebp-$WEBP_VERSION"
if [ ! -d "$webp_src" ]; then
  tar xzf "$tarball" -C "$work"
fi
emcmake cmake -S "$webp_src" -B "$build_dir" -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DWEBP_BUILD_ANIM_UTILS=OFF -DWEBP_BUILD_CWEBP=OFF -DWEBP_BUILD_DWEBP=OFF \
  -DWEBP_BUILD_GIF2WEBP=OFF -DWEBP_BUILD_IMG2WEBP=OFF -DWEBP_BUILD_VWEBP=OFF \
  -DWEBP_BUILD_WEBPINFO=OFF -DWEBP_BUILD_WEBPMUX=OFF -DWEBP_BUILD_EXTRAS=OFF \
  -DWEBP_BUILD_LIBWEBPMUX=OFF -DWEBP_BUILD_WEBP_JS=OFF >/dev/null
emmake make -C "$build_dir" -j"$(nproc 2>/dev/null || echo 4)" webp >/dev/null

emcc "$here/decode_gray.c" -I "$webp_src/src" "$build_dir/libwebp.a" -O2 \
  -sEXPORTED_FUNCTIONS=_decode_gray,_malloc,_free -sEXPORTED_RUNTIME_METHODS=HEAPU8 \
  -sALLOW_MEMORY_GROWTH=1 -sENVIRONMENT=web,node -sMODULARIZE=1 -sEXPORT_ES6=1 \
  -sEXPORT_NAME=createWebpGray -o "$here/webp_gray.mjs"
echo "built webp_gray.wasm: libwebp $WEBP_VERSION, emscripten $EMSCRIPTEN_VERSION"
