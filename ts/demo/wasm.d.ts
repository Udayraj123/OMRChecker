// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// esbuild loads *.wasm imports as bytes (scripts/build_demo.mjs).
declare module "*.wasm" {
  const bytes: Uint8Array;
  export default bytes;
}
