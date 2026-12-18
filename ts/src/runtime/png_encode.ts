// Copyright (c) 2024-present Udayraj Deshmukh and other contributors
// SPDX-License-Identifier: MIT

// Encodes a grey zone as a PNG for the text readers (zxing-wasm and tesseract.js take encoded images).
// Dependency-free so the browser bundle does not pull in Node built-ins. The deflate stream uses
// stored (uncompressed) blocks: larger than zlib output, but exact and fast for one zone.

const SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];
const MAX_STORED_BLOCK = 65535;

const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let n = 0; n < 256; n++) {
    let c = n;
    for (let k = 0; k < 8; k++) {
      c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
    }
    table[n] = c >>> 0;
  }
  return table;
})();

function crc32(bytes: Uint8Array): number {
  let crc = 0xffffffff;
  for (const byte of bytes) {
    crc = (CRC_TABLE[(crc ^ byte) & 0xff] ?? 0) ^ (crc >>> 8);
  }
  return (crc ^ 0xffffffff) >>> 0;
}

function adler32(bytes: Uint8Array): number {
  let a = 1;
  let b = 0;
  for (const byte of bytes) {
    a = (a + byte) % 65521;
    b = (b + a) % 65521;
  }
  return ((b << 16) | a) >>> 0;
}

// Scanlines with filter type 0, the form zlib wraps in the IDAT stream.
function scanlines(width: number, height: number, grey: Uint8Array): Uint8Array {
  const out = new Uint8Array((width + 1) * height);
  for (let row = 0; row < height; row++) {
    out.set(grey.subarray(row * width, (row + 1) * width), row * (width + 1) + 1);
  }
  return out;
}

// zlib stream (header, stored blocks, Adler-32) around the raw bytes.
function zlibStored(raw: Uint8Array): Uint8Array {
  const blocks = Math.max(1, Math.ceil(raw.length / MAX_STORED_BLOCK));
  const out = new Uint8Array(2 + raw.length + blocks * 5 + 4);
  const view = new DataView(out.buffer);
  out[0] = 0x78;
  out[1] = 0x01;
  let position = 2;
  for (let block = 0; block < blocks; block++) {
    const start = block * MAX_STORED_BLOCK;
    const end = Math.min(raw.length, start + MAX_STORED_BLOCK);
    const length = end - start;
    out[position] = block === blocks - 1 ? 1 : 0;
    view.setUint16(position + 1, length, true);
    view.setUint16(position + 3, ~length & 0xffff, true);
    out.set(raw.subarray(start, end), position + 5);
    position += 5 + length;
  }
  view.setUint32(position, adler32(raw), false);
  return out;
}

function chunk(type: string, data: Uint8Array): Uint8Array {
  const out = new Uint8Array(12 + data.length);
  const view = new DataView(out.buffer);
  view.setUint32(0, data.length, false);
  for (let index = 0; index < 4; index++) {
    out[4 + index] = type.charCodeAt(index);
  }
  out.set(data, 8);
  view.setUint32(8 + data.length, crc32(out.subarray(4, 8 + data.length)), false);
  return out;
}

// grey: width*height bytes, row-major. Returns a grey (colour type 0, 8-bit) PNG.
export function encodeGrayPng(
  width: number,
  height: number,
  grey: Uint8Array,
): Uint8Array {
  if (grey.length !== width * height) {
    throw new Error(`grey buffer has ${grey.length} bytes for ${width}x${height}`);
  }
  const header = new Uint8Array(13);
  const headerView = new DataView(header.buffer);
  headerView.setUint32(0, width, false);
  headerView.setUint32(4, height, false);
  header[8] = 8; // bit depth
  header[9] = 0; // colour type: grey
  const parts = [
    Uint8Array.from(SIGNATURE),
    chunk("IHDR", header),
    chunk("IDAT", zlibStored(scanlines(width, height, grey))),
    chunk("IEND", new Uint8Array(0)),
  ];
  const total = parts.reduce((sum, part) => sum + part.length, 0);
  const png = new Uint8Array(total);
  let offset = 0;
  for (const part of parts) {
    png.set(part, offset);
    offset += part.length;
  }
  return png;
}
