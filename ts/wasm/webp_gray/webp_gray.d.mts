// Hand-written binding for the Emscripten output (webp_gray.mjs); the module has no generated types.
export interface WebpGrayModule {
  HEAPU8: Uint8Array;
  _malloc(size: number): number;
  _free(pointer: number): void;
  // Returns a malloc'd width*height buffer, or 0 when the bytes are not a WebP (free with _free).
  _decode_gray(
    source: number,
    length: number,
    widthPointer: number,
    heightPointer: number,
  ): number;
}

// The build ignores wasmBinary; supply the bytes through instantiateWasm (Emscripten hook).
export default function createWebpGray(options: {
  instantiateWasm?: (
    imports: WebAssembly.Imports,
    receive: (instance: WebAssembly.Instance, module: WebAssembly.Module) => void,
  ) => object;
}): Promise<WebpGrayModule>;
