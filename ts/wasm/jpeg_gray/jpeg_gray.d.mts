// Hand-written binding for the Emscripten output (jpeg_gray.mjs); the module has no generated types.
export interface JpegGrayModule {
  HEAPU8: Uint8Array;
  _malloc(size: number): number;
  _free(pointer: number): void;
  // Returns a malloc'd width*height buffer, or 0 when the bytes are not a JPEG (free with _free).
  _decode_gray(
    source: number,
    length: number,
    widthPointer: number,
    heightPointer: number,
  ): number;
  // Same as _decode_gray, but width*height*3 RGB bytes (libjpeg colour conversion, cv2 IMREAD_COLOR).
  _decode_rgb(
    source: number,
    length: number,
    widthPointer: number,
    heightPointer: number,
  ): number;
}

// The build ignores wasmBinary; supply the bytes through instantiateWasm (Emscripten hook).
export default function createJpegGray(options: {
  instantiateWasm?: (
    imports: WebAssembly.Imports,
    receive: (instance: WebAssembly.Instance, module: WebAssembly.Module) => void,
  ) => object;
}): Promise<JpegGrayModule>;
