/** Trace files may arrive gzipped, or already unzipped by the server. */

const GZIP_MAGIC = [0x1f, 0x8b] as const;

export async function decodeTraceText(data: ArrayBuffer): Promise<string> {
  const head = new Uint8Array(data, 0, Math.min(data.byteLength, GZIP_MAGIC.length));
  if (!GZIP_MAGIC.every((byte, index) => head[index] === byte)) {
    return new TextDecoder().decode(data);
  }
  const unzipped = new Blob([data])
    .stream()
    .pipeThrough(new DecompressionStream("gzip"));
  return new Response(unzipped).text();
}
