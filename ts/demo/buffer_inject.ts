// csv-parse reads Buffer at load time; the browser has no Buffer global, so esbuild injects this one.
export { Buffer } from "buffer";
