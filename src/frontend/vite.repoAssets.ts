/**
 * Serve monorepo paths needed by Grade (samples, pyodide worker/runtime, fixtures).
 */
import {
  createReadStream,
  existsSync,
  statSync,
} from 'node:fs';
import type { IncomingMessage, ServerResponse } from 'node:http';
import path from 'node:path';
import type { Connect, Plugin } from 'vite';

// Do not mount bare `src/` here: Vite already serves frontend modules under
// `/src/*.tsx`. Python sources ship inside `pyodide/src_bundle.zip`.
const ALLOWED_PREFIXES = [
  'pyodide/',
  'samples/',
  'ts/fixtures/',
] as const;

const TYPES: Record<string, string> = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.wasm': 'application/wasm',
  '.zip': 'application/zip',
  '.whl': 'application/octet-stream',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.webp': 'image/webp',
  '.csv': 'text/csv; charset=utf-8',
};

function blocked(relPosix: string): boolean {
  return (
    relPosix.includes('/node_modules/') ||
    relPosix.startsWith('pyodide/node_modules/') ||
    relPosix.includes('/.') ||
    relPosix.startsWith('.')
  );
}

function isInsideRepo(repoRoot: string, absolutePath: string): boolean {
  const root = path.resolve(repoRoot);
  const candidate = path.resolve(absolutePath);
  return candidate === root || candidate.startsWith(`${root}${path.sep}`);
}

function mountRepoAssets(
  middlewares: Connect.Server,
  repoRoot: string,
): void {
  middlewares.use(
    (
      req: IncomingMessage,
      res: ServerResponse,
      next: Connect.NextFunction,
    ) => {
      const raw = req.url?.split('?')[0] ?? '';
      let pathname: string;
      try {
        pathname = decodeURIComponent(raw).replace(/^\//, '');
      } catch {
        res.statusCode = 400;
        res.end('Bad path');
        return;
      }
      if (!ALLOWED_PREFIXES.some((prefix) => pathname.startsWith(prefix))) {
        next();
        return;
      }
      if (blocked(pathname)) {
        res.statusCode = 403;
        res.end('Forbidden');
        return;
      }
      const abs = path.resolve(repoRoot, pathname);
      if (!isInsideRepo(repoRoot, abs) || !existsSync(abs) || !statSync(abs).isFile()) {
        res.statusCode = 404;
        res.end('Not found');
        return;
      }
      const type =
        TYPES[path.extname(abs).toLowerCase()] || 'application/octet-stream';
      res.setHeader('Content-Type', type);
      res.setHeader('Cache-Control', 'no-store');
      createReadStream(abs).pipe(res);
    },
  );
}

export function repoAssetsPlugin(repoRoot: string): Plugin {
  return {
    name: 'omr-repo-assets',
    configureServer(server) {
      mountRepoAssets(server.middlewares, repoRoot);
    },
    configurePreviewServer(server) {
      mountRepoAssets(server.middlewares, repoRoot);
    },
  };
}
