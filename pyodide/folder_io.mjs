/**
 * Browser folder adapters (mirrors ts/src/app/folder_source.ts).
 * Reads/writes stay in the tab; Python sees paths under MEMFS after mirror.
 */

/** @typedef {{ fileNames: () => Promise<string[]>, readFile: (name: string) => Promise<Uint8Array> }} FolderSource */
/** @typedef {{ exists: (name: string) => Promise<boolean>, appendText: (name: string, text: string) => Promise<void>, replaceText: (path: string, text: string) => Promise<void>, writeBytes: (path: string, bytes: Uint8Array) => Promise<void> }} FolderSink */

/**
 * @param {FileSystemDirectoryHandle} handle
 * @returns {FolderSource}
 */
export function folderSourceFromHandle(handle) {
  return {
    async fileNames() {
      const names = [];
      for await (const entry of handle.values()) {
        if (entry.kind === "file") names.push(entry.name);
      }
      return names;
    },
    async readFile(name) {
      const fileHandle = await handle.getFileHandle(name);
      const file = await fileHandle.getFile();
      return new Uint8Array(await file.arrayBuffer());
    },
  };
}

/**
 * @param {FileSystemDirectoryHandle} handle
 * @returns {FolderSink}
 */
export function folderSinkFromHandle(handle) {
  return {
    async exists(name) {
      try {
        await handle.getFileHandle(name);
        return true;
      } catch (error) {
        if (error instanceof DOMException && error.name === "NotFoundError") {
          return false;
        }
        throw error;
      }
    },
    async appendText(name, text) {
      const fileHandle = await handle.getFileHandle(name, { create: true });
      const existing = await fileHandle.getFile();
      const previous = existing.size > 0 ? await existing.text() : "";
      const writable = await fileHandle.createWritable();
      await writable.write(previous + text);
      await writable.close();
    },
    async replaceText(path, text) {
      const parts = path.split("/").filter(Boolean);
      const fileName = parts.pop();
      let dir = handle;
      for (const part of parts) {
        dir = await dir.getDirectoryHandle(part, { create: true });
      }
      const fileHandle = await dir.getFileHandle(fileName, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(text);
      await writable.close();
    },
    async writeBytes(path, bytes) {
      const parts = path.split("/").filter(Boolean);
      const fileName = parts.pop();
      let dir = handle;
      for (const part of parts) {
        dir = await dir.getDirectoryHandle(part, { create: true });
      }
      const fileHandle = await dir.getFileHandle(fileName, { create: true });
      const writable = await fileHandle.createWritable();
      await writable.write(bytes);
      await writable.close();
    },
  };
}

/**
 * Mirror a FolderSource (flat files) into Pyodide MEMFS under mountPath.
 * @param {import("pyodide").PyodideInterface} pyodide
 * @param {FolderSource} source
 * @param {string} mountPath e.g. "/input"
 */
export async function mirrorSourceToMemfs(pyodide, source, mountPath) {
  pyodide.FS.mkdirTree(mountPath);
  const names = await source.fileNames();
  for (const name of names) {
    const bytes = await source.readFile(name);
    pyodide.FS.writeFile(`${mountPath}/${name}`, bytes);
  }
  return names;
}

/**
 * Copy a MEMFS tree (files only, recursive) into a FolderSink using relative paths.
 * @param {import("pyodide").PyodideInterface} pyodide
 * @param {string} memfsRoot
 * @param {FolderSink} sink
 */
export async function flushMemfsToSink(pyodide, memfsRoot, sink) {
  const walk = (dirPath, relPrefix) => {
    const entries = pyodide.FS.readdir(dirPath).filter(
      (name) => name !== "." && name !== "..",
    );
    const files = [];
    for (const name of entries) {
      const full = `${dirPath}/${name}`;
      const rel = relPrefix ? `${relPrefix}/${name}` : name;
      const stat = pyodide.FS.stat(full);
      if (pyodide.FS.isDir(stat.mode)) {
        files.push(...walk(full, rel));
      } else {
        files.push({ full, rel });
      }
    }
    return files;
  };
  for (const { full, rel } of walk(memfsRoot, "")) {
    const data = pyodide.FS.readFile(full);
    if (rel.endsWith(".csv") || rel.endsWith(".json") || rel.endsWith(".txt")) {
      const text = new TextDecoder().decode(data);
      await sink.replaceText(rel, text);
    } else {
      await sink.writeBytes(rel, data);
    }
  }
}
