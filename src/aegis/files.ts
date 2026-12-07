/** Host file bridge. A program permit is not enough: the host must grant a root. */

const HOST_CAP = 64 * 1024 * 1024;

type Stats = { isDirectory(): boolean; isFile(): boolean; size: number };

type Fs = {
  readFileSync: (path: string) => Uint8Array;
  writeFileSync: (path: string, data: Uint8Array) => void;
  realpathSync: (path: string) => string;
  statSync: (path: string) => Stats;
  existsSync: (path: string) => boolean;
};

type PathApi = {
  resolve: (...parts: string[]) => string;
  relative: (from: string, to: string) => string;
  dirname: (path: string) => string;
  basename: (path: string) => string;
  join: (...parts: string[]) => string;
  isAbsolute: (path: string) => boolean;
};

type HostProcess = {
  versions?: { node?: string };
  getBuiltinModule?: (id: string) => Fs | PathApi;
};

export type FileGrant = { root: string; maxBytes: number };

let grant: FileGrant | null = null;

function hostProcess(): HostProcess | null {
  const proc = (globalThis as { process?: HostProcess }).process;
  if (!proc?.versions?.node || typeof proc.getBuiltinModule !== "function") return null;
  return proc;
}

function nodeFs(): Fs | null {
  const proc = hostProcess();
  return proc ? (proc.getBuiltinModule!("node:fs") as Fs) : null;
}

function nodePath(): PathApi | null {
  const proc = hostProcess();
  return proc ? (proc.getBuiltinModule!("node:path") as PathApi) : null;
}

export function filesGranted(): boolean {
  return grant !== null;
}

export function fileGrant(): FileGrant | null {
  return grant;
}

export function grantFiles(root: string, maxBytes = 1_048_576): FileGrant {
  const fs = nodeFs();
  const path = nodePath();
  if (!fs || !path) throw new Error("this host has no file bridge");
  if (!Number.isInteger(maxBytes) || maxBytes < 1 || maxBytes > HOST_CAP) {
    throw new Error("file grant is over the host cap");
  }
  const real = fs.realpathSync(root);
  const st = fs.statSync(real);
  if (!st.isDirectory()) throw new Error("file root must be a directory");
  grant = { root: real, maxBytes };
  return grant;
}

export function revokeFiles() {
  grant = null;
}

function requireGrant(): { fs: Fs; path: PathApi; grant: FileGrant } {
  const fs = nodeFs();
  const path = nodePath();
  if (!fs || !path || !grant) throw new Error("files are sealed by the host");
  return { fs, path, grant };
}

function resolveInside(userPath: string): string {
  const { fs, path, grant: root } = requireGrant();
  if (typeof userPath !== "string" || userPath.length === 0 || userPath.length > 4096) {
    throw new Error("path rejected");
  }
  if (userPath.includes("\0")) throw new Error("path rejected");
  const stripped = userPath.replace(/^[/\\]+/, "");
  if (stripped.length === 0 || stripped.split(/[/\\]/).some((part) => part === "..")) {
    throw new Error("path escapes the file root");
  }
  const full = path.resolve(root.root, stripped);
  const rel = path.relative(root.root, full);
  if (rel.startsWith("..") || path.isAbsolute(rel)) throw new Error("path escapes the file root");
  if (fs.existsSync(full)) {
    const real = fs.realpathSync(full);
    const relReal = path.relative(root.root, real);
    if (relReal.startsWith("..") || path.isAbsolute(relReal)) throw new Error("path escapes the file root");
    return real;
  }
  const parent = path.dirname(full);
  if (!fs.existsSync(parent)) throw new Error("directory is missing");
  const realParent = fs.realpathSync(parent);
  const relParent = path.relative(root.root, realParent);
  if (relParent.startsWith("..") || path.isAbsolute(relParent)) throw new Error("path escapes the file root");
  return path.join(realParent, path.basename(full));
}

export function readBytes(userPath: string): Uint8Array {
  const { fs, grant: root } = requireGrant();
  const full = resolveInside(userPath);
  const st = fs.statSync(full);
  if (!st.isFile()) throw new Error("not a file");
  if (st.size > root.maxBytes) throw new Error("file is over the size cap");
  const data = fs.readFileSync(full);
  if (data.byteLength > root.maxBytes) throw new Error("file is over the size cap");
  return new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
}

export function writeBytes(userPath: string, data: Uint8Array) {
  const { fs, grant: root } = requireGrant();
  if (data.byteLength > root.maxBytes) throw new Error("file is over the size cap");
  const full = resolveInside(userPath);
  fs.writeFileSync(full, data);
}

export function readText(userPath: string): string {
  const data = readBytes(userPath);
  try {
    return new TextDecoder("utf-8", { fatal: true }).decode(data);
  } catch {
    throw new Error("file is not utf-8 text");
  }
}

export function writeText(userPath: string, text: string) {
  writeBytes(userPath, new TextEncoder().encode(text));
}
