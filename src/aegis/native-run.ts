import { fileGrant } from "./files.ts";
import { emitNative } from "./selfhost.ts";

type Spawn = {
  execFileSync: (cmd: string, args: string[], opts: { encoding: "utf8"; stdio?: "pipe" }) => string;
  spawnSync: (
    cmd: string,
    args: string[],
    opts: { encoding: "utf8" },
  ) => { status: number | null; stdout: string; stderr: string };
};

type Fs = {
  mkdtempSync: (prefix: string) => string;
  writeFileSync: (path: string, data: string) => void;
  realpathSync: (path: string) => string;
};

type Os = { tmpdir: () => string };
type Path = { join: (...p: string[]) => string };

export type NativeRun = {
  ok: boolean;
  lines: string[];
  steps: number;
  error?: { message: string; line: number; col: number };
};

function builtin<T>(name: string): T | null {
  const proc = (globalThis as { process?: { versions?: { node?: string }; getBuiltinModule?: (id: string) => T } }).process;
  if (!proc?.versions?.node || typeof proc.getBuiltinModule !== "function") return null;
  try {
    return proc.getBuiltinModule(name);
  } catch {
    return null;
  }
}

export function nativeAvailable(): boolean {
  return builtin<Spawn>("node:child_process") !== null;
}

export function runNative(source: string, flags: string[] = ["-O2", "-fopenmp"]): NativeRun | null {
  const code = emitNative(source);
  if (code === null) return null;
  const child = builtin<Spawn>("node:child_process");
  const fs = builtin<Fs>("node:fs");
  const os = builtin<Os>("node:os");
  const path = builtin<Path>("node:path");
  if (!child || !fs || !os || !path) return null;
  const dir = fs.mkdtempSync(path.join(os.tmpdir(), "aegis-native-"));
  const file = path.join(dir, "prog.c");
  const bin = path.join(dir, "prog");
  fs.writeFileSync(file, code);
  try {
    child.execFileSync("gcc", [...flags, "-std=c11", "-o", bin, file, "-lm"], {
      encoding: "utf8",
      stdio: "pipe",
    });
  } catch {
    return {
      ok: false,
      lines: [],
      steps: 0,
      error: { message: "native compile failed", line: 1, col: 1 },
    };
  }
  const grant = fileGrant();
  const args = grant ? [grant.root, String(grant.maxBytes)] : [];
  const ran = child.spawnSync(bin, args, { encoding: "utf8" });
  const parsed = parseFail(ran.stderr ?? "");
  if (ran.status === 0) return { ok: true, lines: splitLines(ran.stdout ?? ""), steps: parsed.steps };
  return {
    ok: false,
    lines: splitLines(ran.stdout ?? ""),
    steps: parsed.steps,
    error: { message: parsed.message, line: parsed.line, col: parsed.col },
  };
}

function splitLines(text: string): string[] {
  if (!text) return [];
  const lines = text.split("\n");
  if (lines.length && lines[lines.length - 1] === "") lines.pop();
  return lines;
}

function parseFail(stderr: string): { message: string; line: number; col: number; steps: number } {
  let message = "native program failed";
  let line = 1;
  let col = 1;
  let steps = 0;
  for (const row of stderr.split("\n")) {
    if (row.startsWith("##steps\t")) {
      steps = Number(row.slice(8)) || 0;
      continue;
    }
    const parts = row.split("\t");
    if (parts.length >= 3 && /^\d+$/.test(parts[0]) && /^\d+$/.test(parts[1])) {
      line = Number(parts[0]);
      col = Number(parts[1]);
      message = parts.slice(2).join("\t");
    }
  }
  return { message, line, col, steps };
}
