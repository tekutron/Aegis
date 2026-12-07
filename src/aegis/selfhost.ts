import { createHash } from "node:crypto";
import { execFileSync, spawnSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, writeFileSync, mkdtempSync, copyFileSync, renameSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { emitNativeSeed } from "./nemit.ts";

const here = dirname(fileURLToPath(import.meta.url));
export const COMPILER_SOURCE_PATH = join(here, "selfhost.aegis");
export const PRELUDE_PATH = join(here, "selfhost-prelude.txt");

export function compilerSource(): string {
  return readFileSync(COMPILER_SOURCE_PATH, "utf8");
}

let lastError = "";

export function selfhostError(): string {
  return lastError;
}

function stage1(source: string): string | null {
  const hash = createHash("sha256").update(source).digest("hex").slice(0, 16);
  const dir = join(tmpdir(), `aegis-selfhost-${hash}`);
  const bin = join(dir, "cc");
  if (existsSync(bin)) return bin;
  const previous = process.env.AEGIS_NATIVE_SEED;
  process.env.AEGIS_NATIVE_SEED = "1";
  const code = emitNativeSeed(source);
  if (previous === undefined) delete process.env.AEGIS_NATIVE_SEED;
  else process.env.AEGIS_NATIVE_SEED = previous;
  if (!code) {
    lastError = "the bootstrap compiler could not lower the Aegis compiler";
    return null;
  }
  mkdirSync(dir, { recursive: true });
  const file = join(dir, "cc.c");
  writeFileSync(file, code);
  const tmpBin = `${bin}.${process.pid}`;
  try {
    execFileSync("gcc", ["-O2", "-std=c11", "-o", tmpBin, file, "-lm"], { stdio: "pipe" });
    renameSync(tmpBin, bin);
  } catch (err) {
    lastError = err instanceof Error ? err.message : "bootstrap gcc failed";
    return null;
  }
  return bin;
}

export function emitSelf(source: string): string | null {
  const compiler = compilerSource();
  const bin = stage1(compiler);
  if (!bin) return null;
  const dir = mkdtempSync(join(tmpdir(), "aegis-cc-"));
  writeFileSync(join(dir, "input.aeg"), source.endsWith("\n") ? source : source + "\n");
  copyFileSync(PRELUDE_PATH, join(dir, "prelude.txt"));
  const ran = spawnSync(bin, [dir, "8000000"], { encoding: "utf8" });
  if (ran.status !== 0) {
    lastError = (ran.stderr ?? "").trim() || "the self-hosted compiler rejected the program";
    return null;
  }
  return ran.stdout ?? "";
}

export function emitNative(source: string): string | null {
  if (process.env.AEGIS_NATIVE_SEED === "1") return emitNativeSeed(source);
  return emitSelf(source);
}

export { emitNativeSeed };
