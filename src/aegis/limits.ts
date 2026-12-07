import type { Stmt } from "./ast.ts";
import { AegisError } from "./errors.ts";

/** Defaults stay in force until a top-level permit raises one of them. */
export const DEFAULT_LIMITS = {
  steps: 8_000_000,
  lines: 400,
  depth: 200,
  range: 100_000,
  dim: 256,
  merges: 512,
};

/** A permit cannot remove the ceiling. These are the sandbox hard stops. */
export const LIMIT_CEILING = {
  steps: 100_000_000,
  lines: 100_000,
  depth: 2_000,
  range: 10_000_000,
  dim: 4_096,
  merges: 16_384,
};

export const EFFECT_PERMITS = ["clock", "entropy", "files", "foreign"] as const;
export const CAP_PERMITS = ["steps", "output", "depth", "range", "dim", "merges"] as const;

export type Limits = {
  steps: number;
  lines: number;
  depth: number;
  range: number;
  dim: number;
  merges: number;
};

const CAPS = new Set<string>(CAP_PERMITS);

export function isEffectPermit(name: string): boolean {
  return (EFFECT_PERMITS as readonly string[]).includes(name);
}

export function isCapPermit(name: string): boolean {
  return CAPS.has(name);
}

export function capCeiling(name: string): number | null {
  switch (name) {
    case "steps":
      return LIMIT_CEILING.steps;
    case "output":
      return LIMIT_CEILING.lines;
    case "depth":
      return LIMIT_CEILING.depth;
    case "range":
      return LIMIT_CEILING.range;
    case "dim":
      return LIMIT_CEILING.dim;
    case "merges":
      return LIMIT_CEILING.merges;
    default:
      return null;
  }
}

export function freshLimits(): Limits {
  return { ...DEFAULT_LIMITS };
}

export function absorbPermit(limits: Limits, seen: Set<string>, stmt: Extract<Stmt, { type: "permit" }>) {
  if (seen.has(stmt.name)) {
    throw new AegisError(`permit '${stmt.name}' is already open`, stmt.line, stmt.col);
  }
  seen.add(stmt.name);
  if (stmt.amount == null) return;
  switch (stmt.name) {
    case "steps":
      limits.steps = stmt.amount;
      break;
    case "output":
      limits.lines = stmt.amount;
      break;
    case "depth":
      limits.depth = stmt.amount;
      break;
    case "range":
      limits.range = stmt.amount;
      break;
    case "dim":
      limits.dim = stmt.amount;
      break;
    case "merges":
      limits.merges = stmt.amount;
      break;
    default:
      break;
  }
}
