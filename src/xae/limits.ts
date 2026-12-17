import type { Expr, Stmt } from "./ast.ts";
import { XaeError } from "./errors.ts";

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

export const EFFECT_PERMITS = ["clock", "entropy", "files", "foreign", "memory", "syscall", "libsystem", "simd", "metal", "device", "layer"] as const;

/** A call name and the permit that must already be open. */
export const HOST_CALLS: Record<string, string> = {
  mem: "memory",
  syscall: "syscall",
  libcall: "libsystem",
  simd: "simd",
  gpu: "metal",
  devmap: "device",
  layer: "layer",
};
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
    throw new XaeError(`permit '${stmt.name}' is already open`, stmt.line, stmt.col);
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

export function permitsIn(stmts: Stmt[]): Set<string> {
  const open = new Set<string>();
  for (const stmt of stmts) if (stmt.type === "permit") open.add(stmt.name);
  return open;
}

export function permitGap(stmts: Stmt[], open: Set<string>): string | null {
  let missing: string | null = null;
  const expr = (node: Expr) => {
    if (missing) return;
    if (node.type === "call" && node.callee.type === "ident") {
      const need = HOST_CALLS[node.callee.name];
      if (need && !open.has(need)) missing = `${node.callee.name} needs permit ${need}`;
      node.args.forEach(expr);
      expr(node.callee);
      return;
    }
    if (node.type === "unary") expr(node.expr);
    else if (node.type === "binary") {
      expr(node.left);
      expr(node.right);
    } else if (node.type === "list" || node.type === "vec") node.items.forEach(expr);
    else if (node.type === "seal") node.fields.forEach((field) => expr(field.expr));
    else if (node.type === "index") {
      expr(node.target);
      expr(node.index);
    } else if (node.type === "member") expr(node.target);
    else if (node.type === "fn") walk(node.body);
  };
  const walk = (list: Stmt[]) => {
    for (const stmt of list) {
      if (missing) return;
      if (stmt.type === "let" || stmt.type === "assign" || stmt.type === "say" || stmt.type === "expr") expr(stmt.expr);
      else if (stmt.type === "return" || stmt.type === "guard") {
        if (stmt.type === "return" && stmt.expr) expr(stmt.expr);
        if (stmt.type === "guard") {
          expr(stmt.expr);
          if (stmt.message) expr(stmt.message);
        }
      } else if (stmt.type === "indexAssign") {
        expr(stmt.target);
        expr(stmt.index);
        expr(stmt.expr);
      } else if (stmt.type === "fieldAssign") {
        expr(stmt.target);
        expr(stmt.expr);
      } else if (stmt.type === "if") {
        expr(stmt.cond);
        walk(stmt.then);
        if (stmt.else) walk(stmt.else);
      } else if (stmt.type === "while") {
        expr(stmt.cond);
        walk(stmt.body);
      } else if (stmt.type === "for") {
        expr(stmt.expr);
        walk(stmt.body);
      } else if (stmt.type === "fn") walk(stmt.body);
      else if (stmt.type === "block") walk(stmt.body);
    }
  };
  walk(stmts);
  return missing;
}
