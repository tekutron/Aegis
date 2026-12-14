import type { BinOp, Expr, Stmt } from "./ast.ts";

/** Versioned binary for a parsed program. AI tools and the compiler exchange this, not a second source syntax. */
export const AIR_MAGIC = "XAIR";
export const AIR_VERSION = 1;

const EXPR = ["number", "string", "bool", "null", "ident", "list", "vec", "seal", "unary", "binary", "call", "index", "member", "fn"] as const;
const STMT = ["let", "assign", "indexAssign", "fieldAssign", "expr", "say", "return", "guard", "if", "while", "for", "fn", "extern", "block", "permit"] as const;
const OPS: BinOp[] = ["==", "!=", "<", "<=", ">", ">=", "+", "-", "*", "/", "%", "and", "or", "is"];

export function encodeAir(stmts: Stmt[]): Uint8Array {
  const bytes: number[] = [];
  for (const ch of AIR_MAGIC) bytes.push(ch.charCodeAt(0));
  put16(bytes, AIR_VERSION);
  putStmts(bytes, stmts);
  return Uint8Array.from(bytes);
}

export function decodeAir(bytes: Uint8Array): Stmt[] {
  let i = 0;
  const magic = String.fromCharCode(bytes[0], bytes[1], bytes[2], bytes[3]);
  if (magic !== AIR_MAGIC) throw new Error("not an Xae interchange file");
  i = 4;
  const version = get16(bytes, i);
  i += 2;
  if (version !== AIR_VERSION) throw new Error(`Xae interchange version ${version} is not ${AIR_VERSION}`);
  const [stmts, next] = getStmts(bytes, i);
  if (next !== bytes.length) throw new Error("trailing bytes in an Xae interchange file");
  return stmts;
}

function putStmts(out: number[], stmts: Stmt[]) {
  put32(out, stmts.length);
  for (const stmt of stmts) putStmt(out, stmt);
}

function putStmt(out: number[], stmt: Stmt) {
  out.push(STMT.indexOf(stmt.type as (typeof STMT)[number]));
  if (stmt.type === "let" || stmt.type === "assign") {
    putStr(out, stmt.name);
    putExpr(out, stmt.expr);
  } else if (stmt.type === "indexAssign") {
    putExpr(out, stmt.target);
    putExpr(out, stmt.index);
    putExpr(out, stmt.expr);
  } else if (stmt.type === "fieldAssign") {
    putExpr(out, stmt.target);
    putStr(out, stmt.name);
    putExpr(out, stmt.expr);
  } else if (stmt.type === "expr" || stmt.type === "say") putExpr(out, stmt.expr);
  else if (stmt.type === "return") putMaybeExpr(out, stmt.expr);
  else if (stmt.type === "guard") {
    putExpr(out, stmt.expr);
    putMaybeExpr(out, stmt.message);
  } else if (stmt.type === "if") {
    putExpr(out, stmt.cond);
    putStmts(out, stmt.then);
    if (stmt.else) {
      out.push(1);
      putStmts(out, stmt.else);
    } else out.push(0);
  } else if (stmt.type === "while") {
    putExpr(out, stmt.cond);
    putStmts(out, stmt.body);
  } else if (stmt.type === "for") {
    putStr(out, stmt.name);
    putExpr(out, stmt.expr);
    putStmts(out, stmt.body);
  } else if (stmt.type === "fn") {
    putStr(out, stmt.name);
    putNames(out, stmt.params);
    putStmts(out, stmt.body);
  } else if (stmt.type === "extern") {
    putStr(out, stmt.name);
    putNames(out, stmt.params);
  } else if (stmt.type === "block") putStmts(out, stmt.body);
  else if (stmt.type === "permit") {
    putStr(out, stmt.name);
    if (stmt.amount === null) out.push(0);
    else {
      out.push(1);
      put32(out, stmt.amount);
    }
  }
}

function putExpr(out: number[], expr: Expr) {
  out.push(EXPR.indexOf(expr.type));
  if (expr.type === "number") putF64(out, expr.value);
  else if (expr.type === "string" || expr.type === "ident") putStr(out, expr.type === "string" ? expr.value : expr.name);
  else if (expr.type === "bool") out.push(expr.value ? 1 : 0);
  else if (expr.type === "null") return;
  else if (expr.type === "list" || expr.type === "vec") {
    put32(out, expr.items.length);
    for (const item of expr.items) putExpr(out, item);
  } else if (expr.type === "seal") {
    put32(out, expr.fields.length);
    for (const field of expr.fields) {
      putStr(out, field.name);
      putExpr(out, field.expr);
    }
  } else if (expr.type === "unary") {
    out.push(expr.op === "not" ? 1 : 0);
    putExpr(out, expr.expr);
  } else if (expr.type === "binary") {
    out.push(OPS.indexOf(expr.op));
    putExpr(out, expr.left);
    putExpr(out, expr.right);
  } else if (expr.type === "call") {
    putExpr(out, expr.callee);
    put32(out, expr.args.length);
    for (const arg of expr.args) putExpr(out, arg);
  } else if (expr.type === "index") {
    putExpr(out, expr.target);
    putExpr(out, expr.index);
  } else if (expr.type === "member") {
    putExpr(out, expr.target);
    putStr(out, expr.name);
  } else {
    putNames(out, expr.params);
    putStmts(out, expr.body);
  }
}

function putMaybeExpr(out: number[], expr: Expr | null) {
  if (!expr) out.push(0);
  else {
    out.push(1);
    putExpr(out, expr);
  }
}

function putNames(out: number[], names: string[]) {
  put32(out, names.length);
  for (const name of names) putStr(out, name);
}

function putStr(out: number[], value: string) {
  const bytes = new TextEncoder().encode(value);
  put32(out, bytes.length);
  for (const byte of bytes) out.push(byte);
}

function put16(out: number[], value: number) {
  out.push(value & 0xff, (value >> 8) & 0xff);
}

function put32(out: number[], value: number) {
  out.push(value & 0xff, (value >> 8) & 0xff, (value >> 16) & 0xff, (value >> 24) & 0xff);
}

function putF64(out: number[], value: number) {
  const buf = new ArrayBuffer(8);
  new DataView(buf).setFloat64(0, value, true);
  for (const byte of new Uint8Array(buf)) out.push(byte);
}

function getStmts(bytes: Uint8Array, at: number): [Stmt[], number] {
  const [count, i0] = get32(bytes, at);
  let i = i0;
  const stmts: Stmt[] = [];
  for (let n = 0; n < count; n++) {
    const [stmt, next] = getStmt(bytes, i);
    stmts.push(stmt);
    i = next;
  }
  return [stmts, i];
}

function getStmt(bytes: Uint8Array, at: number): [Stmt, number] {
  const kind = STMT[bytes[at]];
  let i = at + 1;
  const loc = { line: 1, col: 1 };
  if (kind === "let" || kind === "assign") {
    const [name, i1] = getStr(bytes, i);
    const [expr, i2] = getExpr(bytes, i1);
    return [{ type: kind, name, expr, ...loc }, i2];
  }
  if (kind === "indexAssign") {
    const [target, i1] = getExpr(bytes, i);
    const [index, i2] = getExpr(bytes, i1);
    const [expr, i3] = getExpr(bytes, i2);
    return [{ type: kind, target, index, expr, ...loc }, i3];
  }
  if (kind === "fieldAssign") {
    const [target, i1] = getExpr(bytes, i);
    const [name, i2] = getStr(bytes, i1);
    const [expr, i3] = getExpr(bytes, i2);
    return [{ type: kind, target, name, expr, ...loc }, i3];
  }
  if (kind === "expr" || kind === "say") {
    const [expr, next] = getExpr(bytes, i);
    return [{ type: kind, expr, ...loc }, next];
  }
  if (kind === "return") {
    const [expr, next] = getMaybeExpr(bytes, i);
    return [{ type: kind, expr, ...loc }, next];
  }
  if (kind === "guard") {
    const [expr, i1] = getExpr(bytes, i);
    const [message, i2] = getMaybeExpr(bytes, i1);
    return [{ type: kind, expr, message, ...loc }, i2];
  }
  if (kind === "if") {
    const [cond, i1] = getExpr(bytes, i);
    const [then, i2] = getStmts(bytes, i1);
    if (bytes[i2] === 0) return [{ type: kind, cond, then, else: null, ...loc }, i2 + 1];
    const [otherwise, i3] = getStmts(bytes, i2 + 1);
    return [{ type: kind, cond, then, else: otherwise, ...loc }, i3];
  }
  if (kind === "while") {
    const [cond, i1] = getExpr(bytes, i);
    const [body, i2] = getStmts(bytes, i1);
    return [{ type: kind, cond, body, ...loc }, i2];
  }
  if (kind === "for") {
    const [name, i1] = getStr(bytes, i);
    const [expr, i2] = getExpr(bytes, i1);
    const [body, i3] = getStmts(bytes, i2);
    return [{ type: kind, name, expr, body, ...loc }, i3];
  }
  if (kind === "fn") {
    const [name, i1] = getStr(bytes, i);
    const [params, i2] = getNames(bytes, i1);
    const [body, i3] = getStmts(bytes, i2);
    return [{ type: kind, name, params, body, ...loc }, i3];
  }
  if (kind === "extern") {
    const [name, i1] = getStr(bytes, i);
    const [params, i2] = getNames(bytes, i1);
    return [{ type: kind, name, params, ...loc }, i2];
  }
  if (kind === "block") {
    const [body, next] = getStmts(bytes, i);
    return [{ type: kind, body, ...loc }, next];
  }
  const [name, i1] = getStr(bytes, i);
  if (bytes[i1] === 0) return [{ type: "permit", name, amount: null, ...loc }, i1 + 1];
  const [amount, i2] = get32(bytes, i1 + 1);
  return [{ type: "permit", name, amount, ...loc }, i2];
}

function getExpr(bytes: Uint8Array, at: number): [Expr, number] {
  const kind = EXPR[bytes[at]];
  let i = at + 1;
  const loc = { line: 1, col: 1 };
  if (kind === "number") {
    const value = new DataView(bytes.buffer, bytes.byteOffset + i, 8).getFloat64(0, true);
    return [{ type: kind, value, ...loc }, i + 8];
  }
  if (kind === "string") {
    const [value, next] = getStr(bytes, i);
    return [{ type: kind, value, ...loc }, next];
  }
  if (kind === "ident") {
    const [name, next] = getStr(bytes, i);
    return [{ type: kind, name, ...loc }, next];
  }
  if (kind === "bool") return [{ type: kind, value: bytes[i] === 1, ...loc }, i + 1];
  if (kind === "null") return [{ type: kind, ...loc }, i];
  if (kind === "list" || kind === "vec") {
    const [count, i1] = get32(bytes, i);
    const items: Expr[] = [];
    let cursor = i1;
    for (let n = 0; n < count; n++) {
      const [item, next] = getExpr(bytes, cursor);
      items.push(item);
      cursor = next;
    }
    return [{ type: kind, items, ...loc }, cursor];
  }
  if (kind === "seal") {
    const [count, i1] = get32(bytes, i);
    const fields: { name: string; expr: Expr }[] = [];
    let cursor = i1;
    for (let n = 0; n < count; n++) {
      const [name, i2] = getStr(bytes, cursor);
      const [expr, i3] = getExpr(bytes, i2);
      fields.push({ name, expr });
      cursor = i3;
    }
    return [{ type: kind, fields, ...loc }, cursor];
  }
  if (kind === "unary") {
    const op = bytes[i] === 1 ? "not" : "-";
    const [expr, next] = getExpr(bytes, i + 1);
    return [{ type: kind, op, expr, ...loc }, next];
  }
  if (kind === "binary") {
    const op = OPS[bytes[i]];
    const [left, i1] = getExpr(bytes, i + 1);
    const [right, i2] = getExpr(bytes, i1);
    return [{ type: kind, op, left, right, ...loc }, i2];
  }
  if (kind === "call") {
    const [callee, i1] = getExpr(bytes, i);
    const [count, i2] = get32(bytes, i1);
    const args: Expr[] = [];
    let cursor = i2;
    for (let n = 0; n < count; n++) {
      const [arg, next] = getExpr(bytes, cursor);
      args.push(arg);
      cursor = next;
    }
    return [{ type: kind, callee, args, ...loc }, cursor];
  }
  if (kind === "index") {
    const [target, i1] = getExpr(bytes, i);
    const [index, i2] = getExpr(bytes, i1);
    return [{ type: kind, target, index, ...loc }, i2];
  }
  if (kind === "member") {
    const [target, i1] = getExpr(bytes, i);
    const [name, i2] = getStr(bytes, i1);
    return [{ type: kind, target, name, ...loc }, i2];
  }
  const [params, i1] = getNames(bytes, i);
  const [body, i2] = getStmts(bytes, i1);
  return [{ type: "fn", params, body, ...loc }, i2];
}

function getMaybeExpr(bytes: Uint8Array, at: number): [Expr | null, number] {
  if (bytes[at] === 0) return [null, at + 1];
  return getExpr(bytes, at + 1);
}

function getNames(bytes: Uint8Array, at: number): [string[], number] {
  const [count, i0] = get32(bytes, at);
  let i = i0;
  const names: string[] = [];
  for (let n = 0; n < count; n++) {
    const [name, next] = getStr(bytes, i);
    names.push(name);
    i = next;
  }
  return [names, i];
}

function getStr(bytes: Uint8Array, at: number): [string, number] {
  const [count, i] = get32(bytes, at);
  const text = new TextDecoder().decode(bytes.slice(i, i + count));
  return [text, i + count];
}

function get16(bytes: Uint8Array, at: number): number {
  return bytes[at] | (bytes[at + 1] << 8);
}

function get32(bytes: Uint8Array, at: number): [number, number] {
  return [bytes[at] | (bytes[at + 1] << 8) | (bytes[at + 2] << 16) | (bytes[at + 3] << 24), at + 4];
}
