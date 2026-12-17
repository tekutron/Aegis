import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Insn, Proposal } from "./box.ts";

/** Sealed artifact. A missing file or a different hash yields no proposal, the same path as `box: false`. Every proposal that is returned still goes through the checker in `box.ts`. */

const HASH = "b3c8e1d7377a978f2d255006a2e6dfe0232ca8a5c3c4b0a3b00e1a2709b32943";
const SIZE = 39144;
const FILE = join(dirname(fileURLToPath(import.meta.url)), "box.wasm");

const CC = ["lt", "le", "gt", "ge", "eq", "ne"] as const;
const BIN = ["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!="] as const;

type Expr =
  | { k: "num"; v: bigint }
  | { k: "name"; name: string }
  | { k: "neg"; x: Expr }
  | { k: "not"; x: Expr }
  | { k: "and"; l: Expr; r: Expr }
  | { k: "or"; l: Expr; r: Expr }
  | { k: "bin"; op: string; l: Expr; r: Expr }
  | { k: "call"; name: string; args: Expr[] };

let mode: "file" | "bytes" | "missing" = "file";
let forced: Uint8Array | null = null;
let cached: WebAssembly.Instance | null | undefined;

/** Test hook. `null` is a missing artifact. Any other bytes are used instead of the file. */
export function setBoxBytes(bytes: Uint8Array | null): void {
  mode = bytes === null ? "missing" : "bytes";
  forced = bytes;
  cached = undefined;
}

export function resetBox(): void {
  mode = "file";
  forced = null;
  cached = undefined;
}

function artifact(): Uint8Array | null {
  if (mode === "missing") return null;
  if (mode === "bytes") return forced;
  try {
    return new Uint8Array(readFileSync(FILE));
  } catch {
    return null;
  }
}

function instance(): WebAssembly.Instance | null {
  if (cached !== undefined) return cached;
  const bytes = artifact();
    const hash = !bytes || bytes.length !== SIZE ? "" : createHash("sha256").update(Buffer.from(bytes)).digest("hex");
    if (!bytes || hash !== HASH) {
    cached = null;
    return null;
  }
  try {
    const inst = new WebAssembly.Instance(new WebAssembly.Module(Buffer.from(bytes)));
    const version = exp(inst, "xae_v") as () => number;
    const caps = exp(inst, "xae_caps") as () => number;
    if (version() !== 1) {
      cached = null;
      return null;
    }
    const view = new DataView((exp(inst, "memory") as WebAssembly.Memory).buffer);
    const at = caps();
    if (at <= 0 || view.getUint32(at, true) !== 1) {
      cached = null;
      return null;
    }
    cached = inst;
    return inst;
  } catch {
    cached = null;
    return null;
  }
}

function exp(inst: WebAssembly.Instance, name: string): unknown {
  return inst.exports[name];
}

export function predict(kind: "expr" | "arm" | "result", key: string, subject?: unknown): Proposal | null {
  const inst = instance();
  if (!inst || subject === undefined) return null;
  const wasmKind = kind === "expr" ? (key.startsWith("q:") ? 4 : 1) : kind === "result" ? 2 : 3;
  const body = kind === "expr" ? encodeInsns(subject) : encodeExpr(subject);
  if (!body) return null;
  const alloc = exp(inst, "xae_alloc") as (n: number) => number;
  const ask = exp(inst, "xae_ask") as (k: number, ptr: number, len: number) => number;
  const ptr = alloc(body.length);
  if (ptr === 0) return null;
  const memory = exp(inst, "memory") as WebAssembly.Memory;
  new Uint8Array(memory.buffer).set(body, ptr);
  const out = ask(wasmKind, ptr, body.length);
  if (out === 0) return null;
  const view = new DataView(memory.buffer);
  if (out + 4 > memory.buffer.byteLength) return null;
  const nbytes = view.getUint32(out, true);
  if (nbytes < 5 || out + 4 + nbytes > memory.buffer.byteLength) return null;
  return decodeProposal(new Uint8Array(memory.buffer), out + 4, nbytes);
}

function decodeProposal(mem: Uint8Array, at: number, nbytes: number): Proposal | null {
  const view = new DataView(mem.buffer, mem.byteOffset, mem.byteLength);
  const end = at + nbytes;
  const tag = mem[at];
  if (at + 5 > end) return null;
  if (tag === 2) {
    if (at + 5 + 8 > end) return null;
    return { tag: "result", value: view.getBigInt64(at + 5, true) };
  }
  if (tag === 3) {
    const take = mem[at + 5];
    if (take !== 0 && take !== 1) return null;
    return { tag: "arm", take };
  }
  if (tag !== 1) return null;
  const read = readInsns(mem, view, at + 5, end);
  if (!read) return null;
  return { tag: "insns", insns: read };
}

class Buf {
  bytes: number[] = [];
  ok = true;
  u8(n: number) {
    if (n < 0 || n > 255) this.ok = false;
    this.bytes.push(n & 0xff);
  }
  u16(n: number) {
    if (n < 0 || n > 65535) this.ok = false;
    this.bytes.push(n & 0xff, (n >> 8) & 0xff);
  }
  u32(n: number) {
    this.bytes.push(n & 0xff, (n >> 8) & 0xff, (n >> 16) & 0xff, (n >>> 24) & 0xff);
  }
  i64(v: bigint) {
    const tmp = new Uint8Array(8);
    new DataView(tmp.buffer).setBigInt64(0, v, true);
    for (const b of tmp) this.bytes.push(b);
  }
  text(value: string) {
    const raw = new TextEncoder().encode(value);
    if (raw.length > 255) this.ok = false;
    this.u8(raw.length);
    for (const b of raw) this.bytes.push(b);
  }
}

function bits(insn: Insn, names: string[]): number {
  const flag: Record<string, number> = { proven: 1, ref: 2, dyn: 4, bare: 8, raw: 16, foreign: 32, direct: 64 };
  let n = 0;
  for (const name of names) if ((insn as unknown as Record<string, unknown>)[name]) n |= flag[name];
  return n;
}

function encodeInsns(subject: unknown): Uint8Array | null {
  if (!Array.isArray(subject)) return null;
  const buf = new Buf();
  buf.u32(subject.length);
  for (const insn of subject as Insn[]) if (!encodeInsn(buf, insn)) return null;
  return buf.ok ? Uint8Array.from(buf.bytes) : null;
}

function encodeInsn(buf: Buf, insn: Insn): boolean {
  const op = insn.op;
  const code: Record<string, number> = {
    imm: 1, load: 2, store: 3, add: 4, sub: 5, mul: 6, addi: 7, subi: 8, muli: 9, divi: 10, remi: 11,
    div: 12, rem: 13, neg: 14, argslot: 15, cmp: 16, cmpi: 17, arg: 18, call: 19, say: 20, ret: 21,
    lit: 22, sym: 23, shield: 24, label: 25, jmp: 26, jz: 27, jf: 28, jfi: 29, inrange: 30, trap: 31,
    stepsum: 32, pcount: 33,
  };
  const id = code[op];
  if (id === undefined) return false;
  buf.u8(id);
  if (insn.op === "imm") buf.i64(insn.value);
  else if (insn.op === "load") buf.u8(insn.slot);
  else if (insn.op === "store") {
    buf.u8(insn.slot);
    buf.u8(bits(insn, ["proven", "ref", "dyn"]));
  } else if (insn.op === "add") {
    buf.u8(insn.slot);
    buf.u8(bits(insn, ["bare"]));
  } else if (insn.op === "sub" || insn.op === "mul" || insn.op === "div" || insn.op === "rem") buf.u8(insn.slot);
  else if (insn.op === "addi") {
    buf.i64(insn.value);
    buf.u8(bits(insn, ["bare"]));
  } else if (insn.op === "subi" || insn.op === "muli" || insn.op === "divi" || insn.op === "remi") buf.i64(insn.value);
  else if (insn.op === "neg" || insn.op === "shield" || insn.op === "trap") return buf.ok;
  else if (insn.op === "argslot") {
    buf.u8(insn.i);
    buf.u8(insn.slot);
    buf.u8(bits(insn, ["raw"]));
  } else if (insn.op === "cmp") {
    buf.u8(CC.indexOf(insn.cc));
    buf.u8(insn.slot);
  } else if (insn.op === "cmpi") {
    buf.u8(CC.indexOf(insn.cc));
    buf.i64(insn.value);
  } else if (insn.op === "arg") {
    buf.u8(insn.i);
    buf.u8(bits(insn, ["raw"]));
  } else if (insn.op === "call") {
    buf.text(insn.name);
    buf.u8(insn.n);
    buf.u8(bits(insn, ["foreign", "direct"]));
  } else if (insn.op === "say" || insn.op === "ret") buf.u8(bits(insn, ["proven", "ref", "dyn"]));
  else if (insn.op === "lit" || insn.op === "sym") buf.u16(insn.id);
  else if (insn.op === "label" || insn.op === "jmp" || insn.op === "jz") buf.text(insn.name);
  else if (insn.op === "jf") {
    buf.u8(CC.indexOf(insn.cc));
    buf.u8(insn.slot);
    buf.text(insn.name);
  } else if (insn.op === "jfi") {
    buf.u8(CC.indexOf(insn.cc));
    buf.i64(insn.value);
    buf.text(insn.name);
  } else if (insn.op === "inrange") buf.u8(insn.slot);
  else if (insn.op === "stepsum") {
    buf.u8(insn.acc);
    buf.u8(insn.ind);
    buf.u8(insn.bound);
    buf.text(insn.head);
  } else if (insn.op === "pcount") {
    buf.u8(insn.slot);
    buf.text(insn.slow);
  }
  return buf.ok && !buf.bytes.includes(-1);
}

function encodeExpr(subject: unknown): Uint8Array | null {
  const buf = new Buf();
  if (!writeExpr(buf, subject)) return null;
  return buf.ok ? Uint8Array.from(buf.bytes) : null;
}

function writeExpr(buf: Buf, subject: unknown): boolean {
  if (!subject || typeof subject !== "object" || !("k" in subject)) return false;
  const expr = subject as Expr;
  if (expr.k === "num") {
    buf.u8(0);
    buf.i64(expr.v);
  } else if (expr.k === "name") {
    buf.u8(1);
    buf.text(expr.name);
  } else if (expr.k === "neg" || expr.k === "not") {
    buf.u8(expr.k === "neg" ? 2 : 3);
    if (!writeExpr(buf, expr.x)) return false;
  } else if (expr.k === "and" || expr.k === "or") {
    buf.u8(expr.k === "and" ? 4 : 5);
    if (!writeExpr(buf, expr.l) || !writeExpr(buf, expr.r)) return false;
  } else if (expr.k === "bin") {
    const op = BIN.indexOf(expr.op as (typeof BIN)[number]);
    if (op < 0) return false;
    buf.u8(6);
    buf.u8(op);
    if (!writeExpr(buf, expr.l) || !writeExpr(buf, expr.r)) return false;
  } else if (expr.k === "call") {
    buf.u8(7);
    buf.text(expr.name);
    buf.u8(expr.args.length);
    for (const arg of expr.args) if (!writeExpr(buf, arg)) return false;
  } else return false;
  return buf.ok;
}

function readInsns(mem: Uint8Array, view: DataView, at: number, end: number): Insn[] | null {
  if (at + 4 > end) return null;
  const count = view.getUint32(at, true);
  let i = at + 4;
  const insns: Insn[] = [];
  for (let n = 0; n < count; n++) {
    const read = readInsn(mem, view, i, end);
    if (!read) return null;
    insns.push(read.insn);
    i = read.at;
  }
  return insns;
}

function readInsn(mem: Uint8Array, view: DataView, at: number, end: number): { insn: Insn; at: number } | null {
  if (at >= end) return null;
  const op = mem[at++];
  const u8 = () => (at < end ? mem[at++] : -1);
  const text = () => {
    const n = u8();
    if (n < 0 || at + n > end) return null;
    const s = new TextDecoder().decode(mem.subarray(at, at + n));
    at += n;
    return s;
  };
  const i64 = () => {
    if (at + 8 > end) return null;
    const v = view.getBigInt64(at, true);
    at += 8;
    return v;
  };
  const cc = () => CC[u8()] ?? null;
  if (op === 1) {
    const value = i64();
    if (value === null) return null;
    return { insn: { op: "imm", value }, at };
  }
  if (op === 2) return { insn: { op: "load", slot: u8() }, at };
  if (op === 3) return { insn: flagInsn({ op: "store", slot: u8() }, u8(), ["proven", "ref", "dyn"]), at };
  if (op === 4) return { insn: flagInsn({ op: "add", slot: u8() }, u8(), ["bare"]), at };
  if (op === 5) return { insn: { op: "sub", slot: u8() }, at };
  if (op === 6) return { insn: { op: "mul", slot: u8() }, at };
  if (op === 7) {
    const value = i64();
    if (value === null) return null;
    return { insn: flagInsn({ op: "addi", value }, u8(), ["bare"]), at };
  }
  if (op === 8 || op === 9 || op === 10 || op === 11) {
    const value = i64();
    if (value === null) return null;
    const name = op === 8 ? "subi" : op === 9 ? "muli" : op === 10 ? "divi" : "remi";
    return { insn: { op: name, value }, at };
  }
  if (op === 12) return { insn: { op: "div", slot: u8() }, at };
  if (op === 13) return { insn: { op: "rem", slot: u8() }, at };
  if (op === 14) return { insn: { op: "neg" }, at };
  if (op === 15) return { insn: flagInsn({ op: "argslot", i: u8(), slot: u8() }, u8(), ["raw"]), at };
  if (op === 16) {
    const c = cc();
    if (!c) return null;
    return { insn: { op: "cmp", cc: c, slot: u8() }, at };
  }
  if (op === 17) {
    const c = cc();
    const value = i64();
    if (!c || value === null) return null;
    return { insn: { op: "cmpi", cc: c, value }, at };
  }
  if (op === 18) return { insn: flagInsn({ op: "arg", i: u8() }, u8(), ["raw"]), at };
  if (op === 19) {
    const name = text();
    if (name === null) return null;
    return { insn: flagInsn({ op: "call", name, n: u8() }, u8(), ["foreign", "direct"]), at };
  }
  if (op === 20) return { insn: flagInsn({ op: "say" }, u8(), ["proven", "ref", "dyn"]), at };
  if (op === 21) return { insn: flagInsn({ op: "ret" }, u8(), ["proven", "ref", "dyn"]), at };
  if (op === 22 || op === 23) {
    if (at + 2 > end) return null;
    const id = view.getUint16(at, true);
    at += 2;
    return { insn: { op: op === 22 ? "lit" : "sym", id }, at };
  }
  if (op === 24) return { insn: { op: "shield" }, at };
  if (op === 25 || op === 26 || op === 27) {
    const name = text();
    if (name === null) return null;
    return { insn: { op: op === 25 ? "label" : op === 26 ? "jmp" : "jz", name }, at };
  }
  if (op === 28) {
    const c = cc();
    const slot = u8();
    const name = text();
    if (!c || name === null) return null;
    return { insn: { op: "jf", cc: c, slot, name }, at };
  }
  if (op === 29) {
    const c = cc();
    const value = i64();
    const name = text();
    if (!c || value === null || name === null) return null;
    return { insn: { op: "jfi", cc: c, value, name }, at };
  }
  if (op === 30) return { insn: { op: "inrange", slot: u8() }, at };
  if (op === 31) return { insn: { op: "trap" }, at };
  if (op === 32) {
    const acc = u8();
    const ind = u8();
    const bound = u8();
    const head = text();
    if (head === null) return null;
    return { insn: { op: "stepsum", acc, ind, bound, head }, at };
  }
  if (op === 33) {
    const slot = u8();
    const slow = text();
    if (slow === null) return null;
    return { insn: { op: "pcount", slot, slow }, at };
  }
  return null;
}

function flagInsn(insn: Insn, bits: number, names: string[]): Insn {
  const flag: Record<string, number> = { proven: 1, ref: 2, dyn: 4, bare: 8, raw: 16, foreign: 32, direct: 64 };
  const out = insn as unknown as Record<string, unknown>;
  for (const name of names) if (bits & flag[name]) out[name] = true;
  return insn;
}
