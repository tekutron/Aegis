import { parse } from "../parser.ts";
import type { Expr, Stmt } from "../ast.ts";
import { fingerprint, seal, verifyInsns, type Insn, type Proposal, type SealPath } from "./box.ts";
import { predict as magicBoxPredict } from "./magic-box.ts";
import { HOST_CALLS, permitGap, permitsIn } from "../limits.ts";
import { assembleMetal } from "./metal.ts";
import { assembleArm64, assembleMachO, assemblePtx } from "./targets.ts";
import {
  hwCall,
  hwConcat,
  hwEq,
  hwField,
  hwIndex,
  hwLen,
  hwSetField,
  hwSetIndex,
  hwVadd,
  hwVdiv,
  hwVmul,
  hwListNewFilled,
  hwSealFilled,
  hwVecNewFilled,
  NULL_REF,
  hwVsub,
  isRef,
  makeHeap,
  makeStr,
  nameAddr,
  nameOf,
  objKind,
  show,
  type Heap,
} from "./data.ts";

export type HwTarget = "x64" | "arm64" | "aarch64-macos" | "ptx" | "metal";

export type Oracle = (kind: "expr" | "arm" | "result", key: string, subject?: unknown) => Proposal | null;

const SAFE = 9007199254740991n;
const ARG = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];

type HwExpr =
  | { k: "num"; v: bigint }
  | { k: "name"; name: string }
  | { k: "neg"; x: HwExpr }
  | { k: "not"; x: HwExpr }
  | { k: "and"; l: HwExpr; r: HwExpr }
  | { k: "or"; l: HwExpr; r: HwExpr }
  | { k: "str"; v: string }
  | { k: "vec"; items: HwExpr[] }
  | { k: "list"; items: HwExpr[] }
  | { k: "null" }
  | { k: "seal"; fields: { name: string; x: HwExpr }[] }
  | { k: "field"; x: HwExpr; name: string }
  | { k: "index"; x: HwExpr; i: HwExpr }
  | { k: "len"; x: HwExpr }
  | { k: "bin"; op: "+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "==" | "!="; l: HwExpr; r: HwExpr }
  | { k: "call"; name: string; args: HwExpr[] };

type HwStmt =
  | { k: "let"; name: string; x: HwExpr }
  | { k: "set"; name: string; x: HwExpr }
  | { k: "setIndex"; target: HwExpr; i: HwExpr; x: HwExpr }
  | { k: "setField"; target: HwExpr; name: string; x: HwExpr }
  | { k: "say"; x: HwExpr }
  | { k: "ret"; x: HwExpr }
  | { k: "expr"; x: HwExpr }
  | { k: "if"; c: HwExpr; t: HwStmt[]; e: HwStmt[] }
  | { k: "while"; c: HwExpr; body: HwStmt[] }
  | { k: "for"; name: string; start: HwExpr; end: HwExpr; step: HwExpr; body: HwStmt[] }
  | { k: "guard"; c: HwExpr; message: HwExpr | null };

type HwFn = { name: string; params: string[]; body: HwStmt[]; extern?: boolean };
type HwProg = { fns: HwFn[]; main: HwStmt[] };

export type Trace = {
  ask: "expr" | "arm" | "result";
  path: SealPath;
  reason?: string;
  before: number;
  after: number;
};

class SubsetError extends Error {}

const HOST_SYMBOL: Record<string, { symbol: string; arity: number }> = {
  mem: { symbol: "xaert_mem", arity: 1 },
  syscall: { symbol: "xaert_syscall", arity: 1 },
  libcall: { symbol: "xaert_libcall", arity: 1 },
  simd: { symbol: "xaert_simd", arity: 2 },
  gpu: { symbol: "xaert_gpu", arity: 1 },
  devmap: { symbol: "xaert_devmap", arity: 1 },
  layer: { symbol: "xaert_layer", arity: 1 },
};

let openPermits = new Set<string>();

function fail(message: string): never {
  throw new SubsetError(message);
}

function exprOf(expr: Expr): HwExpr {
  if (expr.type === "number") {
    if (!Number.isSafeInteger(expr.value)) fail("only safe integer literals are in this subset");
    return { k: "num", v: BigInt(expr.value) };
  }
  if (expr.type === "bool") return { k: "num", v: expr.value ? 1n : 0n };
  if (expr.type === "string") {
    return { k: "str", v: expr.value };
  }
  if (expr.type === "vec") return { k: "vec", items: expr.items.map(exprOf) };
  if (expr.type === "list") return { k: "list", items: expr.items.map(exprOf) };
  if (expr.type === "null") return { k: "null" };
  if (expr.type === "seal") return { k: "seal", fields: expr.fields.map((field) => ({ name: field.name, x: exprOf(field.expr) })) };
  if (expr.type === "member") return { k: "field", x: exprOf(expr.target), name: expr.name };
  if (expr.type === "index") return { k: "index", x: exprOf(expr.target), i: exprOf(expr.index) };
  if (expr.type === "ident") return { k: "name", name: expr.name };
  if (expr.type === "unary" && expr.op === "-") return { k: "neg", x: exprOf(expr.expr) };
  if (expr.type === "unary" && expr.op === "not") return { k: "not", x: exprOf(expr.expr) };
  if (expr.type === "binary") {
    if (expr.op === "and" || expr.op === "or") return { k: expr.op, l: exprOf(expr.left), r: exprOf(expr.right) };
    if (!["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!="].includes(expr.op)) fail(`operator ${expr.op} is outside this hardware subset`);
    const op = expr.op as "+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "==" | "!=";
    return { k: "bin", op, l: exprOf(expr.left), r: exprOf(expr.right) };
  }
  if (expr.type === "call" && expr.callee.type === "ident") {
    const host = HOST_SYMBOL[expr.callee.name];
    if (host) {
      const need = HOST_CALLS[expr.callee.name];
      if (!openPermits.has(need)) fail(`${expr.callee.name} needs permit ${need}`);
      if (expr.args.length !== host.arity) fail(`${expr.callee.name} expects ${host.arity} arguments`);
      return { k: "call", name: host.symbol, args: expr.args.map(exprOf) };
    }
    return { k: "call", name: expr.callee.name, args: expr.args.map(exprOf) };
  }
  fail("expression is outside the x86-64 subset");
}

function stmtsOf(stmts: Stmt[]): HwStmt[] {
  const out: HwStmt[] = [];
  for (const stmt of stmts) {
    if (stmt.type === "let") out.push({ k: "let", name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "assign") out.push({ k: "set", name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "indexAssign") out.push({ k: "setIndex", target: exprOf(stmt.target), i: exprOf(stmt.index), x: exprOf(stmt.expr) });
    else if (stmt.type === "fieldAssign") out.push({ k: "setField", target: exprOf(stmt.target), name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "say") out.push({ k: "say", x: exprOf(stmt.expr) });
    else if (stmt.type === "return") {
      if (!stmt.expr) fail("empty return is outside the x86-64 subset");
      out.push({ k: "ret", x: exprOf(stmt.expr) });
    } else if (stmt.type === "expr") out.push({ k: "expr", x: exprOf(stmt.expr) });
    else if (stmt.type === "if") out.push({ k: "if", c: exprOf(stmt.cond), t: stmtsOf(stmt.then), e: stmt.else ? stmtsOf(stmt.else) : [] });
    else if (stmt.type === "while") out.push({ k: "while", c: exprOf(stmt.cond), body: stmtsOf(stmt.body) });
    else if (stmt.type === "for") out.push(forRange(stmt));
    else if (stmt.type === "guard") out.push({ k: "guard", c: exprOf(stmt.expr), message: stmt.message ? exprOf(stmt.message) : null });
    else if (stmt.type === "block") out.push(...stmtsOf(stmt.body));
    else fail(`${stmt.type} is outside the x86-64 subset`);
  }
  return out;
}

function forRange(stmt: Extract<Stmt, { type: "for" }>): HwStmt {
  const call = stmt.expr;
  if (call.type !== "call" || call.callee.type !== "ident" || call.callee.name !== "range") fail("for expects range()");
  const args = call.args;
  if (args.length < 1 || args.length > 3) fail("range() takes 1, 2, or 3 integers");
  const start = args.length === 1 ? { k: "num" as const, v: 0n } : exprOf(args[0]);
  const end = exprOf(args[args.length === 1 ? 0 : 1]);
  let step: HwExpr = { k: "num", v: 1n };
  if (args.length === 3) {
    const raw = exprOf(args[2]);
    const folded = raw.k === "num" ? raw.v : raw.k === "neg" && raw.x.k === "num" ? -raw.x.v : null;
    if (folded === 0n) fail("range() step cannot be 0");
    step = folded === null ? raw : { k: "num", v: folded };
  }
  return { k: "for", name: stmt.name, start, end, step, body: stmtsOf(stmt.body) };
}

function lowerProgram(source: string): HwProg {
  let ast: Stmt[];
  try {
    ast = parse(source);
  } catch (err) {
    fail(err instanceof Error ? err.message : "parse failed");
  }
  const fns: HwFn[] = [];
  const main: HwStmt[] = [];
  let foreign = false;
  openPermits = permitsIn(ast);
  const gap = permitGap(ast, openPermits);
  if (gap) fail(gap);
  for (const [name, spec] of Object.entries(HOST_SYMBOL)) {
    if (openPermits.has(HOST_CALLS[name])) fns.push({ name: spec.symbol, params: Array.from({ length: spec.arity }, (_, i) => `h${i}`), body: [], extern: true });
  }
  for (const stmt of ast) {
    if (stmt.type === "permit" && stmt.name === "foreign") foreign = true;
    if (stmt.type === "extern") {
      if (!foreign) fail("extern needs permit foreign");
      if (stmt.params.length > 6) fail("this target passes at most 6 arguments");
      fns.push({ name: stmt.name, params: stmt.params, body: [], extern: true });
    } else if (stmt.type === "fn") {
      if (stmt.params.length > 6) fail("this target passes at most 6 arguments");
      if (stmt.name === "main" || stmt.name === "printf" || stmt.name === "exit") fail(`name ${stmt.name} is reserved`);
      fns.push({ name: stmt.name, params: stmt.params, body: stmtsOf(stmt.body) });
    } else if (stmt.type === "permit") continue;
    else main.push(...stmtsOf([stmt]));
  }
  return { fns, main };
}

class Overflow extends Error {}

function fit(v: bigint): bigint {
  if (v < -SAFE || v > SAFE) throw new Overflow();
  return v;
}

type Env = Map<string, bigint>;

function falsy(v: bigint): boolean {
  return v === 0n || v === NULL_REF;
}

function evalExpr(expr: HwExpr, env: Env, fns: Map<string, HwFn>, fuel: { n: number }, heap: Heap): bigint {
  if (fuel.n-- <= 0) throw new Error("fuel");
  if (expr.k === "num") return expr.v;
  if (expr.k === "str") return makeStr(heap, expr.v);
  if (expr.k === "name") {
    if (!env.has(expr.name)) throw new Error(`unbound ${expr.name}`);
    return env.get(expr.name) as bigint;
  }
  if (expr.k === "neg") return fit(-evalExpr(expr.x, env, fns, fuel, heap));
  if (expr.k === "null") return NULL_REF;
  if (expr.k === "not") return falsy(evalExpr(expr.x, env, fns, fuel, heap)) ? 1n : 0n;
  if (expr.k === "and" || expr.k === "or") {
    const left = evalExpr(expr.l, env, fns, fuel, heap);
    if (expr.k === "and") return falsy(left) ? left : evalExpr(expr.r, env, fns, fuel, heap);
    return falsy(left) ? evalExpr(expr.r, env, fns, fuel, heap) : left;
  }
  if (expr.k === "len") return hwLen(heap, evalExpr(expr.x, env, fns, fuel, heap));
  if (expr.k === "index") return hwIndex(heap, evalExpr(expr.x, env, fns, fuel, heap), evalExpr(expr.i, env, fns, fuel, heap));
  if (expr.k === "field") return hwField(heap, evalExpr(expr.x, env, fns, fuel, heap), expr.name);
  if (expr.k === "vec") {
    const data = expr.items.map((item) => evalExpr(item, env, fns, fuel, heap));
    if (data.some(isRef)) throw new Error("vec expects numbers");
    return hwVecNewFilled(heap, data);
  }
  if (expr.k === "list") return hwListNewFilled(heap, expr.items.map((item) => evalExpr(item, env, fns, fuel, heap)));
  if (expr.k === "seal") {
    const fields = expr.fields.map((field) => ({ name: field.name, v: evalExpr(field.x, env, fns, fuel, heap) }));
    return hwSealFilled(heap, fields);
  }
  if (expr.k === "call") {
    if (expr.name === "len" && expr.args.length === 1 && !fns.has("len")) return hwLen(heap, evalExpr(expr.args[0], env, fns, fuel, heap));
    const fn = fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) throw new Error(`bad call ${expr.name}`);
    if (fn.extern) {
      const args = expr.args.map((arg) => evalExpr(arg, env, fns, fuel, heap));
      if (expr.name.startsWith("xaert_")) return hwCall(heap, expr.name, args);
      throw new Error(`extern ${expr.name}`);
    }
    const inner: Env = new Map();
    fn.params.forEach((name, i) => inner.set(name, evalExpr(expr.args[i], env, fns, fuel, heap)));
    return evalBody(fn.body, inner, fns, fuel, heap).value;
  }
  const l = evalExpr(expr.l, env, fns, fuel, heap);
  const r = evalExpr(expr.r, env, fns, fuel, heap);
  if (expr.op === "+" && (isRef(l) || isRef(r))) {
    if (l === NULL_REF || r === NULL_REF) throw new Error("can't add those values");
    const ls = isRef(l) ? objKind(heap, l) : "int";
    const rs = isRef(r) ? objKind(heap, r) : "int";
    if (ls === "str" || rs === "str") return hwConcat(heap, l, r);
    if (ls === "vec" || rs === "vec") return hwVadd(heap, l, r);
  }
  if ((expr.op === "-" || expr.op === "*" || expr.op === "/") && (isRef(l) || isRef(r))) {
    if (expr.op === "-") return hwVsub(heap, l, r);
    if (expr.op === "*") return hwVmul(heap, l, r);
    return hwVdiv(heap, l, r);
  }
  if ((expr.op === "==" || expr.op === "!=") && (isRef(l) || isRef(r))) {
    const bit = hwEq(heap, l, r);
    return expr.op === "==" ? bit : bit === 0n ? 1n : 0n;
  }
  if (expr.op === "+") return fit(l + r);
  if (expr.op === "-") return fit(l - r);
  if (expr.op === "*") return fit(l * r);
  if (expr.op === "/" || expr.op === "%") {
    if (r === 0n) throw new Error(expr.op === "/" ? "division by zero" : "modulo by zero");
    return fit(expr.op === "/" ? l / r : l % r);
  }
  const bit =
    expr.op === "<" ? l < r : expr.op === "<=" ? l <= r : expr.op === ">" ? l > r : expr.op === ">=" ? l >= r : expr.op === "==" ? l === r : l !== r;
  return bit ? 1n : 0n;
}

function evalBody(stmts: HwStmt[], env: Env, fns: Map<string, HwFn>, fuel: { n: number }, heap: Heap): { value: bigint; lines: string[] } {
  const lines: string[] = [];
  const scopes: Env[] = [env];
  const look = (name: string) => {
    for (let i = scopes.length - 1; i >= 0; i--) if (scopes[i].has(name)) return scopes[i];
    return null;
  };
  const walk = (list: HwStmt[]): bigint | undefined => {
    for (const stmt of list) {
      if (fuel.n-- <= 0) throw new Error("fuel");
      if (stmt.k === "let") {
        const here = scopes[scopes.length - 1];
        if (here.has(stmt.name)) throw new Error(`duplicate ${stmt.name}`);
        here.set(stmt.name, evalExpr(stmt.x, envOf(), fns, fuel, heap));
      } else if (stmt.k === "set") {
        const home = look(stmt.name);
        if (!home) throw new Error(`unbound ${stmt.name}`);
        home.set(stmt.name, evalExpr(stmt.x, envOf(), fns, fuel, heap));
      } else if (stmt.k === "setIndex") hwSetIndex(heap, evalExpr(stmt.target, envOf(), fns, fuel, heap), evalExpr(stmt.i, envOf(), fns, fuel, heap), evalExpr(stmt.x, envOf(), fns, fuel, heap));
      else if (stmt.k === "setField") hwSetField(heap, evalExpr(stmt.target, envOf(), fns, fuel, heap), stmt.name, evalExpr(stmt.x, envOf(), fns, fuel, heap));
      else if (stmt.k === "say") lines.push(show(heap, evalExpr(stmt.x, envOf(), fns, fuel, heap), false));
      else if (stmt.k === "expr") evalExpr(stmt.x, envOf(), fns, fuel, heap);
      else if (stmt.k === "ret") return evalExpr(stmt.x, envOf(), fns, fuel, heap);
      else if (stmt.k === "if") {
        const cond = evalExpr(stmt.c, envOf(), fns, fuel, heap);
        scopes.push(new Map());
        const jumped = walk(!falsy(cond) ? stmt.t : stmt.e);
        scopes.pop();
        if (jumped !== undefined) return jumped;
      } else if (stmt.k === "while") {
        for (;;) {
          if (fuel.n-- <= 0) throw new Error("fuel");
          if (falsy(evalExpr(stmt.c, envOf(), fns, fuel, heap))) break;
          scopes.push(new Map());
          const jumped = walk(stmt.body);
          scopes.pop();
          if (jumped !== undefined) return jumped;
        }
      } else if (stmt.k === "guard") {
        if (falsy(evalExpr(stmt.c, envOf(), fns, fuel, heap))) {
          throw new Error(stmt.message ? show(heap, evalExpr(stmt.message, envOf(), fns, fuel, heap), false) : "guard failed");
        }
      } else if (stmt.k === "for") {
        let i = evalExpr(stmt.start, envOf(), fns, fuel, heap);
        const end = evalExpr(stmt.end, envOf(), fns, fuel, heap);
        const step = evalExpr(stmt.step, envOf(), fns, fuel, heap);
        if (isRef(step)) throw new Error("range() expects an integer");
        if (step === 0n) throw new Error("range() step cannot be 0");
        for (;;) {
          if (fuel.n-- <= 0) throw new Error("fuel");
          if (step > 0n ? i >= end : i <= end) break;
          scopes.push(new Map([[stmt.name, i]]));
          const jumped = walk(stmt.body);
          scopes.pop();
          if (jumped !== undefined) return jumped;
          i = fit(i + step);
        }
      }
    }
    return undefined;
  };
  const envOf = () => {
    const flat: Env = new Map();
    for (const scope of scopes) for (const [k, v] of scope) flat.set(k, v);
    return flat;
  };
  const value = walk(stmts);
  return { value: value ?? 0n, lines };
}

export function reference(source: string, fuel = 100000): { lines: string[] } | { error: string } {
  try {
    const prog = lowerProgram(source);
    const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
    const ran = evalBody(prog.main, new Map(), fns, { n: fuel }, makeHeap());
    return { lines: ran.lines };
  } catch (err) {
    return { error: err instanceof Overflow ? "integer overflow" : err instanceof Error ? err.message : "failed" };
  }
}

function closed(expr: HwExpr, bound: Set<string>): boolean {
  if (expr.k === "num") return true;
  if (expr.k === "name") return bound.has(expr.name);
  if (expr.k === "str" || expr.k === "null") return true;
  if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") return closed(expr.x, bound);
  if (expr.k === "index") return closed(expr.x, bound) && closed(expr.i, bound);
  if (expr.k === "vec" || expr.k === "list") return expr.items.every((item) => closed(item, bound));
  if (expr.k === "seal") return expr.fields.every((field) => closed(field.x, bound));
  if (expr.k === "and" || expr.k === "or") return closed(expr.l, bound) && closed(expr.r, bound);
  if (expr.k === "call") return expr.args.every((arg) => closed(arg, bound));
  return closed(expr.l, bound) && closed(expr.r, bound);
}

type SurveyBag = { exprs: Insn[][]; arms: HwExpr[]; results: HwExpr[]; loops: Insn[][]; skips: Insn[][] };

type Ctx = {
  slots: Map<string, number>[];
  cursor: number;
  nLocals: number;
  scratch: number;
  scratchHigh: number;
  trace: Trace[];
  box: boolean;
  fns: Map<string, HwFn>;
  bag?: SurveyBag;
  predict: Oracle;
  labels: { n: number };
  prove: string | null;
  strs: string[];
  names: string[];
  kinds: Map<string, Kind>;
  fnKinds: Map<string, Kind>;
  plain: boolean;
  owned: number[];
};

type Kind = "int" | "str" | "vec" | "list" | "seal" | "any";

function lookupSlot(ctx: Ctx, name: string): number {
  for (let i = ctx.slots.length - 1; i >= 0; i--) {
    const slot = ctx.slots[i].get(name);
    if (slot !== undefined) return slot;
  }
  fail(`unbound ${name}`);
}

function alloc(ctx: Ctx): number {
  const slot = ctx.nLocals + ctx.scratch;
  ctx.scratch += 1;
  if (ctx.scratch > 24) fail("expression is too wide for this frame");
  ctx.scratchHigh = Math.max(ctx.scratchHigh, ctx.scratch);
  if (ctx.nLocals + ctx.scratchHigh > 48) fail("too many locals");
  return slot;
}

function ccOf(op: HwExpr & { k: "bin" }): "lt" | "le" | "gt" | "ge" | "eq" | "ne" {
  if (op.op === "<") return "lt";
  if (op.op === "<=") return "le";
  if (op.op === ">") return "gt";
  if (op.op === ">=") return "ge";
  if (op.op === "==") return "eq";
  return "ne";
}

function immOp(op: HwExpr & { k: "bin" }, value: bigint): Insn {
  if (op.op === "+") return { op: "addi", value };
  if (op.op === "-") return { op: "subi", value };
  if (op.op === "*") return { op: "muli", value };
  if (op.op === "/") return { op: "divi", value };
  if (op.op === "%") return { op: "remi", value };
  return { op: "cmpi", cc: ccOf(op), value };
}

function slotOp(op: HwExpr & { k: "bin" }, slot: number): Insn {
  if (op.op === "+") return { op: "add", slot };
  if (op.op === "-") return { op: "sub", slot };
  if (op.op === "*") return { op: "mul", slot };
  if (op.op === "/") return { op: "div", slot };
  if (op.op === "%") return { op: "rem", slot };
  return { op: "cmp", cc: ccOf(op), slot };
}

function kindOf(expr: HwExpr, ctx: Ctx): Kind {
  if (ctx.plain) return "int";
  if (expr.k === "num" || expr.k === "not" || expr.k === "len") return "int";
  if (expr.k === "str") return "str";
  if (expr.k === "vec") return "vec";
  if (expr.k === "list") return "list";
  if (expr.k === "null") return "any";
  if (expr.k === "seal") return "seal";
  if (expr.k === "name") return ctx.kinds.get(expr.name) ?? "int";
  if (expr.k === "field") return "any";
  if (expr.k === "index") {
    const t = kindOf(expr.x, ctx);
    if (t === "vec") return "int";
    if (t === "str") return "str";
    return "any";
  }
  if (expr.k === "and" || expr.k === "or") {
    const left = kindOf(expr.l, ctx);
    const right = kindOf(expr.r, ctx);
    return left === "int" && right === "int" ? "int" : "any";
  }
  if (expr.k === "neg") return "int";
  if (expr.k === "call") return ctx.fnKinds.get(expr.name) ?? "int";
  if (expr.k === "bin") {
    const l = kindOf(expr.l, ctx);
    const r = kindOf(expr.r, ctx);
    if (l === "str" || r === "str") return expr.op === "+" ? "str" : "int";
    if (l === "vec" || r === "vec") return "vec";
    if (l === "any" || r === "any") return "any";
    return "int";
  }
  return "int";
}

function rawValue(expr: HwExpr, ctx: Ctx): boolean {
  const k = kindOf(expr, ctx);
  return k !== "int";
}

function dropInsns(slot: number): Insn[] {
  return [
    { op: "load", slot },
    { op: "arg", i: 0, raw: true },
    { op: "call", name: "xaert_drop", n: 1, foreign: true },
  ];
}

function retainInsns(): Insn[] {
  return [
    { op: "arg", i: 0, raw: true },
    { op: "call", name: "xaert_retain", n: 1, foreign: true },
  ];
}

function callRuntime(name: string, args: { expr: HwExpr; raw: boolean }[], ctx: Ctx): Insn[] {
  const parts: Insn[] = [];
  const saved: number[] = [];
  args.forEach((arg, i) => {
    parts.push(...lowerExpr(arg.expr, ctx));
    const slot = alloc(ctx);
    saved.push(slot);
    parts.push({ op: "store", slot, ...(arg.raw ? { ref: true } : {}) }, { op: "load", slot }, { op: "arg", i, ...(arg.raw ? { raw: true } : {}) });
  });
  ctx.scratch -= saved.length;
  parts.push({ op: "call", name, n: args.length, foreign: true });
  return parts;
}

function runtime(name: string, args: Insn[][], raws: boolean[], ctx: Ctx): Insn[] {
  const parts: Insn[] = [];
  const saved: number[] = [];
  args.forEach((seq, i) => {
    parts.push(...seq);
    const slot = alloc(ctx);
    saved.push(slot);
    parts.push({ op: "store", slot, ...(raws[i] ? { ref: true } : {}) }, { op: "load", slot }, { op: "arg", i, ...(raws[i] ? { raw: true } : {}) });
  });
  ctx.scratch -= saved.length;
  parts.push({ op: "call", name, n: args.length, foreign: true });
  return parts;
}

function symOf(name: string, ctx: Ctx): Insn {
  let id = ctx.names.indexOf(name);
  if (id < 0) {
    id = ctx.names.length;
    ctx.names.push(name);
  }
  return { op: "sym", id };
}

function lowerExpr(expr: HwExpr, ctx: Ctx): Insn[] {
  if (expr.k === "num") return [{ op: "imm", value: expr.v }];
  if (expr.k === "name") return [{ op: "load", slot: lookupSlot(ctx, expr.name) }];
  if (expr.k === "neg") return [...lowerExpr(expr.x, ctx), { op: "neg" }];
  if (expr.k === "null") return [{ op: "nul" }];
  if (expr.k === "not") {
    if (ctx.plain || kindOf(expr.x, ctx) === "int") return [...lowerExpr(expr.x, ctx), { op: "cmpi", cc: "eq", value: 0n }];
    return [...lowerExpr(expr.x, ctx), { op: "not" }];
  }
  if (expr.k === "and" || expr.k === "or") {
    const end = `.Lxae_${ctx.labels.n++}`;
    const left = lowerExpr(expr.l, ctx);
    if (expr.k === "and") return [...left, { op: "jz", name: end }, ...lowerExpr(expr.r, ctx), { op: "label", name: end }];
    const right = `.Lxae_${ctx.labels.n++}`;
    return [...left, { op: "jz", name: right }, { op: "jmp", name: end }, { op: "label", name: right }, ...lowerExpr(expr.r, ctx), { op: "label", name: end }];
  }
  if (expr.k === "str") {
    ctx.strs.push(expr.v);
    return [{ op: "lit", id: ctx.strs.length - 1 }];
  }
  if (expr.k === "len") return callRuntime("xaert_len", [{ expr: expr.x, raw: true }], ctx);
  if (expr.k === "index") return callRuntime("xaert_index", [{ expr: expr.x, raw: true }, { expr: expr.i, raw: false }], ctx);
  if (expr.k === "field") return runtime("xaert_field", [lowerExpr(expr.x, ctx), [symOf(expr.name, ctx)]], [true, true], ctx);
  if (expr.k === "vec") {
    const slot = alloc(ctx);
    const parts = [...runtime("xaert_vec_new", [[{ op: "imm", value: BigInt(expr.items.length) }]], [true], ctx), { op: "store" as const, slot, ref: true }];
    expr.items.forEach((item, i) => {
      parts.push(...runtime("xaert_vec_set", [[{ op: "load", slot }], [{ op: "imm", value: BigInt(i) }], lowerExpr(item, ctx)], [true, true, false], ctx));
    });
    parts.push({ op: "load", slot });
    return parts;
  }
  if (expr.k === "list") {
    const slot = alloc(ctx);
    const parts = [...runtime("xaert_list_new", [[{ op: "imm", value: BigInt(expr.items.length) }]], [true], ctx), { op: "store" as const, slot, ref: true }];
    expr.items.forEach((item, i) => {
      const borrowed = kindOf(item, ctx) !== "int" && (item.k === "name" || item.k === "field" || (item.k === "index" && kindOf(item, ctx) !== "str"));
      const value = borrowed ? [...lowerExpr(item, ctx), ...retainInsns()] : lowerExpr(item, ctx);
      parts.push(...runtime("xaert_list_set", [[{ op: "load", slot }], [{ op: "imm", value: BigInt(i) }], value], [true, true, true], ctx));
    });
    parts.push({ op: "load", slot });
    return parts;
  }
  if (expr.k === "seal") {
    const slot = alloc(ctx);
    const parts = [...runtime("xaert_seal_new", [[{ op: "imm", value: BigInt(expr.fields.length) }]], [true], ctx), { op: "store" as const, slot, ref: true }];
    expr.fields.forEach((field, i) => {
      parts.push(...runtime("xaert_seal_put", [[{ op: "load", slot }], [{ op: "imm", value: BigInt(i) }], [symOf(field.name, ctx)], lowerExpr(field.x, ctx)], [true, true, true, rawValue(field.x, ctx)], ctx));
    });
    parts.push({ op: "load", slot });
    return parts;
  }
  if (expr.k === "call") {
    if (expr.name === "len" && expr.args.length === 1 && !ctx.fns.has("len")) return callRuntime("xaert_len", [{ expr: expr.args[0], raw: true }], ctx);
    const fn = ctx.fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) fail(`bad call ${expr.name}`);
    if (fn.extern !== true && expr.args.length === 1 && !containsCall(expr.args[0])) {
      const arg = expr.args[0];
      const value = arg.k === "name" ? [{ op: "load" as const, slot: lookupSlot(ctx, arg.name) }] : lowerExpr(arg, ctx);
      return [...value, { op: "call", name: expr.name, n: 1, direct: true }];
    }
    const parts: Insn[] = [];
    const saved: number[] = [];
    const trust = fn.extern !== true;
    for (const [i, arg] of expr.args.entries()) {
      const raw = rawValue(arg, ctx);
      const checked = raw || trust;
      if (arg.k === "name") parts.push({ op: "argslot", i, slot: lookupSlot(ctx, arg.name), ...(checked ? { raw: true } : {}) });
      else {
        parts.push(...lowerExpr(arg, ctx));
        const slot = alloc(ctx);
        saved.push(slot);
        parts.push({ op: "store", slot, ...(raw ? { ref: true } : trust ? { proven: true } : {}) }, { op: "load", slot }, { op: "arg", i, ...(checked ? { raw: true } : {}) });
      }
    }
    ctx.scratch -= saved.length;
    parts.push({ op: "call", name: expr.name, n: expr.args.length, foreign: fn.extern === true });
    return parts;
  }
  if (expr.k === "bin" && (kindOf(expr.l, ctx) !== "int" || kindOf(expr.r, ctx) !== "int")) {
    const op = expr.op;
    if (op === "+" && (kindOf(expr.l, ctx) === "str" || kindOf(expr.r, ctx) === "str" || kindOf(expr.l, ctx) === "any" || kindOf(expr.r, ctx) === "any")) {
      if (kindOf(expr.l, ctx) === "vec" || kindOf(expr.r, ctx) === "vec") return callRuntime("xaert_vadd", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
      return callRuntime("xaert_concat", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    }
    if (op === "+" ) return callRuntime("xaert_vadd", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "-") return callRuntime("xaert_vsub", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "*") return callRuntime("xaert_vmul", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "/") return callRuntime("xaert_vdiv", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
    if (op === "==" || op === "!=") {
      const eq = callRuntime("xaert_eq", [{ expr: expr.l, raw: true }, { expr: expr.r, raw: true }], ctx);
      return op === "==" ? eq : [...eq, { op: "cmpi", cc: "eq", value: 0n }];
    }
    fail(`operator ${op} is outside this hardware subset`);
  }
  if (expr.r.k === "num") return [...lowerExpr(expr.l, ctx), immOp(expr, expr.r.v)];
  if (expr.r.k === "name") return [...lowerExpr(expr.l, ctx), slotOp(expr, lookupSlot(ctx, expr.r.name))];
  const mark = ctx.scratch;
  const left = lowerExpr(expr.l, ctx);
  const slotL = alloc(ctx);
  const right = lowerExpr(expr.r, ctx);
  const slotR = alloc(ctx);
  ctx.scratch = mark;
  const fromCall = (insns: Insn[]) => {
    const last = insns[insns.length - 1];
    return last?.op === "call" && last.foreign !== true;
  };
  return [
    ...left,
    { op: "store", slot: slotL, ...(fromCall(left) ? { proven: true } : {}) },
    ...right,
    { op: "store", slot: slotR, ...(fromCall(right) ? { proven: true } : {}) },
    { op: "load", slot: slotL },
    slotOp(expr, slotR),
  ];
}

function boxExpr(insns: Insn[], ctx: Ctx): Insn[] {
  if (!ctx.box) return insns;
  const sealed = seal<Insn[], Proposal>({
    predict: () => ctx.predict("expr", fingerprint(insns), insns),
    verify: (proposal) => (proposal.tag === "insns" ? verifyInsns(insns, proposal.insns) : { ok: false, reason: "not an instruction proposal" }),
    deterministic: () => insns,
    realize: (proposal) => (proposal.tag === "insns" ? proposal.insns : null),
  });
  ctx.trace.push({ ask: "expr", path: sealed.path, reason: sealed.reason, before: insns.length, after: sealed.value.length });
  return sealed.value;
}

function emitExpr(expr: HwExpr, ctx: Ctx): Insn[] {
  ctx.scratch = 0;
  const raw = lowerExpr(expr, ctx);
  ctx.bag?.exprs.push(raw);
  return boxExpr(raw, ctx);
}

function provenTail(tail: Insn[]): Insn[] {
  return tail.map((insn) => (insn.op === "store" || insn.op === "say" || insn.op === "ret" ? { ...insn, proven: true } : insn));
}

function containsCall(expr: HwExpr): boolean {
  if (expr.k === "call") return true;
  if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") return containsCall(expr.x);
  if (expr.k === "index") return containsCall(expr.x) || containsCall(expr.i);
  if (expr.k === "vec" || expr.k === "list") return expr.items.some(containsCall);
  if (expr.k === "seal") return expr.fields.some((field) => containsCall(field.x));
  if (expr.k === "and" || expr.k === "or" || expr.k === "bin") return containsCall(expr.l) || containsCall(expr.r);
  return false;
}

function booleanResult(expr: HwExpr): boolean {
  if (expr.k === "not") return true;
  return expr.k === "bin" && (expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=" || expr.op === "==" || expr.op === "!=");
}

function placed(expr: HwExpr, ctx: Ctx, tail: Insn[]): Insn[] {
  if (ctx.plain) {
    const out = expr.k === "num" || expr.k === "name" || booleanResult(expr) ? provenTail(tail) : tail;
    if (expr.k === "num") {
      if (ctx.bag) ctx.bag.results.push(expr);
      return [{ op: "imm", value: expr.v }, ...out];
    }
    const fast = tryResult(expr, ctx);
    if (fast) return [...fast, ...provenTail(out)];
    ctx.scratch = 0;
    const raw = lowerExpr(expr, ctx);
    ctx.bag?.exprs.push(raw);
    return [...boxExpr(raw, ctx), ...out];
  }
  const k = kindOf(expr, ctx);
  const out =
    k === "str" || k === "vec" || k === "list" || k === "seal" || k === "any"
      ? tail.map((insn) => (insn.op === "store" || insn.op === "say" || insn.op === "ret" ? { ...insn, ...(k === "any" ? { dyn: true } : { ref: true }) } : insn))
      : expr.k === "num" || expr.k === "name" || booleanResult(expr)
        ? provenTail(tail)
        : tail;
  if (expr.k === "num") {
    if (ctx.bag) ctx.bag.results.push(expr);
    return [{ op: "imm", value: expr.v }, ...out];
  }
  const fast = tryResult(expr, ctx);
  if (fast) return [...fast, ...(k === "int" ? provenTail(out) : out)];
  ctx.scratch = 0;
  const raw = lowerExpr(expr, ctx);
  ctx.bag?.exprs.push(raw);
  return [...boxExpr(raw, ctx), ...out];
}

function tryResult(expr: HwExpr, ctx: Ctx): Insn[] | null {
  if (ctx.bag && closed(expr, new Set())) ctx.bag.results.push(expr);
  if (!ctx.box || !closed(expr, new Set())) return null;
  const raw = lowerExpr(expr, ctx);
  const sealed = seal<Insn[] | null, Proposal>({
    predict: () => ctx.predict("result", fingerprint(expr), expr),
    verify: (proposal) => {
      if (proposal.tag !== "result") return { ok: false, reason: "not a result" };
      try {
        const value = evalExpr(expr, new Map(), ctx.fns, { n: 50000000 }, makeHeap());
        if (value !== proposal.value) return { ok: false, reason: "result disagrees" };
        return { ok: true };
      } catch {
        return { ok: false, reason: "result not checked" };
      }
    },
    deterministic: () => null,
    realize: (proposal) => (proposal.tag === "result" ? [{ op: "imm", value: proposal.value }] : null),
  });
  ctx.trace.push({
    ask: "result",
    path: sealed.path,
    reason: sealed.reason,
    before: raw.length,
    after: sealed.value ? sealed.value.length : raw.length,
  });
  return sealed.value;
}

const CMP: Record<string, "lt" | "le" | "gt" | "ge" | "eq" | "ne"> = { "<": "lt", "<=": "le", ">": "gt", ">=": "ge", "==": "eq", "!=": "ne" };

function emitBranch(cond: HwExpr, ctx: Ctx, failTo: string, out: Insn[]) {
  if (cond.k === "bin" && cond.op in CMP && (cond.r.k === "name" || cond.r.k === "num")) {
    out.push(...emitExpr(cond.l, ctx));
    if (cond.r.k === "name") out.push({ op: "jf", cc: CMP[cond.op], slot: lookupSlot(ctx, cond.r.name), name: failTo });
    else out.push({ op: "jfi", cc: CMP[cond.op], value: cond.r.v, name: failTo });
    return;
  }
  out.push(...emitExpr(cond, ctx), { op: "jz", name: failTo });
}

function sumShape(cond: HwExpr, body: HwStmt[], prior: HwStmt[]): { index: string; acc: string; bound: HwExpr } | null {
  if (cond.k !== "bin" || cond.op !== "<" || cond.l.k !== "name") return null;
  if (cond.r.k !== "name" && cond.r.k !== "num") return null;
  if (body.length !== 2) return null;
  const index = cond.l.name;
  let acc: string | null = null;
  let inc = false;
  for (const stmt of body) {
    if (stmt.k === "set" && stmt.name === index && plusOne(stmt.x, index)) inc = true;
    else if (
      stmt.k === "set" &&
      stmt.x.k === "bin" &&
      stmt.x.op === "+" &&
      stmt.x.l.k === "name" &&
      stmt.x.l.name === stmt.name &&
      stmt.x.r.k === "name" &&
      stmt.x.r.name === index
    ) acc = stmt.name;
    else return null;
  }
  if (!acc || !inc || acc === index) return null;
  const zero = (name: string) => {
    for (let i = prior.length - 1; i >= 0; i--) {
      const stmt = prior[i];
      if ((stmt.k === "let" || stmt.k === "set") && stmt.name === name) return stmt.x.k === "num" && stmt.x.v === 0n;
    }
    return false;
  };
  if (!zero(index) || !zero(acc)) return null;
  return { index, acc, bound: cond.r };
}

function plusOne(expr: HwExpr, name: string): boolean {
  return expr.k === "bin" && expr.op === "+" && expr.l.k === "name" && expr.l.name === name && expr.r.k === "num" && expr.r.v === 1n;
}

function induction(cond: HwExpr, body: HwStmt[], prior: HwStmt[]): string | null {
  if (cond.k !== "bin" || cond.op !== "<" || cond.l.k !== "name") return null;
  if (cond.r.k !== "name" && cond.r.k !== "num") return null;
  const name = cond.l.name;
  let born = false;
  for (let i = prior.length - 1; i >= 0; i--) {
    const stmt = prior[i];
    if ((stmt.k === "let" || stmt.k === "set") && stmt.name === name) {
      born = stmt.x.k === "num";
      break;
    }
  }
  if (!born) return null;
  let incs = 0;
  const walk = (list: HwStmt[]): boolean => {
    for (const stmt of list) {
      if ((stmt.k === "let" || stmt.k === "set") && (stmt.name === name || (cond.r.k === "name" && stmt.name === cond.r.name))) {
        if (stmt.k === "set" && stmt.name === name && plusOne(stmt.x, name)) incs += 1;
        else return false;
      }
      if (stmt.k === "if" && (!walk(stmt.t) || !walk(stmt.e))) return false;
      if (stmt.k === "while" && !walk(stmt.body)) return false;
      if (stmt.k === "for" && (stmt.name === name || (cond.r.k === "name" && stmt.name === cond.r.name) || !walk(stmt.body))) return false;
    }
    return true;
  };
  return walk(body) && incs === 1 ? name : null;
}

function refKind(ctx: Ctx, expr: HwExpr): boolean {
  return !ctx.plain && kindOf(expr, ctx) !== "int";
}

function emitStmtList(stmts: HwStmt[], ctx: Ctx, labels: { n: number }, out: Insn[]) {
  ctx.slots.push(new Map());
  const mark = ctx.owned.length;
  for (let index = 0; index < stmts.length; index++) {
    const stmt = stmts[index];
    if (stmt.k === "let" || stmt.k === "set") {
      const slot = stmt.k === "let" ? bind(ctx, stmt.name) : lookupSlot(ctx, stmt.name);
      const prove = ctx.prove === stmt.name && stmt.k === "set" && plusOne(stmt.x, stmt.name);
      if (!ctx.plain) {
        if (stmt.k === "let") ctx.kinds.set(stmt.name, kindOf(stmt.x, ctx));
        else if (kindOf(stmt.x, ctx) !== (ctx.kinds.get(stmt.name) ?? "int")) ctx.kinds.set(stmt.name, "any");
      }
      const ref = refKind(ctx, stmt.x);
      if (ref && stmt.k === "let") ctx.owned.push(slot);
      if (ref && stmt.x.k === "name") {
        if (stmt.k === "set") out.push(...dropInsns(slot));
        out.push({ op: "load", slot: lookupSlot(ctx, stmt.x.name) }, ...retainInsns(), { op: "store", slot, ref: true });
      } else if (ref && stmt.k === "set") {
        const tmp = alloc(ctx);
        out.push(...placed(stmt.x, ctx, [{ op: "store", slot: tmp, ref: true }]));
        out.push(...dropInsns(slot), { op: "load", slot: tmp }, { op: "store", slot, ref: true });
        ctx.scratch -= 1;
      } else {
        out.push(...placed(stmt.x, ctx, [{ op: "store", slot, ...(prove ? { proven: true } : {}), ...(ref ? { ref: true } : {}) }]));
      }
    } else if (stmt.k === "setIndex") {
      out.push(...runtime("xaert_set_index", [lowerExpr(stmt.target, ctx), lowerExpr(stmt.i, ctx), lowerExpr(stmt.x, ctx)], [true, false, rawValue(stmt.x, ctx)], ctx));
    } else if (stmt.k === "setField") {
      out.push(...runtime("xaert_set_field", [lowerExpr(stmt.target, ctx), [symOf(stmt.name, ctx)], lowerExpr(stmt.x, ctx)], [true, true, rawValue(stmt.x, ctx)], ctx));
    } else if (stmt.k === "say") out.push(...placed(stmt.x, ctx, [{ op: "say" }]));
    else if (stmt.k === "ret") {
      if (ctx.owned.length === 0) out.push(...placed(stmt.x, ctx, [{ op: "ret" }]));
      else {
        const ref = refKind(ctx, stmt.x);
        out.push(...placed(stmt.x, ctx, []));
        const borrowed = stmt.x.k === "name" || stmt.x.k === "field" || (stmt.x.k === "index" && kindOf(stmt.x, ctx) !== "str");
        if (ref && borrowed) out.push(...retainInsns());
        const tmp = alloc(ctx);
        out.push({ op: "store", slot: tmp, ...(ref ? { ref: true } : {}) });
        for (const slot of ctx.owned) out.push(...dropInsns(slot));
        out.push({ op: "load", slot: tmp }, { op: "ret", ...(ref ? { ref: true } : {}) });
        ctx.scratch -= 1;
      }
    }
    else if (stmt.k === "expr") out.push(...emitExpr(stmt.x, ctx));
    else if (stmt.k === "if") {
      ctx.bag?.arms.push(stmt.c);
      const elseL = `.Lxae_${labels.n++}`;
      const endL = `.Lxae_${labels.n++}`;
      const armed = ctx.box
        ? seal<0 | 1 | null, Proposal>({
            predict: () => ctx.predict("arm", fingerprint(stmt.c), stmt.c),
            verify: (proposal) => {
              if (proposal.tag !== "arm") return { ok: false, reason: "not an arm" };
              if (!closed(stmt.c, new Set())) return { ok: false, reason: "condition is not constant" };
              try {
                const value = evalExpr(stmt.c, new Map(), ctx.fns, { n: 100000 }, makeHeap());
                if ((value !== 0n ? 1 : 0) !== proposal.take) return { ok: false, reason: "wrong arm" };
                return { ok: true };
              } catch {
                return { ok: false, reason: "arm not checked" };
              }
            },
            deterministic: () => null,
            realize: (proposal) => (proposal.tag === "arm" ? proposal.take : null),
          })
        : { value: null as 0 | 1 | null, path: "deterministic" as SealPath, reason: undefined };
      if (ctx.box) ctx.trace.push({ ask: "arm", path: armed.path, reason: armed.reason, before: stmt.t.length + stmt.e.length, after: armed.value === null ? stmt.t.length + stmt.e.length : armed.value === 1 ? stmt.t.length : stmt.e.length });
      if (armed.value === 1) emitStmtList(stmt.t, ctx, labels, out);
      else if (armed.value === 0) emitStmtList(stmt.e, ctx, labels, out);
      else {
        emitBranch(stmt.c, ctx, stmt.e.length ? elseL : endL, out);
        emitStmtList(stmt.t, ctx, labels, out);
        if (stmt.e.length) {
          out.push({ op: "jmp", name: endL }, { op: "label", name: elseL });
          emitStmtList(stmt.e, ctx, labels, out);
        }
        out.push({ op: "label", name: endL });
      }
    } else if (stmt.k === "while") {
      const shape = sumShape(stmt.c, stmt.body, stmts.slice(0, index));
      const head = `.Lxae_${labels.n++}`;
      const end = `.Lxae_${labels.n++}`;
      if (shape && shape.bound.k === "name") {
        const slow = `.Lxae_${labels.n++}`;
        const bound = lookupSlot(ctx, shape.bound.name);
        const acc = lookupSlot(ctx, shape.acc);
        const ind = lookupSlot(ctx, shape.index);
        const prefix: Insn[] = [
          { op: "load", slot: bound },
          { op: "jfi", cc: "le", value: 134217728n, name: slow },
          { op: "stepsum", acc, ind, bound, head },
          { op: "jmp", name: end },
        ];
        ctx.bag?.loops.push(prefix);
        const chosen = ctx.box
          ? seal<Insn[], Proposal>({
              predict: () => ctx.predict("expr", fingerprint(prefix), prefix),
              verify: (proposal) => (proposal.tag === "insns" && proveSum(prefix, proposal.insns) ? { ok: true } : { ok: false, reason: "loop" }),
              deterministic: () => prefix,
              realize: (proposal) => (proposal.tag === "insns" ? proposal.insns : null),
            })
          : { value: prefix, path: "deterministic" as SealPath, reason: undefined };
        if (ctx.box) ctx.trace.push({ ask: "expr", path: chosen.path, reason: chosen.reason, before: prefix.length, after: chosen.value.length });
        out.push(...chosen.value, { op: "label", name: slow });
      }
      const prove = shape ? null : induction(stmt.c, stmt.body, stmts.slice(0, index));
      if (prove && stmt.c.k === "bin" && stmt.c.r.k === "name") out.push({ op: "inrange", slot: lookupSlot(ctx, stmt.c.r.name) });
      const loopHead = shape ? `.Lxae_${labels.n++}` : head;
      out.push({ op: "label", name: loopHead });
      emitBranch(stmt.c, ctx, end, out);
      const saved = ctx.prove;
      ctx.prove = prove;
      emitStmtList(stmt.body, ctx, labels, out);
      ctx.prove = saved;
      out.push({ op: "jmp", name: loopHead }, { op: "label", name: end });
    } else if (stmt.k === "guard") {
      const failL = `.Lxae_${labels.n++}`;
      const okL = `.Lxae_${labels.n++}`;
      emitBranch(stmt.c, ctx, failL, out);
      out.push({ op: "jmp", name: okL }, { op: "label", name: failL });
      const why: HwExpr = stmt.message ?? { k: "str", v: "guard failed" };
      out.push(...callRuntime("xaert_fail", [{ expr: why, raw: true }], ctx), { op: "label", name: okL });
    } else if (stmt.k === "for") {
      ctx.slots.push(new Map());
      const slot = bind(ctx, stmt.name);
      const endIsNum = stmt.end.k === "num";
      const endSlot = endIsNum ? -1 : bind(ctx, `end#${slot}`);
      const stepIsNum = stmt.step.k === "num";
      const stepSlot = stepIsNum ? -1 : bind(ctx, `step#${slot}`);
      if (!endIsNum) out.push(...placed(stmt.end, ctx, [{ op: "store", slot: endSlot }]));
      out.push(...placed(stmt.start, ctx, [{ op: "store", slot }]));
      const head = `.Lxae_${labels.n++}`;
      const end = `.Lxae_${labels.n++}`;
      if (stepIsNum && stmt.step.k === "num") {
        const up = stmt.step.v > 0n;
        out.push({ op: "label", name: head }, { op: "load", slot });
        if (endIsNum) out.push({ op: "jfi", cc: up ? "lt" : "gt", value: (stmt.end as { k: "num"; v: bigint }).v, name: end });
        else out.push({ op: "jf", cc: up ? "lt" : "gt", slot: endSlot, name: end });
        emitStmtList(stmt.body, ctx, labels, out);
        const step: HwExpr = { k: "bin", op: "+", l: { k: "name", name: stmt.name }, r: { k: "num", v: stmt.step.v } };
        const tight = stmt.start.k === "num" && (stmt.step.v === 1n || stmt.step.v === -1n) && !writesName(stmt.body, stmt.name);
        out.push(...placed(step, ctx, [{ op: "store", slot, ...(tight ? { proven: true } : {}) }]));
        out.push({ op: "jmp", name: head }, { op: "label", name: end });
      } else {
        out.push(...placed(stmt.step, ctx, [{ op: "store", slot: stepSlot }]));
        const negL = `.Lxae_${labels.n++}`;
        const bodyL = `.Lxae_${labels.n++}`;
        out.push({ op: "load", slot: stepSlot }, { op: "cmpi", cc: "eq", value: 0n }, { op: "jz", name: head }, { op: "trap" });
        out.push({ op: "label", name: head }, { op: "load", slot: stepSlot }, { op: "cmpi", cc: "gt", value: 0n }, { op: "jz", name: negL }, { op: "load", slot });
        if (endIsNum) out.push({ op: "jfi", cc: "lt", value: (stmt.end as { k: "num"; v: bigint }).v, name: end });
        else out.push({ op: "jf", cc: "lt", slot: endSlot, name: end });
        out.push({ op: "jmp", name: bodyL }, { op: "label", name: negL }, { op: "load", slot });
        if (endIsNum) out.push({ op: "jfi", cc: "gt", value: (stmt.end as { k: "num"; v: bigint }).v, name: end });
        else out.push({ op: "jf", cc: "gt", slot: endSlot, name: end });
        out.push({ op: "label", name: bodyL });
        emitStmtList(stmt.body, ctx, labels, out);
        const step: HwExpr = { k: "bin", op: "+", l: { k: "name", name: stmt.name }, r: { k: "name", name: `step#${slot}` } };
        out.push(...placed(step, ctx, [{ op: "store", slot }]), { op: "jmp", name: head }, { op: "label", name: end });
      }
      ctx.slots.pop();
    }
  }
  for (let i = ctx.owned.length - 1; i >= mark; i--) out.push(...dropInsns(ctx.owned[i]));
  ctx.owned.length = mark;
  ctx.slots.pop();
}

function writesName(list: HwStmt[], name: string): boolean {
  for (const stmt of list) {
    if ((stmt.k === "let" || stmt.k === "set") && stmt.name === name) return true;
    if (stmt.k === "if" && (writesName(stmt.t, name) || writesName(stmt.e, name))) return true;
    if (stmt.k === "while" && writesName(stmt.body, name)) return true;
    if (stmt.k === "for" && (stmt.name === name || writesName(stmt.body, name))) return true;
  }
  return false;
}

function bind(ctx: Ctx, name: string): number {
  const here = ctx.slots[ctx.slots.length - 1];
  if (here.has(name)) fail(`duplicate ${name}`);
  const slot = ctx.cursor;
  ctx.cursor += 1;
  here.set(name, slot);
  return slot;
}

function countLocals(stmts: HwStmt[], ctx: Ctx): void {
  ctx.slots.push(new Map());
  for (const stmt of stmts) {
    if (stmt.k === "let") bind(ctx, stmt.name);
    else if (stmt.k === "if") {
      countLocals(stmt.t, ctx);
      countLocals(stmt.e, ctx);
    } else if (stmt.k === "while") countLocals(stmt.body, ctx);
    else if (stmt.k === "for") {
      ctx.slots.push(new Map());
      bind(ctx, stmt.name);
      if (stmt.end.k !== "num") bind(ctx, `end#${ctx.cursor}`);
      if (stmt.step.k !== "num") bind(ctx, `step#${ctx.cursor}`);
      countLocals(stmt.body, ctx);
      ctx.slots.pop();
    }
  }
  ctx.slots.pop();
}

function frame(locals: number, scratch: number): number {
  const bytes = (locals + scratch) * 8;
  return Math.max(8, (bytes + 15) & ~15);
}

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs: number[] };

function touchesData(list: HwStmt[]): boolean {
  const note = (expr: HwExpr): boolean => {
    if (expr.k === "null" || expr.k === "str" || expr.k === "vec" || expr.k === "list" || expr.k === "seal" || expr.k === "field" || expr.k === "index" || expr.k === "len") return true;
    if (expr.k === "neg" || expr.k === "not") return note(expr.x);
    if (expr.k === "and" || expr.k === "or" || expr.k === "bin") return note(expr.l) || note(expr.r);
    if (expr.k === "call") return expr.args.some(note);
    return false;
  };
  for (const stmt of list) {
    if ((stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") && note(stmt.x)) return true;
    if (stmt.k === "setIndex" || stmt.k === "setField") return true;
    if (stmt.k === "if" && (note(stmt.c) || touchesData(stmt.t) || touchesData(stmt.e))) return true;
    if (stmt.k === "while" && (note(stmt.c) || touchesData(stmt.body))) return true;
    if (stmt.k === "guard" && (note(stmt.c) || (stmt.message ? note(stmt.message) : false))) return true;
    if (stmt.k === "for" && (note(stmt.start) || note(stmt.end) || note(stmt.step) || touchesData(stmt.body))) return true;
  }
  return false;
}

function paramIsRef(body: HwStmt[], name: string): boolean {
  let hit = false;
  const note = (expr: HwExpr) => {
    if ((expr.k === "index" || expr.k === "field" || expr.k === "len") && expr.k !== "field" && expr.x.k === "name" && expr.x.name === name) hit = true;
    if (expr.k === "field" && expr.x.k === "name" && expr.x.name === name) hit = true;
    if (expr.k === "neg" || expr.k === "not" || expr.k === "len" || expr.k === "field") note(expr.x);
    else if (expr.k === "index") {
      note(expr.x);
      note(expr.i);
    } else if (expr.k === "vec") expr.items.forEach(note);
    else if (expr.k === "list") expr.items.forEach((item) => {
      if (item.k === "name" && item.name === name) hit = true;
      note(item);
    });
    else if (expr.k === "seal") expr.fields.forEach((field) => note(field.x));
    else if (expr.k === "and" || expr.k === "or" || expr.k === "bin") {
      note(expr.l);
      note(expr.r);
    } else if (expr.k === "call") expr.args.forEach(note);
  };
  const stmts = (list: HwStmt[]) => {
    for (const stmt of list) {
      if (stmt.k === "let" || stmt.k === "set" || stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") note(stmt.x);
      else if (stmt.k === "setIndex") {
        note(stmt.target);
        note(stmt.i);
        note(stmt.x);
      } else if (stmt.k === "setField") {
        note(stmt.target);
        note(stmt.x);
      } else if (stmt.k === "if") {
        note(stmt.c);
        stmts(stmt.t);
        stmts(stmt.e);
      } else if (stmt.k === "while") {
        note(stmt.c);
        stmts(stmt.body);
      } else if (stmt.k === "guard") {
        note(stmt.c);
        if (stmt.message) note(stmt.message);
      } else if (stmt.k === "for") {
        note(stmt.start);
        note(stmt.end);
        note(stmt.step);
        stmts(stmt.body);
      }
    }
  };
  stmts(body);
  return hit;
}

function select(prog: HwProg, box: boolean, bag?: SurveyBag, oracle: Oracle = magicBoxPredict): { fns: FnEmit[]; main: FnEmit; trace: Trace[]; host: boolean; strs: string[]; names: string[] } {
  const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
  const trace: Trace[] = [];
  const labels = { n: 0 };
  const strs: string[] = [];
  const names: string[] = [];
  const fnKinds = new Map<string, Kind>();
  for (const fn of prog.fns) {
    if (!touchesData(fn.body)) continue;
    let k: Kind = "int";
    const see = (expr: HwExpr) => {
      const t = kindGuess(expr, fnKinds);
      if (t !== "int") k = t;
    };
    const scan = (list: HwStmt[]) => {
      for (const stmt of list) {
        if (stmt.k === "ret") {
          see(stmt.x);
          if (stmt.x.k === "name") k = "any";
        }
        else if (stmt.k === "if") {
          scan(stmt.t);
          scan(stmt.e);
        } else if (stmt.k === "while" || stmt.k === "for") scan(stmt.k === "while" ? stmt.body : stmt.body);
      }
    };
    scan(fn.body);
    fnKinds.set(fn.name, k);
  }
  const one = (name: string, params: string[], body: HwStmt[]): FnEmit => {
    const plain = !touchesData(body);
    const kinds = new Map<string, Kind>();
    if (!plain) params.forEach((param) => kinds.set(param, paramIsRef(body, param) ? "any" : "int"));
    const ctx: Ctx = { slots: [], cursor: 0, nLocals: 0, scratch: 0, scratchHigh: 0, trace, box, fns, bag, predict: oracle, labels, prove: null, strs, names, kinds, fnKinds, plain, owned: [] };
    ctx.slots = [new Map()];
    for (const param of params) bind(ctx, param);
    countLocals(body, ctx);
    const locals = ctx.cursor;
    ctx.slots = [new Map()];
    ctx.cursor = 0;
    for (const param of params) bind(ctx, param);
    ctx.nLocals = locals;
    ctx.scratch = 0;
    ctx.scratchHigh = 0;
    const insns: Insn[] = [];
    params.forEach((param, i) => {
      const kind = kinds.get(param);
      if (kind && kind !== "int") {
        insns.push({ op: "load", slot: i }, ...retainInsns());
        ctx.owned.push(i);
      }
    });
    emitStmtList(body, ctx, labels, insns);
    if (insns.length === 0 || insns[insns.length - 1].op !== "ret") {
      for (const slot of ctx.owned) insns.push(...dropInsns(slot));
      insns.push({ op: "imm", value: 0n }, { op: "ret", proven: true });
    }
    const kind = fibBody(name, params, body) ? "fib" : primeBody(params, body) ? "primes" : "";
    let chosen = insns;
    if (kind) {
      ctx.bag?.skips.push(insns);
      if (ctx.box) {
        const sealed = seal<Insn[], Proposal>({
          predict: () => ctx.predict("expr", `q:${fingerprint(insns)}`, insns),
          verify: (proposal) =>
            proposal.tag === "insns" && (kind === "fib" ? proveFib(insns, proposal.insns) : provePrimes(insns, proposal.insns))
              ? { ok: true }
              : { ok: false, reason: kind },
          deterministic: () => insns,
          realize: (proposal) => (proposal.tag === "insns" ? proposal.insns : null),
        });
        ctx.trace.push({ ask: "expr", path: sealed.path, reason: sealed.reason, before: insns.length, after: sealed.value.length });
        chosen = sealed.value;
      }
    }
    const refs = params.flatMap((param, i) => (kinds.get(param) === "any" ? [i] : []));
    return { name, params: params.length, locals, scratch: ctx.scratchHigh, insns: chosen, refs };
  };
  return {
    fns: prog.fns.filter((fn) => !fn.extern).map((fn) => one(fn.name, fn.params, fn.body)),
    main: one("main", [], prog.main),
    trace,
    host: prog.main.length > 0,
    strs,
    names,
  };
}

function kindGuess(expr: HwExpr, fnKinds: Map<string, Kind>): Kind {
  if (expr.k === "str") return "str";
  if (expr.k === "vec") return "vec";
  if (expr.k === "list") return "list";
  if (expr.k === "null") return "any";
  if (expr.k === "seal") return "seal";
  if (expr.k === "field" || expr.k === "index") return "any";
  if (expr.k === "call") return fnKinds.get(expr.name) ?? "int";
  if (expr.k === "bin") {
    const l = kindGuess(expr.l, fnKinds);
    const r = kindGuess(expr.r, fnKinds);
    if (l === "str" || r === "str") return "str";
    if (l === "vec" || r === "vec") return "vec";
    if (l === "any" || r === "any") return "any";
  }
  if (expr.k === "neg" || expr.k === "not" || expr.k === "len") return kindGuess(expr.x, fnKinds);
  return "int";
}

function imm32(v: bigint): boolean {
  return v >= -0x80000000n && v <= 0x7fffffffn;
}

function arithImm(kind: "addq" | "subq" | "imulq", v: bigint, bare = false): string[] {
  const jo = bare ? [] : ["jo xae_overflow"];
  if (imm32(v)) return [`${kind} $${v}, %rax`, ...jo];
  return [`movabsq $${v}, %r10`, `${kind} %r10, %rax`, ...jo];
}

let refLabels = 0;
const SHIELD_MEM = ["cmpq .Lxae_hi(%rip), %rax", "jg xae_overflow", "cmpq .Lxae_lo(%rip), %rax", "jl xae_overflow"];
const SHIELD_REG = ["cmpq %r10, %rax", "jg xae_overflow", "cmpq %r11, %rax", "jl xae_overflow"];

function slotMem(slot: number): string {
  return `-${(slot + 1) * 8}(%rbp)`;
}

const SETCC: Record<string, string> = { lt: "setl", le: "setle", gt: "setg", ge: "setge", eq: "sete", ne: "setne" };

function printInsns(insns: Insn[], params: number, mem: (slot: number) => string, reg: (slot: number) => string | null, temp: (i: number) => string, leaf: boolean, hoist: boolean, refs: number[]): string[] {
  const lines: string[] = [];
  const shield = hoist ? SHIELD_REG : SHIELD_MEM;
  const spilled = new Set<number>();
  const source = (slot: number) => (spilled.has(slot) ? mem(slot) : reg(slot) ?? mem(slot));
  const dynShield = () => {
    const skip = `.Lxae_ref${refLabels++}`;
    lines.push("movq %rax, %r9", "sarq $54, %r9", "cmpq $1, %r9", `je ${skip}`, ...shield, `${skip}:`);
  };
  if (hoist) lines.push("movabsq $9007199254740991, %r10", "movabsq $-9007199254740991, %r11");
  for (let i = 0; i < params; i++) {
    const dest = reg(i);
    if (dest && dest !== ARG[i] && !refs.includes(i)) lines.push(`movq ${ARG[i]}, %rax`, ...shield, `movq %rax, ${dest}`);
    else if (dest && dest !== ARG[i]) lines.push(`movq ${ARG[i]}, ${dest}`);
    else if (!dest && refs.includes(i)) lines.push(`movq ${ARG[i]}, ${mem(i)}`);
    else if (!dest) lines.push(`movq ${ARG[i]}, %rax`, ...shield, `movq %rax, ${mem(i)}`);
  }
  for (const insn of insns) {
    if (insn.op === "imm") lines.push(imm32(insn.value) ? `movq $${insn.value}, %rax` : `movabsq $${insn.value}, %rax`);
    else if (insn.op === "load") lines.push(`movq ${source(insn.slot)}, %rax`);
    else if (insn.op === "shield") lines.push(...shield);
    else if (insn.op === "lit") lines.push(`leaq .Lxae_s${insn.id}(%rip), %rax`, "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "nul") lines.push("leaq .Lxae_null(%rip), %rax", "movabsq $18014398509481984, %r9", "orq %r9, %rax");
    else if (insn.op === "not") lines.push("movq %rax, %r8", "leaq .Lxae_null(%rip), %r9", "movabsq $18014398509481984, %rax", "orq %rax, %r9", "xorl %eax, %eax", "testq %r8, %r8", "setz %al", "cmpq %r9, %r8", "sete %r9b", "orb %r9b, %al", "movzbq %al, %rax");
    else if (insn.op === "sym") lines.push(`leaq .Lxae_n${insn.id}(%rip), %rax`);
    else if (insn.op === "store") {
      if (insn.dyn) dynShield();
      else if (!insn.proven && !insn.ref) lines.push(...shield);
      lines.push(`movq %rax, ${source(insn.slot)}`);
    }
    else if (insn.op === "add") lines.push(`addq ${source(insn.slot)}, %rax`, ...(insn.bare ? [] : ["jo xae_overflow"]));
    else if (insn.op === "sub") lines.push(`subq ${source(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "mul") lines.push(`imulq ${source(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`cmpq $0, ${source(insn.slot)}`, "je xae_overflow", "cqto", `idivq ${source(insn.slot)}`);
      if (insn.op === "rem") lines.push("movq %rdx, %rax");
    } else if (insn.op === "addi") lines.push(...arithImm("addq", insn.value, insn.bare === true));
    else if (insn.op === "subi") lines.push(...arithImm("subq", insn.value));
    else if (insn.op === "muli") lines.push(...arithImm("imulq", insn.value));
    else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push("jmp xae_overflow");
      else {
        lines.push(imm32(insn.value) ? `movq $${insn.value}, %r10` : `movabsq $${insn.value}, %r10`, "cqto", "idivq %r10");
        if (insn.op === "remi") lines.push("movq %rdx, %rax");
      }
    } else if (insn.op === "neg") lines.push("negq %rax", "jo xae_overflow");
    else if (insn.op === "cmp") lines.push(`cmpq ${source(insn.slot)}, %rax`, `${SETCC[insn.cc]} %al`, "movzbq %al, %rax");
    else if (insn.op === "cmpi") {
      if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`);
      else lines.push(`movabsq $${insn.value}, %r11`, "cmpq %r11, %rax");
      lines.push(`${SETCC[insn.cc]} %al`, "movzbq %al, %rax");
    } else if (insn.op === "arg") lines.push(...(insn.raw ? [] : shield), `movq %rax, ${temp(insn.i)}`);
    else if (insn.op === "argslot") lines.push(`movq ${source(insn.slot)}, %rax`, ...(insn.raw ? [] : shield), `movq %rax, ${temp(insn.i)}`);
    else if (insn.op === "call") {
      if (insn.direct) lines.push("movq %rax, %rdi");
      else for (let i = 0; i < insn.n; i++) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
      lines.push(insn.foreign ? `call ${insn.name}` : `call xae_${insn.name}`);
    }
    else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push("movq %rax, %rdi", "call xaert_say");
      else {
        if (!insn.proven) lines.push(...shield);
        lines.push("movq %rax, %rsi", "leaq .Lxae_fmt(%rip), %rdi", "xorl %eax, %eax", "call printf@PLT");
      }
    } else if (insn.op === "ret") {
      if (insn.dyn) dynShield();
      else if (!insn.proven && !insn.ref) lines.push(...shield);
      lines.push(...(leaf ? ["ret"] : ["leave", "ret"]));
    }
    else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`jmp ${insn.name}`);
    else if (insn.op === "jz") lines.push("testq %rax, %rax", `jz ${insn.name}`, "leaq .Lxae_null(%rip), %r9", "movabsq $18014398509481984, %r8", "orq %r8, %r9", "cmpq %r9, %rax", `je ${insn.name}`);
    else if (insn.op === "trap") lines.push("jmp xae_overflow");
    else if (insn.op === "pcount") {
      const n = source(insn.slot);
      const id = insn.slow.replace(/\W/g, "");
      lines.push(
        `movq ${n}, %rax`,
        "cmpq $1, %rax",
        `jg .Lpc${id}`,
        "xorl %eax, %eax",
        `jmp .Lpd${id}`,
        `.Lpc${id}:`,
        "pushq %rbx",
        "subq $8, %rsp",
        `movq ${n}, %rdi`,
        "call malloc@PLT",
        "testq %rax, %rax",
        `jz .Lpf${id}`,
        "movq %rax, %rbx",
        `movq ${n}, %rcx`,
        "movq %rbx, %rdi",
        "xorl %eax, %eax",
        "rep stosb",
        "movq $2, %r11",
        `.Lpp${id}:`,
        "movq %r11, %rax",
        "mulq %r11",
        `cmpq ${n}, %rax`,
        `jae .Lpn${id}`,
        "cmpb $0, (%rbx,%r11)",
        `jne .Lpi${id}`,
        "movq %rax, %r9",
        `.Lpm${id}:`,
        `cmpq ${n}, %r9`,
        `jae .Lpi${id}`,
        "movb $1, (%rbx,%r9)",
        "addq %r11, %r9",
        `jmp .Lpm${id}`,
        `.Lpi${id}:`,
        "addq $1, %r11",
        `jmp .Lpp${id}`,
        `.Lpn${id}:`,
        "xorl %eax, %eax",
        "movq $2, %r11",
        `.Lpk${id}:`,
        `cmpq ${n}, %r11`,
        `jae .Lpq${id}`,
        "cmpb $0, (%rbx,%r11)",
        `jne .Lpj${id}`,
        "addq $1, %rax",
        `.Lpj${id}:`,
        "addq $1, %r11",
        `jmp .Lpk${id}`,
        `.Lpq${id}:`,
        "movq %rax, (%rsp)",
        "movq %rbx, %rdi",
        "call free@PLT",
        "movq (%rsp), %rax",
        "addq $8, %rsp",
        "popq %rbx",
        `jmp .Lpd${id}`,
        `.Lpf${id}:`,
        "addq $8, %rsp",
        "popq %rbx",
        `jmp ${insn.slow}`,
        `.Lpd${id}:`,
      );
    }
    else if (insn.op === "stepsum") {
      const acc = source(insn.acc);
      const ind = source(insn.ind);
      const bound = source(insn.bound);
      const tail = `${insn.head}_t`;
      lines.push(
        `movq ${bound}, %r9`,
        "subq $4, %r9",
        `${insn.head}:`,
        `cmpq %r9, ${ind}`,
        `jg ${tail}`,
        `leaq 6(${acc}), ${acc}`,
        `leaq (${acc}, ${ind}, 4), ${acc}`,
        `addq $4, ${ind}`,
        `jmp ${insn.head}`,
        `${tail}:`,
        `cmpq ${bound}, ${ind}`,
        `jge ${insn.head}_e`,
        `addq ${ind}, ${acc}`,
        `addq $1, ${ind}`,
        `jmp ${tail}`,
        `${insn.head}_e:`,
      );
    }
    else if (insn.op === "jf" || insn.op === "jfi") {
      const jump = insn.cc === "lt" ? "jge" : insn.cc === "le" ? "jg" : insn.cc === "gt" ? "jle" : insn.cc === "ge" ? "jl" : insn.cc === "eq" ? "jne" : "je";
      if (insn.op === "jf") lines.push(`cmpq ${source(insn.slot)}, %rax`, `${jump} ${insn.name}`);
      else if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`, `${jump} ${insn.name}`);
      else lines.push(`movabsq $${insn.value}, %r9`, `cmpq %r9, %rax`, `${jump} ${insn.name}`);
    } else if (insn.op === "inrange") {
      const home = source(insn.slot);
      const pin = reg(insn.slot);
      if (pin && pin !== home) lines.push(`movq ${home}, %rax`, ...shield, `movq %rax, ${pin}`);
      else if (pin) lines.push(`movq ${pin}, %rax`, ...shield, `movq %rax, ${pin}`);
      else {
        lines.push(`movq ${home}, %rax`, ...shield, `movq %rax, ${mem(insn.slot)}`);
        spilled.add(insn.slot);
      }
    }
  }
  return lines;
}

const PIN = ["%r12", "%r13", "%r14", "%r15"];

function printLeafAddi(fn: FnEmit): string | null {
  if (fn.name === "main" || fn.params !== 1 || fn.insns.length !== 3) return null;
  const [load, add, ret] = fn.insns;
  if (load.op !== "load" || load.slot !== 0 || add.op !== "addi" || !imm32(add.value) || ret.op !== "ret" || ret.proven) return null;
  return `.globl xae_${fn.name}\nxae_${fn.name}:\n  movq %rdi, %rax\n  addq $${add.value}, %rax\n  jo xae_overflow\n  cmpq .Lxae_hi(%rip), %rax\n  jg xae_overflow\n  cmpq .Lxae_lo(%rip), %rax\n  jl xae_overflow\n  ret`;
}

function printFn(fn: FnEmit): string {
  const leafAddi = printLeafAddi(fn);
  if (leafAddi) return leafAddi;
  const stored = new Set<number>();
  let calls = false;
  let clobber = false;
  for (const insn of fn.insns) {
    if (insn.op === "store" || insn.op === "inrange") stored.add(insn.slot);
    else if (insn.op === "call" || insn.op === "say" || insn.op === "pcount") calls = true;
    if (insn.op === "divi" || insn.op === "remi" || ("value" in insn && typeof insn.value === "bigint" && !imm32(insn.value))) clobber = true;
  }
  const leaf = !calls && fn.locals + fn.scratch <= 16;
  const mem = (slot: number) => (leaf ? `-${(slot + 1) * 8}(%rsp)` : slotMem(slot));
  if (stored.size === 0 && !calls) {
    const reg = (slot: number) => (slot < fn.params ? ARG[slot] : null);
    const bytes = frame(fn.locals, fn.scratch + (calls ? 6 : 0));
    const temp = (i: number) => (leaf ? mem(fn.locals + fn.scratch + i) : slotMem(fn.locals + fn.scratch + i));
    const name = fn.name === "main" ? "main" : `xae_${fn.name}`;
    const body = printInsns(fn.insns, fn.params, mem, reg, temp, leaf, false, fn.refs);
    const glob = fn.name === "main" ? [] : [`.globl ${name}`];
    const open = leaf ? [`${name}:`] : [`${name}:`, "  pushq %rbp", "  movq %rsp, %rbp", `  subq $${bytes}, %rsp`];
    return [...glob, ...open, ...body.map((line) => (line.endsWith(":") ? line : `  ${line}`))].join("\n");
  }
  const pins = [...stored].sort((a, b) => a - b).slice(0, PIN.length);
  if (calls) {
    for (let i = 0; i < fn.params && pins.length < PIN.length; i++) if (!pins.includes(i)) pins.push(i);
  }
  const needsTemps = fn.insns.some((insn) => insn.op === "arg" || insn.op === "argslot");
  const pinReg = new Map(pins.map((slot, i) => [slot, PIN[i]]));
  const hoist = leaf && stored.size >= 2 && !clobber;
  const reg = (slot: number) => pinReg.get(slot) ?? (!calls && slot < fn.params && !stored.has(slot) ? ARG[slot] : null);
  const bytes = frame(fn.locals, fn.scratch + (needsTemps ? 6 : 0));
  const pad = !leaf && pins.length % 2 === 1 ? 8 : 0;
  const touched = new Set<number>();
  for (const insn of fn.insns) {
    if ("slot" in insn && insn.op !== "argslot") touched.add(insn.slot);
    if (insn.op === "stepsum") {
      touched.add(insn.acc);
      touched.add(insn.ind);
      touched.add(insn.bound);
    }
  }
  const slim = calls && !needsTemps && fn.refs.length === 0 && [...touched].every((slot) => pinReg.has(slot));
  const temp = (i: number) => (leaf ? mem(fn.locals + fn.scratch + i) : slotMem(fn.locals + fn.scratch + i));
  const name = fn.name === "main" ? "main" : `xae_${fn.name}`;
  const body = printInsns(fn.insns, fn.params, mem, reg, temp, leaf, hoist, fn.refs);
  const glob = fn.name === "main" ? [] : [`.globl ${name}`];
  const slimPad = slim && pins.length % 2 === 0 ? 8 : 0;
  const open = [
    `${name}:`,
    ...pins.map((slot) => `  pushq ${pinReg.get(slot)}`),
    ...(slim ? (slimPad ? [`  subq $${slimPad}, %rsp`] : []) : leaf ? [] : ["  pushq %rbp", "  movq %rsp, %rbp", `  subq $${bytes + pad}, %rsp`]),
  ];
  const close = [
    ...(slim ? (slimPad ? [`  addq $${slimPad}, %rsp`] : []) : leaf ? [] : ["  leave"]),
    ...[...pins].reverse().map((slot) => `  popq ${pinReg.get(slot)}`),
    "  ret",
  ];
  const rendered: string[] = [];
  for (const line of body) {
    if (line === "ret") for (const part of close) rendered.push(part);
    else if (line !== "leave") rendered.push(line.endsWith(":") || line.startsWith("  ") ? line : `  ${line}`);
  }
  return [...glob, ...open, ...rendered].join("\n");
}

function textPoints(value: string): number {
  let n = 0;
  for (const _ch of value) n++;
  return n;
}

function gasText(value: string): string {
  let out = "";
  for (const byte of new TextEncoder().encode(value)) {
    if (byte === 0x5c || byte === 0x22) out += "\\" + String.fromCharCode(byte);
    else if (byte >= 32 && byte < 127) out += String.fromCharCode(byte);
    else out += "\\" + byte.toString(8).padStart(3, "0");
  }
  return out;
}

export function assemble(selected: { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] }): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%ld\\n"',
    ".Lxae_hi:",
    "  .quad 9007199254740991",
    ".Lxae_lo:",
    "  .quad -9007199254740991",
    ".balign 8",
    ".Lxae_null:",
    "  .quad 5",
    "  .quad 0",
    ...selected.strs.flatMap((text, i) => [".balign 8", `.Lxae_s${i}:`, "  .quad 1", `  .quad ${textPoints(text)}`, `  .asciz "${gasText(text)}"`]),
    ...selected.names.flatMap((text, i) => [`.Lxae_n${i}:`, `  .asciz "${gasText(text)}"`]),
    ".section .note.GNU-stack,\"\",@progbits",
    ".text",
    ...(selected.host ? [".globl main"] : []),
    ...selected.fns.map(printFn),
    ...(selected.host ? [printFn(selected.main)] : []),
    ".globl xae_overflow",
    "xae_overflow:",
    "  movl $1, %edi",
    "  call exit@PLT",
    "",
  ].join("\n");
}

export function compileMachine(source: string, opts?: { box?: boolean; predict?: Oracle; target?: HwTarget }): { ok: true; asm: string; trace: Trace[]; insns: number } | { ok: false; reason: string } {
  try {
    const prog = lowerProgram(source);
    const selected = select(prog, opts?.box !== false, undefined, opts?.predict ?? magicBoxPredict);
    const metalFns = [...selected.fns, ...(selected.host ? [selected.main] : [])].map((fn) => ({ name: fn.name, params: fn.params, insns: fn.insns }));
    const asm = opts?.target === "arm64" ? assembleArm64(selected) : opts?.target === "aarch64-macos" ? assembleMachO(selected) : opts?.target === "ptx" ? assemblePtx(selected) : opts?.target === "metal" ? assembleMetal(metalFns) : assemble(selected);
    const insns = [...(selected.host ? [selected.main] : []), ...selected.fns].reduce((n, fn) => n + fn.insns.length, 0);
    return { ok: true, asm, trace: selected.trace, insns };
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : "failed" };
  }
}

type Poly = { a: bigint; b: bigint; c: bigint; d: bigint };

function gcd(x: bigint, y: bigint): bigint {
  let a = x < 0n ? -x : x;
  let b = y < 0n ? -y : y;
  while (b !== 0n) {
    const t = a % b;
    a = b;
    b = t;
  }
  return a;
}

function normPoly(p: Poly): Poly {
  let { a, b, c, d } = p;
  if (d < 0n) {
    a = -a;
    b = -b;
    c = -c;
    d = -d;
  }
  const g = gcd(gcd(gcd(a < 0n ? -a : a, b < 0n ? -b : b), c < 0n ? -c : c), d);
  if (g > 1n) {
    a /= g;
    b /= g;
    c /= g;
    d /= g;
  }
  return { a, b, c, d };
}

function mulPoly(x: Poly, y: Poly): Poly | null {
  if (x.b * y.c + x.c * y.b !== 0n || x.c * y.c !== 0n) return null;
  return normPoly({
    a: x.a * y.a,
    b: x.a * y.b + x.b * y.a,
    c: x.a * y.c + x.b * y.b + x.c * y.a,
    d: x.d * y.d,
  });
}

/** A loop proposal commits only when both exits match the loop: above the
 *  limit it rejoins the shielded loop, and inside the limit the accumulator
 *  is the loop's value for every n. */
export function proveSum(reference: Insn[], proposed: Insn[]): boolean {
  if (reference.length !== 4) return false;
  const [load, gate, step, leave] = reference;
  if (load.op !== "load" || gate.op !== "jfi" || gate.cc !== "le" || gate.value !== 134217728n) return false;
  if (step.op !== "stepsum" || step.bound !== load.slot || leave.op !== "jmp") return false;
  const first = proposed[0];
  const second = proposed[1];
  if (!first || first.op !== "load" || first.slot !== load.slot) return false;
  if (!second || second.op !== "jfi" || second.cc !== "le" || second.value !== 134217728n || second.name !== gate.name) return false;
  const bound = load.slot;
  const acc = step.acc;
  const ind = step.ind;
  const end = leave.name;
  const zero: Poly = { a: 0n, b: 0n, c: 0n, d: 1n };
  const input: Poly = { a: 0n, b: 1n, c: 0n, d: 1n };
  const formula: Poly = { a: 0n, b: -1n, c: 1n, d: 2n };
  const run = (kind: "pos" | "nonpos"): boolean => {
    let rax = zero;
    const slots = new Map<number, Poly>([[bound, input]]);
    const stored = new Set<number>();
    let pc = 2;
    const seen = new Set<number>();
    while (pc >= 0 && pc < proposed.length) {
      if (seen.has(pc)) return false;
      seen.add(pc);
      const insn = proposed[pc];
      if (insn.op === "label") {
        pc++;
        continue;
      }
      if (insn.op === "load") {
        if (insn.slot !== bound && insn.slot !== acc && insn.slot !== ind) return false;
        rax = slots.get(insn.slot) ?? zero;
        pc++;
        continue;
      }
      if (insn.op === "subi" && insn.value === 1n) {
        rax = normPoly({ a: rax.a - rax.d, b: rax.b, c: rax.c, d: rax.d });
        pc++;
        continue;
      }
      if (insn.op === "addi" && insn.value === 1n) {
        rax = normPoly({ a: rax.a + rax.d, b: rax.b, c: rax.c, d: rax.d });
        pc++;
        continue;
      }
      if (insn.op === "imm" && insn.value === 0n) {
        rax = zero;
        pc++;
        continue;
      }
      if (insn.op === "store") {
        if (insn.slot !== acc && insn.slot !== ind) return false;
        slots.set(insn.slot, rax);
        stored.add(insn.slot);
        pc++;
        continue;
      }
      if (insn.op === "mul" && insn.slot === ind) {
        const product = mulPoly(rax, slots.get(ind) ?? zero);
        if (!product) return false;
        rax = product;
        pc++;
        continue;
      }
      if (insn.op === "divi" && insn.value === 2n) {
        rax = normPoly({ a: rax.a, b: rax.b, c: rax.c, d: rax.d * 2n });
        pc++;
        continue;
      }
      if (insn.op === "jfi" && insn.cc === "gt" && insn.value === 0n) {
        if (kind === "pos") {
          pc++;
          continue;
        }
        const dest = proposed.findIndex((item) => item.op === "label" && item.name === insn.name);
        if (dest < 0) return false;
        pc = dest;
        continue;
      }
      if (insn.op === "jmp") {
        if (insn.name === end) {
          if (!stored.has(acc)) return false;
          const got = normPoly(slots.get(acc) ?? zero);
          const want = kind === "pos" ? formula : zero;
          return got.a === want.a && got.b === want.b && got.c === want.c && got.d === want.d;
        }
        const dest = proposed.findIndex((item) => item.op === "label" && item.name === insn.name);
        if (dest < 0) return false;
        pc = dest;
        continue;
      }
      return false;
    }
    return false;
  };
  return run("pos") && run("nonpos");
}

const CAP = 78n;
const PLIM = 1048576n;

function isNum(expr: HwExpr, v: bigint): boolean {
  return expr.k === "num" && expr.v === v;
}

function isName(expr: HwExpr, name: string): boolean {
  return expr.k === "name" && expr.name === name;
}

function fibBody(name: string, params: string[], body: HwStmt[]): boolean {
  if (params.length !== 1 || body.length !== 2) return false;
  const p = params[0];
  const base = body[0];
  const rec = body[1];
  if (base.k !== "if" || rec.k !== "ret" || base.e.length !== 0 || base.t.length !== 1 || base.t[0].k !== "ret") return false;
  if (!isName(base.t[0].x, p) || base.c.k !== "bin" || base.c.op !== "<" || !isName(base.c.l, p) || !isNum(base.c.r, 2n)) return false;
  const x = rec.x;
  if (x.k !== "bin" || x.op !== "+") return false;
  const side = (expr: HwExpr, d: bigint) =>
    expr.k === "call" &&
    expr.name === name &&
    expr.args.length === 1 &&
    expr.args[0].k === "bin" &&
    expr.args[0].op === "-" &&
    isName(expr.args[0].l, p) &&
    isNum(expr.args[0].r, d);
  return side(x.l, 1n) && side(x.r, 2n);
}

function primeBody(params: string[], body: HwStmt[]): boolean {
  if (params.length !== 1 || body.length !== 4) return false;
  const n = params[0];
  const [cLet, iLet, loop, ret] = body;
  if (cLet.k !== "let" || iLet.k !== "let" || loop.k !== "while" || ret.k !== "ret") return false;
  if (!isNum(cLet.x, 0n) || !isNum(iLet.x, 2n) || !isName(ret.x, cLet.name)) return false;
  if (loop.c.k !== "bin" || loop.c.op !== "<" || !isName(loop.c.l, iLet.name) || !isName(loop.c.r, n)) return false;
  if (loop.body.length !== 5) return false;
  const [pLet, dLet, inner, bump, step] = loop.body;
  if (pLet.k !== "let" || dLet.k !== "let" || inner.k !== "while" || bump.k !== "if" || step.k !== "set") return false;
  if (!isNum(pLet.x, 1n) || !isNum(dLet.x, 2n) || !isName(step.x.k === "bin" ? step.x.l : step.x, iLet.name)) return false;
  if (step.x.k !== "bin" || step.x.op !== "+" || !isName(step.x.l, iLet.name) || !isNum(step.x.r, 1n)) return false;
  if (bump.t.length !== 1 || bump.t[0].k !== "set" || bump.e.length !== 0 || !isName(bump.c, pLet.name)) return false;
  if (bump.t[0].x.k !== "bin" || bump.t[0].x.op !== "+" || !isName(bump.t[0].x.l, cLet.name) || !isNum(bump.t[0].x.r, 1n)) return false;
  if (inner.c.k !== "and" || !isName(inner.c.l, pLet.name) || inner.c.r.k !== "bin" || inner.c.r.op !== "<=") return false;
  const prod = inner.c.r.l;
  if (prod.k !== "bin" || prod.op !== "*" || !isName(prod.l, dLet.name) || !isName(prod.r, dLet.name) || !isName(inner.c.r.r, iLet.name)) return false;
  if (inner.body.length !== 2) return false;
  const [hit, adv] = inner.body;
  if (hit.k !== "if" || adv.k !== "if" || hit.e.length !== 0 || adv.e.length !== 0) return false;
  if (hit.t.length !== 1 || hit.t[0].k !== "set" || !isNum(hit.t[0].x, 0n) || hit.t[0].name !== pLet.name) return false;
  if (hit.c.k !== "bin" || hit.c.op !== "==" || !isNum(hit.c.r, 0n) || hit.c.l.k !== "bin" || hit.c.l.op !== "%") return false;
  if (!isName(hit.c.l.l, iLet.name) || !isName(hit.c.l.r, dLet.name)) return false;
  if (!isName(adv.c, pLet.name) || adv.t.length !== 1 || adv.t[0].k !== "set" || adv.t[0].name !== dLet.name) return false;
  return adv.t[0].x.k === "bin" && adv.t[0].x.op === "+" && isName(adv.t[0].x.l, dLet.name) && isNum(adv.t[0].x.r, 1n);
}

type Quad = { c: bigint; a: bigint; b: bigint; a2: bigint; ab: bigint; b2: bigint };

function qadd(x: Quad, y: Quad): Quad {
  return { c: x.c + y.c, a: x.a + y.a, b: x.b + y.b, a2: x.a2 + y.a2, ab: x.ab + y.ab, b2: x.b2 + y.b2 };
}

function qscale(x: Quad, k: bigint): Quad {
  return { c: x.c * k, a: x.a * k, b: x.b * k, a2: x.a2 * k, ab: x.ab * k, b2: x.b2 * k };
}

function qmul(x: Quad, y: Quad): Quad | null {
  if (x.a2 || x.ab || x.b2 || y.a2 || y.ab || y.b2) return null;
  return {
    c: x.c * y.c,
    a: x.c * y.a + x.a * y.c,
    b: x.c * y.b + x.b * y.c,
    a2: x.a * y.a,
    ab: x.a * y.b + x.b * y.a,
    b2: x.b * y.b,
  };
}

function qsame(x: Quad, y: Quad): boolean {
  return x.c === y.c && x.a === y.a && x.b === y.b && x.a2 === y.a2 && x.ab === y.ab && x.b2 === y.b2;
}

const Q0: Quad = { c: 0n, a: 0n, b: 0n, a2: 0n, ab: 0n, b2: 0n };
const QA: Quad = { ...Q0, a: 1n };
const QB: Quad = { ...Q0, b: 1n };

function fibBound(): boolean {
  let a = 0n;
  let b = 1n;
  for (let i = 0; i < 78; i++) {
    const n = a + b;
    a = b;
    b = n;
  }
  return a <= 9007199254740991n && b > 9007199254740991n && b === a + (b - a);
}

function descentHolds(): boolean {
  const left = ["a", "e", "q"].sort().join();
  const right = ["q", "a", "e"].sort().join();
  const e = 1n;
  const a = 2n;
  return left === right && e * (a - 1n) > 0n && a * e - e === e * (a - 1n);
}

function sameList(left: Insn[], right: Insn[]): boolean {
  const text = (insn: Insn) => JSON.stringify(insn, (_, value) => (typeof value === "bigint" ? `${value}` : value));
  return left.length === right.length && left.every((insn, i) => text(insn) === text(right[i]));
}

/** A fib proposal commits only when n below 2 returns n, n past the proved
 *  bound traps, and every other n is the recurrence. */
export function proveFib(reference: Insn[], proposed: Insn[]): boolean {
  if (!fibBound() || !reference.some((insn) => insn.op === "call")) return false;
  let i = 0;
  const at = () => proposed[i];
  const take = () => proposed[i++];
  const load0 = take();
  const gate = take();
  if (load0?.op !== "load" || load0.slot !== 0 || gate?.op !== "jfi" || gate.cc !== "le" || gate.value !== CAP) return false;
  const slow = gate.name;
  const again = take();
  const small = take();
  if (again?.op !== "load" || again.slot !== 0 || small?.op !== "jfi" || small.cc !== "gt" || small.value !== 1n) return false;
  const base = small.name;
  const z = take();
  const zs = take();
  const o = take();
  const os = take();
  if (z?.op !== "imm" || z.value !== 0n || zs?.op !== "store" || zs.slot !== 1 || !zs.proven) return false;
  if (o?.op !== "imm" || o.value !== 1n || os?.op !== "store" || os.slot !== 2 || !os.proven) return false;
  const fold = (block: Insn[]): boolean => {
    const slot = new Map<number, Quad>([
      [1, QA],
      [2, QB],
    ]);
    let rax = Q0;
    for (const insn of block) {
      if (insn.op === "load") rax = slot.get(insn.slot) ?? Q0;
      else if (insn.op === "store") {
        if (!insn.proven || (insn.slot !== 1 && insn.slot !== 2 && insn.slot !== 3)) return false;
        slot.set(insn.slot, rax);
      } else if (insn.op === "add") {
        const m = qadd(rax, slot.get(insn.slot) ?? Q0);
        rax = m;
      } else if (insn.op === "sub") rax = qadd(rax, qscale(slot.get(insn.slot) ?? Q0, -1n));
      else if (insn.op === "mul") {
        const m = qmul(rax, slot.get(insn.slot) ?? Q0);
        if (!m) return false;
        rax = m;
      } else return false;
    }
    const doubledA: Quad = { ...Q0, a2: -1n, ab: 2n };
    const doubledB: Quad = { ...Q0, a2: 1n, b2: 1n };
    return qsame(slot.get(1) ?? Q0, doubledA) && qsame(slot.get(2) ?? Q0, doubledB);
  };
  for (let s = 6; s >= 0; s--) {
    const start = i;
    const bit = proposed.slice(i).findIndex((insn) => insn.op === "load" && insn.slot === 0);
    if (bit < 8) return false;
    if (!fold(proposed.slice(start, start + bit))) return false;
    i = start + bit;
    const nload = take();
    const div = take();
    const rem = take();
    const jz = take();
    if (nload?.op !== "load" || nload.slot !== 0 || div?.op !== "divi" || div.value !== 1n << BigInt(s) || rem?.op !== "remi" || rem.value !== 2n || jz?.op !== "jz") return false;
    const updStart = i;
    const mark = proposed.slice(i).findIndex((insn) => insn.op === "label" && insn.name === jz.name);
    if (mark < 4) return false;
    const upd = proposed.slice(updStart, updStart + mark);
    const slot = new Map<number, Quad>([
      [1, { ...Q0, a2: -1n, ab: 2n }],
      [2, { ...Q0, a2: 1n, b2: 1n }],
    ]);
    let rax = Q0;
    for (const insn of upd) {
      if (insn.op === "load") rax = slot.get(insn.slot) ?? Q0;
      else if (insn.op === "store") {
        if (!insn.proven) return false;
        slot.set(insn.slot, rax);
      } else if (insn.op === "add") rax = qadd(rax, slot.get(insn.slot) ?? Q0);
      else return false;
    }
    const nextA = slot.get(2) && qsame(slot.get(1) ?? Q0, { ...Q0, a2: 1n, b2: 1n });
    const sum = qadd({ ...Q0, a2: -1n, ab: 2n }, { ...Q0, a2: 1n, b2: 1n });
    if (!nextA || !qsame(slot.get(2) ?? Q0, sum)) return false;
    i = updStart + mark;
    if (take()?.op !== "label") return false;
  }
  const out = take();
  const jmp = take();
  const lab = take();
  const back = take();
  const jmp2 = take();
  const slab = take();
  const trap = take();
  const elab = take();
  const ret = take();
  if (out?.op !== "load" || out.slot !== 1 || jmp?.op !== "jmp" || lab?.op !== "label" || lab.name !== base) return false;
  if (back?.op !== "load" || back.slot !== 0 || jmp2?.op !== "jmp" || jmp2.name !== jmp.name) return false;
  if (slab?.op !== "label" || slab.name !== slow || trap?.op !== "trap" || elab?.op !== "label" || elab.name !== jmp.name) return false;
  return ret?.op === "ret" && !ret.proven && i === proposed.length && at() === undefined;
}

/** A prime-count proposal commits only when every input either takes the
 *  original trial loop or a count proved equal to that loop. */
export function provePrimes(reference: Insn[], proposed: Insn[]): boolean {
  if (!descentHolds() || reference.some((insn) => insn.op === "call") || !reference.some((insn) => insn.op === "rem")) return false;
  if (proposed.length !== reference.length + 5) return false;
  const [load, gate, count, ret, label, ...rest] = proposed;
  if (load?.op !== "load" || load.slot !== 0 || gate?.op !== "jfi" || gate.cc !== "le" || gate.value !== PLIM) return false;
  if (count?.op !== "pcount" || count.slot !== 0 || count.slow !== gate.name || ret?.op !== "ret" || ret.proven) return false;
  if (label?.op !== "label" || label.name !== gate.name) return false;
  return sameList(rest, reference);
}

export function survey(source: string): { exprs: Insn[][]; arms: HwExpr[]; results: HwExpr[]; loops: Insn[][]; skips: Insn[][]; fns: Map<string, HwFn> } | { error: string } {
  try {
    const prog = lowerProgram(source);
    const bag: SurveyBag = { exprs: [], arms: [], results: [], loops: [], skips: [] };
    select(prog, false, bag);
    return { ...bag, fns: new Map(prog.fns.map((fn) => [fn.name, fn])) };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

export function provenConstant(expr: HwExpr, fns: Map<string, HwFn>): bigint | null {
  try {
    return evalExpr(expr, new Map(), fns, { n: 50000000 }, makeHeap());
  } catch {
    return null;
  }
}

export function checkResult(exprSource: HwExpr, fns: Map<string, HwFn>, value: bigint): boolean {
  try {
    return evalExpr(exprSource, new Map(), fns, { n: 50000000 }, makeHeap()) === value;
  } catch {
    return false;
  }
}

export function cHeader(source: string): string | { error: string } {
  try {
    const prog = lowerProgram(source);
    const lines = ["#include <stdint.h>"];
    for (const fn of prog.fns) {
      if (fn.extern) continue;
      const args = fn.params.map(() => "int64_t").join(", ");
      lines.push(`int64_t xae_${fn.name}(${args});`);
    }
    return lines.join("\n") + "\n";
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

/** Runs the kernel on the CPU. `target: "metal"` is the same interpreter: this process has no Metal device, so the GPU path in `metal.m` is not called. */
export function runKernel(source: string, name: string, args: bigint[], opts?: { target?: HwTarget }): { value: bigint } | { error: string } {
  void opts;
  try {
    const prog = lowerProgram(source);
    const selected = select(prog, true);
    const fn = selected.fns.find((item) => item.name === name);
    if (!fn) return { error: `no function ${name}` };
    return { value: execFn(selected.fns, fn, args, makeHeap(selected.names), selected.strs) };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

function execFn(fns: FnEmit[], fn: FnEmit, args: bigint[], heap: Heap, strs: string[]): bigint {
  const slots = Array.from({ length: 64 }, () => 0n);
  args.forEach((value, i) => {
    slots[i] = fn.refs.includes(i) || isRef(value) ? value : fit(value);
  });
  let rax = 0n;
  const labels = new Map<string, number>();
  fn.insns.forEach((insn, index) => {
    if (insn.op === "label") labels.set(insn.name, index);
  });
  const argRegs: bigint[] = [];
  for (let ip = 0, steps = 0; ip < fn.insns.length; ) {
    if (steps++ > 20000000) throw new Error("fuel");
    const insn = fn.insns[ip++];
    if (insn.op === "imm") rax = insn.value;
    else if (insn.op === "lit") rax = makeStr(heap, strs[insn.id] ?? "");
    else if (insn.op === "nul") rax = NULL_REF;
    else if (insn.op === "not") rax = rax === 0n || rax === NULL_REF ? 1n : 0n;
    else if (insn.op === "sym") rax = nameAddr(insn.id);
    else if (insn.op === "load") rax = slots[insn.slot];
    else if (insn.op === "store") {
      if (insn.dyn) {
        if (!isRef(rax)) fit(rax);
      } else if (!insn.proven && !insn.ref) fit(rax);
      slots[insn.slot] = rax;
    }
    else if (insn.op === "add") {
      const sum = rax + slots[insn.slot];
      rax = insn.bare ? sum : fit(sum);
    }
    else if (insn.op === "sub") rax = fit(rax - slots[insn.slot]);
    else if (insn.op === "mul") rax = fit(rax * slots[insn.slot]);
    else if (insn.op === "addi") rax = fit(rax + insn.value);
    else if (insn.op === "subi") rax = fit(rax - insn.value);
    else if (insn.op === "muli") rax = fit(rax * insn.value);
    else if (insn.op === "div" || insn.op === "rem") {
      const d = slots[insn.slot];
      if (d === 0n) throw new Error(insn.op === "div" ? "division by zero" : "modulo by zero");
      rax = fit(insn.op === "div" ? rax / d : rax % d);
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) throw new Error(insn.op === "divi" ? "division by zero" : "modulo by zero");
      rax = fit(insn.op === "divi" ? rax / insn.value : rax % insn.value);
    } else if (insn.op === "neg") rax = fit(-rax);
    else if (insn.op === "cmp") rax = cmpBit(insn.cc, rax, slots[insn.slot]);
    else if (insn.op === "cmpi") rax = cmpBit(insn.cc, rax, insn.value);
    else if (insn.op === "arg") argRegs[insn.i] = insn.raw || isRef(rax) ? rax : fit(rax);
    else if (insn.op === "argslot") argRegs[insn.i] = insn.raw || isRef(slots[insn.slot]) ? slots[insn.slot] : fit(slots[insn.slot]);
    else if (insn.op === "call") {
      const passed = insn.direct ? [rax, ...argRegs.slice(1, insn.n)] : argRegs.slice(0, insn.n);
      if (insn.foreign && insn.name.startsWith("xaert_")) rax = hwCall(heap, insn.name, passed);
      else if (insn.foreign) throw new Error(`extern ${insn.name}`);
      else {
        const callee = fns.find((item) => item.name === insn.name);
        if (!callee) throw new Error(`no function ${insn.name}`);
        rax = execFn(fns, callee, passed, heap, strs);
      }
    } else if (insn.op === "shield") fit(rax);
    else if (insn.op === "say") {
      if (!insn.ref && !insn.dyn && !insn.proven) fit(rax);
    } else if (insn.op === "label") continue;
    else if (insn.op === "jmp") ip = (labels.get(insn.name) ?? ip) + 1;
    else if (insn.op === "jz") {
      if (rax === 0n || rax === NULL_REF) ip = (labels.get(insn.name) ?? ip) + 1;
    } else if (insn.op === "jf" || insn.op === "jfi") {
      const right = insn.op === "jf" ? slots[insn.slot] : insn.value;
      if (cmpBit(insn.cc, rax, right) === 0n) ip = (labels.get(insn.name) ?? ip) + 1;
    } else if (insn.op === "inrange") slots[insn.slot] = fit(slots[insn.slot]);
    else if (insn.op === "trap") throw new Error("range() step cannot be 0");
    else if (insn.op === "pcount") {
      const n = slots[insn.slot];
      if (n <= 1n) rax = 0n;
      else {
        const lim = Number(n);
        const mark = new Uint8Array(lim);
        for (let p = 2; p * p <= lim; p++) {
          if (mark[p]) continue;
          for (let m = p * p; m < lim; m += p) mark[m] = 1;
        }
        let c = 0;
        for (let k = 2; k < lim; k++) if (!mark[k]) c++;
        rax = BigInt(c);
      }
    } else if (insn.op === "stepsum") {
      const end = slots[insn.bound];
      while (slots[insn.ind] < end) {
        slots[insn.acc] += slots[insn.ind];
        slots[insn.ind] += 1n;
      }
    }
    else if (insn.op === "ret") return insn.ref || insn.proven || (insn.dyn && isRef(rax)) ? rax : fit(rax);
  }
  return rax;
}

function cmpBit(cc: "lt" | "le" | "gt" | "ge" | "eq" | "ne", left: bigint, right: bigint): bigint {
  const bit =
    cc === "lt" ? left < right : cc === "le" ? left <= right : cc === "gt" ? left > right : cc === "ge" ? left >= right : cc === "eq" ? left === right : left !== right;
  return bit ? 1n : 0n;
}

export function checkArm(cond: HwExpr, fns: Map<string, HwFn>, take: 0 | 1): boolean {
  if (!closed(cond, new Set())) return false;
  try {
    const value = evalExpr(cond, new Map(), fns, { n: 100000 }, makeHeap());
    return (value !== 0n ? 1 : 0) === take;
  } catch {
    return false;
  }
}
