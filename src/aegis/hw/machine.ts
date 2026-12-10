import { parse } from "../parser.ts";
import type { Expr, Stmt } from "../ast.ts";
import { fingerprint, seal, verifyInsns, type Insn, type Proposal, type SealPath } from "./box.ts";
import { predict as abraPredict } from "./abra.ts";
import { assembleArm64, assemblePtx } from "./targets.ts";

export type HwTarget = "x64" | "arm64" | "ptx";

export type Oracle = (kind: "expr" | "arm" | "result", key: string) => Proposal | null;

const SAFE = 9007199254740991n;
const ARG = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];

type HwExpr =
  | { k: "num"; v: bigint }
  | { k: "name"; name: string }
  | { k: "neg"; x: HwExpr }
  | { k: "not"; x: HwExpr }
  | { k: "and"; l: HwExpr; r: HwExpr }
  | { k: "or"; l: HwExpr; r: HwExpr }
  | { k: "bin"; op: "+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "==" | "!="; l: HwExpr; r: HwExpr }
  | { k: "call"; name: string; args: HwExpr[] };

type HwStmt =
  | { k: "let"; name: string; x: HwExpr }
  | { k: "set"; name: string; x: HwExpr }
  | { k: "say"; x: HwExpr }
  | { k: "ret"; x: HwExpr }
  | { k: "expr"; x: HwExpr }
  | { k: "if"; c: HwExpr; t: HwStmt[]; e: HwStmt[] }
  | { k: "while"; c: HwExpr; body: HwStmt[] }
  | { k: "for"; name: string; start: HwExpr; end: HwExpr; step: bigint; body: HwStmt[] };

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

function fail(message: string): never {
  throw new SubsetError(message);
}

function exprOf(expr: Expr): HwExpr {
  if (expr.type === "number") {
    if (!Number.isSafeInteger(expr.value)) fail("only safe integer literals are in this subset");
    return { k: "num", v: BigInt(expr.value) };
  }
  if (expr.type === "bool") return { k: "num", v: expr.value ? 1n : 0n };
  if (expr.type === "ident") return { k: "name", name: expr.name };
  if (expr.type === "unary" && expr.op === "-") return { k: "neg", x: exprOf(expr.expr) };
  if (expr.type === "unary" && expr.op === "not") return { k: "not", x: exprOf(expr.expr) };
  if (expr.type === "binary") {
    if (expr.op === "and" || expr.op === "or") return { k: expr.op, l: exprOf(expr.left), r: exprOf(expr.right) };
    if (!["+", "-", "*", "/", "%", "<", "<=", ">", ">=", "==", "!="].includes(expr.op)) fail(`operator ${expr.op} is outside this hardware subset`);
    const op = expr.op as "+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "==" | "!=";
    return { k: "bin", op, l: exprOf(expr.left), r: exprOf(expr.right) };
  }
  if (expr.type === "call" && expr.callee.type === "ident") return { k: "call", name: expr.callee.name, args: expr.args.map(exprOf) };
  fail("expression is outside the x86-64 subset");
}

function stmtsOf(stmts: Stmt[]): HwStmt[] {
  const out: HwStmt[] = [];
  for (const stmt of stmts) {
    if (stmt.type === "let") out.push({ k: "let", name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "assign") out.push({ k: "set", name: stmt.name, x: exprOf(stmt.expr) });
    else if (stmt.type === "say") out.push({ k: "say", x: exprOf(stmt.expr) });
    else if (stmt.type === "return") {
      if (!stmt.expr) fail("empty return is outside the x86-64 subset");
      out.push({ k: "ret", x: exprOf(stmt.expr) });
    } else if (stmt.type === "expr") out.push({ k: "expr", x: exprOf(stmt.expr) });
    else if (stmt.type === "if") out.push({ k: "if", c: exprOf(stmt.cond), t: stmtsOf(stmt.then), e: stmt.else ? stmtsOf(stmt.else) : [] });
    else if (stmt.type === "while") out.push({ k: "while", c: exprOf(stmt.cond), body: stmtsOf(stmt.body) });
    else if (stmt.type === "for") out.push(forRange(stmt));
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
  let step = 1n;
    if (args.length === 3) {
    const raw = exprOf(args[2]);
    const folded = raw.k === "num" ? raw.v : raw.k === "neg" && raw.x.k === "num" ? -raw.x.v : null;
    if (folded === null) fail("range() step must be a constant integer");
    if (folded === 0n) fail("range() step cannot be 0");
    step = folded;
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

function evalExpr(expr: HwExpr, env: Env, fns: Map<string, HwFn>, fuel: { n: number }): bigint {
  if (fuel.n-- <= 0) throw new Error("fuel");
  if (expr.k === "num") return expr.v;
  if (expr.k === "name") {
    if (!env.has(expr.name)) throw new Error(`unbound ${expr.name}`);
    return env.get(expr.name) as bigint;
  }
  if (expr.k === "neg") return fit(-evalExpr(expr.x, env, fns, fuel));
  if (expr.k === "not") return evalExpr(expr.x, env, fns, fuel) === 0n ? 1n : 0n;
  if (expr.k === "and" || expr.k === "or") {
    const left = evalExpr(expr.l, env, fns, fuel);
    if (expr.k === "and") return left === 0n ? left : evalExpr(expr.r, env, fns, fuel);
    return left !== 0n ? left : evalExpr(expr.r, env, fns, fuel);
  }
  if (expr.k === "call") {
    const fn = fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) throw new Error(`bad call ${expr.name}`);
    if (fn.extern) throw new Error(`extern ${expr.name}`);
    const inner: Env = new Map();
    fn.params.forEach((name, i) => inner.set(name, evalExpr(expr.args[i], env, fns, fuel)));
    return evalBody(fn.body, inner, fns, fuel).value;
  }
  const l = evalExpr(expr.l, env, fns, fuel);
  const r = evalExpr(expr.r, env, fns, fuel);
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

function evalBody(stmts: HwStmt[], env: Env, fns: Map<string, HwFn>, fuel: { n: number }): { value: bigint; lines: string[] } {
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
        here.set(stmt.name, evalExpr(stmt.x, envOf(), fns, fuel));
      } else if (stmt.k === "set") {
        const home = look(stmt.name);
        if (!home) throw new Error(`unbound ${stmt.name}`);
        home.set(stmt.name, evalExpr(stmt.x, envOf(), fns, fuel));
      } else if (stmt.k === "say") lines.push(evalExpr(stmt.x, envOf(), fns, fuel).toString());
      else if (stmt.k === "expr") evalExpr(stmt.x, envOf(), fns, fuel);
      else if (stmt.k === "ret") return evalExpr(stmt.x, envOf(), fns, fuel);
      else if (stmt.k === "if") {
        const cond = evalExpr(stmt.c, envOf(), fns, fuel);
        scopes.push(new Map());
        const jumped = walk(cond !== 0n ? stmt.t : stmt.e);
        scopes.pop();
        if (jumped !== undefined) return jumped;
      } else if (stmt.k === "while") {
        for (;;) {
          if (fuel.n-- <= 0) throw new Error("fuel");
          if (evalExpr(stmt.c, envOf(), fns, fuel) === 0n) break;
          scopes.push(new Map());
          const jumped = walk(stmt.body);
          scopes.pop();
          if (jumped !== undefined) return jumped;
        }
      } else if (stmt.k === "for") {
        let i = evalExpr(stmt.start, envOf(), fns, fuel);
        const end = evalExpr(stmt.end, envOf(), fns, fuel);
        for (;;) {
          if (fuel.n-- <= 0) throw new Error("fuel");
          if (stmt.step > 0n ? i >= end : i <= end) break;
          scopes.push(new Map([[stmt.name, i]]));
          const jumped = walk(stmt.body);
          scopes.pop();
          if (jumped !== undefined) return jumped;
          i = fit(i + stmt.step);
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
    const ran = evalBody(prog.main, new Map(), fns, { n: fuel });
    return { lines: ran.lines };
  } catch (err) {
    return { error: err instanceof Overflow ? "integer overflow" : err instanceof Error ? err.message : "failed" };
  }
}

function closed(expr: HwExpr, bound: Set<string>): boolean {
  if (expr.k === "num") return true;
  if (expr.k === "name") return bound.has(expr.name);
  if (expr.k === "neg" || expr.k === "not") return closed(expr.x, bound);
  if (expr.k === "and" || expr.k === "or") return closed(expr.l, bound) && closed(expr.r, bound);
  if (expr.k === "call") return expr.args.every((arg) => closed(arg, bound));
  return closed(expr.l, bound) && closed(expr.r, bound);
}

type SurveyBag = { exprs: Insn[][]; arms: HwExpr[]; results: HwExpr[] };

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
};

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

function lowerExpr(expr: HwExpr, ctx: Ctx): Insn[] {
  if (expr.k === "num") return [{ op: "imm", value: expr.v }];
  if (expr.k === "name") return [{ op: "load", slot: lookupSlot(ctx, expr.name) }];
  if (expr.k === "neg") return [...lowerExpr(expr.x, ctx), { op: "neg" }];
  if (expr.k === "not") return [...lowerExpr(expr.x, ctx), { op: "cmpi", cc: "eq", value: 0n }];
  if (expr.k === "and" || expr.k === "or") {
    const end = `.Lxae_${ctx.labels.n++}`;
    const left = lowerExpr(expr.l, ctx);
    if (expr.k === "and") return [...left, { op: "jz", name: end }, ...lowerExpr(expr.r, ctx), { op: "label", name: end }];
    const right = `.Lxae_${ctx.labels.n++}`;
    return [...left, { op: "jz", name: right }, { op: "jmp", name: end }, { op: "label", name: right }, ...lowerExpr(expr.r, ctx), { op: "label", name: end }];
  }
  if (expr.k === "call") {
    const fn = ctx.fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) fail(`bad call ${expr.name}`);
    const parts: Insn[] = [];
    const saved: number[] = [];
    for (const [i, arg] of expr.args.entries()) {
      if (arg.k === "name") parts.push({ op: "argslot", i, slot: lookupSlot(ctx, arg.name) });
      else {
        parts.push(...lowerExpr(arg, ctx));
        const slot = alloc(ctx);
        saved.push(slot);
        parts.push({ op: "store", slot }, { op: "load", slot }, { op: "arg", i });
      }
    }
    ctx.scratch -= saved.length;
    parts.push({ op: "call", name: expr.name, n: expr.args.length, foreign: fn.extern === true });
    return parts;
  }
  if (expr.r.k === "num") return [...lowerExpr(expr.l, ctx), immOp(expr, expr.r.v)];
  if (expr.r.k === "name") return [...lowerExpr(expr.l, ctx), slotOp(expr, lookupSlot(ctx, expr.r.name))];
  const mark = ctx.scratch;
  const left = lowerExpr(expr.l, ctx);
  const slotL = alloc(ctx);
  const right = lowerExpr(expr.r, ctx);
  const slotR = alloc(ctx);
  ctx.scratch = mark;
  return [...left, { op: "store", slot: slotL }, ...right, { op: "store", slot: slotR }, { op: "load", slot: slotL }, slotOp(expr, slotR)];
}

function boxExpr(insns: Insn[], ctx: Ctx): Insn[] {
  if (!ctx.box) return insns;
  const sealed = seal<Insn[], Proposal>({
    predict: () => ctx.predict("expr", fingerprint(insns)),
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

function booleanResult(expr: HwExpr): boolean {
  if (expr.k === "not") return true;
  return expr.k === "bin" && (expr.op === "<" || expr.op === "<=" || expr.op === ">" || expr.op === ">=" || expr.op === "==" || expr.op === "!=");
}

function placed(expr: HwExpr, ctx: Ctx, tail: Insn[]): Insn[] {
  const out = expr.k === "num" || booleanResult(expr) ? provenTail(tail) : tail;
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

function tryResult(expr: HwExpr, ctx: Ctx): Insn[] | null {
  if (ctx.bag && closed(expr, new Set())) ctx.bag.results.push(expr);
  if (!ctx.box || !closed(expr, new Set())) return null;
  const raw = lowerExpr(expr, ctx);
  const sealed = seal<Insn[] | null, Proposal>({
    predict: () => ctx.predict("result", fingerprint(expr)),
    verify: (proposal) => {
      if (proposal.tag !== "result") return { ok: false, reason: "not a result" };
      try {
        const value = evalExpr(expr, new Map(), ctx.fns, { n: 50000000 });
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

function emitStmtList(stmts: HwStmt[], ctx: Ctx, labels: { n: number }, out: Insn[]) {
  ctx.slots.push(new Map());
  for (let index = 0; index < stmts.length; index++) {
    const stmt = stmts[index];
    if (stmt.k === "let" || stmt.k === "set") {
      const slot = stmt.k === "let" ? bind(ctx, stmt.name) : lookupSlot(ctx, stmt.name);
      const prove = ctx.prove === stmt.name && stmt.k === "set" && plusOne(stmt.x, stmt.name);
      out.push(...placed(stmt.x, ctx, [{ op: "store", slot, ...(prove ? { proven: true } : {}) }]));
    } else if (stmt.k === "say") out.push(...placed(stmt.x, ctx, [{ op: "say" }]));
    else if (stmt.k === "ret") out.push(...placed(stmt.x, ctx, [{ op: "ret" }]));
    else if (stmt.k === "expr") out.push(...emitExpr(stmt.x, ctx));
    else if (stmt.k === "if") {
      ctx.bag?.arms.push(stmt.c);
      const elseL = `.Lxae_${labels.n++}`;
      const endL = `.Lxae_${labels.n++}`;
      const armed = ctx.box
        ? seal<0 | 1 | null, Proposal>({
            predict: () => ctx.predict("arm", fingerprint(stmt.c)),
            verify: (proposal) => {
              if (proposal.tag !== "arm") return { ok: false, reason: "not an arm" };
              if (!closed(stmt.c, new Set())) return { ok: false, reason: "condition is not constant" };
              try {
                const value = evalExpr(stmt.c, new Map(), ctx.fns, { n: 100000 });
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
      const head = `.Lxae_${labels.n++}`;
      const end = `.Lxae_${labels.n++}`;
      const prove = induction(stmt.c, stmt.body, stmts.slice(0, index));
      if (prove && stmt.c.k === "bin" && stmt.c.r.k === "name") out.push({ op: "inrange", slot: lookupSlot(ctx, stmt.c.r.name) });
      out.push({ op: "label", name: head });
      emitBranch(stmt.c, ctx, end, out);
      const saved = ctx.prove;
      ctx.prove = prove;
      emitStmtList(stmt.body, ctx, labels, out);
      ctx.prove = saved;
      out.push({ op: "jmp", name: head }, { op: "label", name: end });
    } else if (stmt.k === "for") {
      ctx.slots.push(new Map());
      const slot = bind(ctx, stmt.name);
      const endIsNum = stmt.end.k === "num";
      const endSlot = endIsNum ? -1 : bind(ctx, `end#${slot}`);
      if (!endIsNum) out.push(...placed(stmt.end, ctx, [{ op: "store", slot: endSlot }]));
      out.push(...placed(stmt.start, ctx, [{ op: "store", slot }]));
      const head = `.Lxae_${labels.n++}`;
      const end = `.Lxae_${labels.n++}`;
      const up = stmt.step > 0n;
      out.push({ op: "label", name: head }, { op: "load", slot });
      if (endIsNum) out.push({ op: "jfi", cc: up ? "lt" : "gt", value: (stmt.end as { k: "num"; v: bigint }).v, name: end });
      else out.push({ op: "jf", cc: up ? "lt" : "gt", slot: endSlot, name: end });
      emitStmtList(stmt.body, ctx, labels, out);
      const step: HwExpr = { k: "bin", op: "+", l: { k: "name", name: stmt.name }, r: { k: "num", v: stmt.step } };
      const tight = stmt.start.k === "num" && (stmt.step === 1n || stmt.step === -1n) && !writesName(stmt.body, stmt.name);
      out.push(...placed(step, ctx, [{ op: "store", slot, ...(tight ? { proven: true } : {}) }]));
      out.push({ op: "jmp", name: head }, { op: "label", name: end });
      ctx.slots.pop();
    }
  }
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

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[] };

function select(prog: HwProg, box: boolean, bag?: SurveyBag, oracle: Oracle = abraPredict): { fns: FnEmit[]; main: FnEmit; trace: Trace[]; host: boolean } {
  const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
  const trace: Trace[] = [];
  const labels = { n: 0 };
  const one = (name: string, params: string[], body: HwStmt[]): FnEmit => {
    const ctx: Ctx = { slots: [], cursor: 0, nLocals: 0, scratch: 0, scratchHigh: 0, trace, box, fns, bag, predict: oracle, labels, prove: null };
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
    emitStmtList(body, ctx, labels, insns);
    if (insns.length === 0 || insns[insns.length - 1].op !== "ret") insns.push({ op: "imm", value: 0n }, { op: "ret", proven: true });
    return { name, params: params.length, locals, scratch: ctx.scratchHigh, insns };
  };
  return {
    fns: prog.fns.filter((fn) => !fn.extern).map((fn) => one(fn.name, fn.params, fn.body)),
    main: one("main", [], prog.main),
    trace,
    host: prog.main.length > 0,
  };
}

function imm32(v: bigint): boolean {
  return v >= -0x80000000n && v <= 0x7fffffffn;
}

function arithImm(kind: "addq" | "subq" | "imulq", v: bigint): string[] {
  if (imm32(v)) return [`${kind} $${v}, %rax`, "jo xae_overflow"];
  return [`movabsq $${v}, %r10`, `${kind} %r10, %rax`, "jo xae_overflow"];
}

const SHIELD_MEM = ["cmpq .Lxae_hi(%rip), %rax", "jg xae_overflow", "cmpq .Lxae_lo(%rip), %rax", "jl xae_overflow"];
const SHIELD_REG = ["cmpq %r10, %rax", "jg xae_overflow", "cmpq %r11, %rax", "jl xae_overflow"];

function slotMem(slot: number): string {
  return `-${(slot + 1) * 8}(%rbp)`;
}

const SETCC: Record<string, string> = { lt: "setl", le: "setle", gt: "setg", ge: "setge", eq: "sete", ne: "setne" };

function printInsns(insns: Insn[], params: number, mem: (slot: number) => string, reg: (slot: number) => string | null, temp: (i: number) => string, leaf: boolean, hoist: boolean): string[] {
  const lines: string[] = [];
  const shield = hoist ? SHIELD_REG : SHIELD_MEM;
  const spilled = new Set<number>();
  const source = (slot: number) => (spilled.has(slot) ? mem(slot) : reg(slot) ?? mem(slot));
  if (hoist) lines.push("movabsq $9007199254740991, %r10", "movabsq $-9007199254740991, %r11");
  for (let i = 0; i < params; i++) {
    const dest = reg(i);
    if (dest && dest !== ARG[i]) lines.push(`movq ${ARG[i]}, ${dest}`);
    else if (!dest) lines.push(`movq ${ARG[i]}, %rax`, ...shield, `movq %rax, ${mem(i)}`);
  }
  for (const insn of insns) {
    if (insn.op === "imm") lines.push(imm32(insn.value) ? `movq $${insn.value}, %rax` : `movabsq $${insn.value}, %rax`);
    else if (insn.op === "load") lines.push(`movq ${source(insn.slot)}, %rax`);
    else if (insn.op === "shield") lines.push(...shield);
    else if (insn.op === "store") {
      if (!insn.proven) lines.push(...shield);
      lines.push(`movq %rax, ${source(insn.slot)}`);
    }
    else if (insn.op === "add") lines.push(`addq ${source(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "sub") lines.push(`subq ${source(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "mul") lines.push(`imulq ${source(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`cmpq $0, ${source(insn.slot)}`, "je xae_overflow", "cqto", `idivq ${source(insn.slot)}`);
      if (insn.op === "rem") lines.push("movq %rdx, %rax");
    } else if (insn.op === "addi") lines.push(...arithImm("addq", insn.value));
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
    }     else if (insn.op === "arg") lines.push(...shield, `movq %rax, ${temp(insn.i)}`);
    else if (insn.op === "argslot") lines.push(`movq ${source(insn.slot)}, %rax`, ...shield, `movq %rax, ${temp(insn.i)}`);
    else if (insn.op === "call") {
      for (let i = 0; i < insn.n; i++) lines.push(`movq ${temp(i)}, ${ARG[i]}`);
      lines.push(insn.foreign ? `call ${insn.name}` : `call xae_${insn.name}`);
    }
    else if (insn.op === "say") {
      if (!insn.proven) lines.push(...shield);
      lines.push("movq %rax, %rsi", "leaq .Lxae_fmt(%rip), %rdi", "xorl %eax, %eax", "call printf@PLT");
    } else if (insn.op === "ret") {
      if (!insn.proven) lines.push(...shield);
      lines.push(...(leaf ? ["ret"] : ["leave", "ret"]));
    }
    else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`jmp ${insn.name}`);
    else if (insn.op === "jz") lines.push("testq %rax, %rax", `jz ${insn.name}`);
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
    else if (insn.op === "call" || insn.op === "say") calls = true;
    if (insn.op === "divi" || insn.op === "remi" || ("value" in insn && typeof insn.value === "bigint" && !imm32(insn.value))) clobber = true;
  }
  const leaf = !calls && fn.locals + fn.scratch <= 16;
  const mem = (slot: number) => (leaf ? `-${(slot + 1) * 8}(%rsp)` : slotMem(slot));
  if (stored.size === 0) {
    const reg = (slot: number) => (slot < fn.params ? ARG[slot] : null);
    const bytes = frame(fn.locals, fn.scratch + (calls ? 6 : 0));
    const temp = (i: number) => (leaf ? mem(fn.locals + fn.scratch + i) : slotMem(fn.locals + fn.scratch + i));
    const name = fn.name === "main" ? "main" : `xae_${fn.name}`;
    const body = printInsns(fn.insns, fn.params, mem, reg, temp, leaf, false);
    const glob = fn.name === "main" ? [] : [`.globl ${name}`];
    const open = leaf ? [`${name}:`] : [`${name}:`, "  pushq %rbp", "  movq %rsp, %rbp", `  subq $${bytes}, %rsp`];
    return [...glob, ...open, ...body.map((line) => (line.endsWith(":") ? line : `  ${line}`))].join("\n");
  }
  const pins = [...stored].sort((a, b) => a - b).slice(0, PIN.length);
  const pinReg = new Map(pins.map((slot, i) => [slot, PIN[i]]));
  const hoist = leaf && stored.size >= 2 && !clobber;
  const reg = (slot: number) => pinReg.get(slot) ?? (slot < fn.params && !stored.has(slot) ? ARG[slot] : null);
  const bytes = frame(fn.locals, fn.scratch + (calls ? 6 : 0));
  const pad = !leaf && pins.length % 2 === 1 ? 8 : 0;
  const temp = (i: number) => (leaf ? mem(fn.locals + fn.scratch + i) : slotMem(fn.locals + fn.scratch + i));
  const name = fn.name === "main" ? "main" : `xae_${fn.name}`;
  const body = printInsns(fn.insns, fn.params, mem, reg, temp, leaf, hoist);
  const glob = fn.name === "main" ? [] : [`.globl ${name}`];
  const open = [
    `${name}:`,
    ...pins.map((slot) => `  pushq ${pinReg.get(slot)}`),
    ...(leaf ? [] : ["  pushq %rbp", "  movq %rsp, %rbp", `  subq $${bytes + pad}, %rsp`]),
  ];
  const close = [
    ...(leaf ? [] : ["  leave"]),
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

export function assemble(selected: { fns: FnEmit[]; main: FnEmit; host: boolean }): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%ld\\n"',
    ".Lxae_hi:",
    "  .quad 9007199254740991",
    ".Lxae_lo:",
    "  .quad -9007199254740991",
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
    const selected = select(prog, opts?.box !== false, undefined, opts?.predict ?? abraPredict);
    const asm = opts?.target === "arm64" ? assembleArm64(selected) : opts?.target === "ptx" ? assemblePtx(selected) : assemble(selected);
    const insns = [...(selected.host ? [selected.main] : []), ...selected.fns].reduce((n, fn) => n + fn.insns.length, 0);
    return { ok: true, asm, trace: selected.trace, insns };
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : "failed" };
  }
}

export function survey(source: string): { exprs: Insn[][]; arms: HwExpr[]; results: HwExpr[]; fns: Map<string, HwFn> } | { error: string } {
  try {
    const prog = lowerProgram(source);
    const bag: SurveyBag = { exprs: [], arms: [], results: [] };
    select(prog, false, bag);
    return { ...bag, fns: new Map(prog.fns.map((fn) => [fn.name, fn])) };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

export function provenConstant(expr: HwExpr, fns: Map<string, HwFn>): bigint | null {
  try {
    return evalExpr(expr, new Map(), fns, { n: 50000000 });
  } catch {
    return null;
  }
}

export function checkResult(exprSource: HwExpr, fns: Map<string, HwFn>, value: bigint): boolean {
  try {
    return evalExpr(exprSource, new Map(), fns, { n: 50000000 }) === value;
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

export function runKernel(source: string, name: string, args: bigint[]): { value: bigint } | { error: string } {
  try {
    const prog = lowerProgram(source);
    const selected = select(prog, true);
    const fn = selected.fns.find((item) => item.name === name);
    if (!fn) return { error: `no function ${name}` };
    return { value: execFn(selected.fns, fn, args) };
  } catch (err) {
    return { error: err instanceof Error ? err.message : "failed" };
  }
}

function execFn(fns: FnEmit[], fn: FnEmit, args: bigint[]): bigint {
  const slots = Array.from({ length: 64 }, () => 0n);
  args.forEach((value, i) => {
    slots[i] = value;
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
    else if (insn.op === "load") rax = slots[insn.slot];
    else if (insn.op === "store") {
      if (!insn.proven) fit(rax);
      slots[insn.slot] = rax;
    }
    else if (insn.op === "add") rax = fit(rax + slots[insn.slot]);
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
    else if (insn.op === "arg") argRegs[insn.i] = fit(rax);
    else if (insn.op === "argslot") argRegs[insn.i] = fit(slots[insn.slot]);
    else if (insn.op === "call") {
      if (insn.foreign) throw new Error(`extern ${insn.name}`);
      const callee = fns.find((item) => item.name === insn.name);
      if (!callee) throw new Error(`no function ${insn.name}`);
      rax = execFn(fns, callee, argRegs.slice(0, insn.n));
    } else if (insn.op === "shield") fit(rax);
    else if (insn.op === "say") {
      if (!insn.proven) fit(rax);
    } else if (insn.op === "label") continue;
    else if (insn.op === "jmp") ip = (labels.get(insn.name) ?? ip) + 1;
    else if (insn.op === "jz") {
      if (rax === 0n) ip = (labels.get(insn.name) ?? ip) + 1;
    } else if (insn.op === "jf" || insn.op === "jfi") {
      const right = insn.op === "jf" ? slots[insn.slot] : insn.value;
      if (cmpBit(insn.cc, rax, right) === 0n) ip = (labels.get(insn.name) ?? ip) + 1;
    } else if (insn.op === "inrange") slots[insn.slot] = fit(slots[insn.slot]);
    else if (insn.op === "ret") return insn.proven ? rax : fit(rax);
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
    const value = evalExpr(cond, new Map(), fns, { n: 100000 });
    return (value !== 0n ? 1 : 0) === take;
  } catch {
    return false;
  }
}
