import { parse } from "../parser.ts";
import type { Expr, Stmt } from "../ast.ts";
import { fingerprint, seal, verifyInsns, type Insn, type Proposal, type SealPath } from "./box.ts";
import { predict as abraPredict } from "./abra.ts";

export type Oracle = (kind: "expr" | "arm" | "result", key: string) => Proposal | null;

const MIN = -0x8000000000000000n;
const MAX = 0x7fffffffffffffffn;
const ARG = ["%rdi", "%rsi", "%rdx", "%rcx", "%r8", "%r9"];

type HwExpr =
  | { k: "num"; v: bigint }
  | { k: "name"; name: string }
  | { k: "neg"; x: HwExpr }
  | { k: "bin"; op: "+" | "-" | "*" | "<" | "<=" | ">" | ">=" | "==" | "!="; l: HwExpr; r: HwExpr }
  | { k: "call"; name: string; args: HwExpr[] };

type HwStmt =
  | { k: "let"; name: string; x: HwExpr }
  | { k: "set"; name: string; x: HwExpr }
  | { k: "say"; x: HwExpr }
  | { k: "ret"; x: HwExpr }
  | { k: "expr"; x: HwExpr }
  | { k: "if"; c: HwExpr; t: HwStmt[]; e: HwStmt[] };

type HwFn = { name: string; params: string[]; body: HwStmt[] };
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
  if (expr.type === "ident") return { k: "name", name: expr.name };
  if (expr.type === "unary" && expr.op === "-") return { k: "neg", x: exprOf(expr.expr) };
  if (expr.type === "binary") {
    if (!["+", "-", "*", "<", "<=", ">", ">=", "==", "!="].includes(expr.op)) fail(`operator ${expr.op} is outside the x86-64 subset`);
    const op = expr.op as "+" | "-" | "*" | "<" | "<=" | ">" | ">=" | "==" | "!=";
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
    else if (stmt.type === "block") out.push(...stmtsOf(stmt.body));
    else fail(`${stmt.type} is outside the x86-64 subset`);
  }
  return out;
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
  for (const stmt of ast) {
    if (stmt.type === "fn") {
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
  if (v < MIN || v > MAX) throw new Overflow();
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
  if (expr.k === "call") {
    const fn = fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) throw new Error(`bad call ${expr.name}`);
    const inner: Env = new Map();
    fn.params.forEach((name, i) => inner.set(name, evalExpr(expr.args[i], env, fns, fuel)));
    return evalBody(fn.body, inner, fns, fuel).value;
  }
  const l = evalExpr(expr.l, env, fns, fuel);
  const r = evalExpr(expr.r, env, fns, fuel);
  if (expr.op === "+") return fit(l + r);
  if (expr.op === "-") return fit(l - r);
  if (expr.op === "*") return fit(l * r);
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

export function reference(source: string): { lines: string[] } | { error: string } {
  try {
    const prog = lowerProgram(source);
    const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
    const ran = evalBody(prog.main, new Map(), fns, { n: 100000 });
    return { lines: ran.lines };
  } catch (err) {
    return { error: err instanceof Overflow ? "integer overflow" : err instanceof Error ? err.message : "failed" };
  }
}

function closed(expr: HwExpr, bound: Set<string>): boolean {
  if (expr.k === "num") return true;
  if (expr.k === "name") return bound.has(expr.name);
  if (expr.k === "neg") return closed(expr.x, bound);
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

function lowerExpr(expr: HwExpr, ctx: Ctx): Insn[] {
  if (expr.k === "num") return [{ op: "imm", value: expr.v }];
  if (expr.k === "name") return [{ op: "load", slot: lookupSlot(ctx, expr.name) }];
  if (expr.k === "neg") return [...lowerExpr(expr.x, ctx), { op: "neg" }];
  if (expr.k === "call") {
    const fn = ctx.fns.get(expr.name);
    if (!fn || fn.params.length !== expr.args.length) fail(`bad call ${expr.name}`);
    const parts: Insn[] = [];
    const saved: number[] = [];
    for (const arg of expr.args) {
      parts.push(...lowerExpr(arg, ctx));
      const slot = alloc(ctx);
      saved.push(slot);
      parts.push({ op: "store", slot });
    }
    saved.forEach((slot, i) => {
      parts.push({ op: "load", slot }, { op: "arg", i });
    });
    ctx.scratch -= saved.length;
    parts.push({ op: "call", name: expr.name, n: expr.args.length });
    return parts;
  }
  const mark = ctx.scratch;
  const left = lowerExpr(expr.l, ctx);
  const slotL = alloc(ctx);
  const right = lowerExpr(expr.r, ctx);
  const slotR = alloc(ctx);
  ctx.scratch = mark;
  const head: Insn[] = [...left, { op: "store", slot: slotL }, ...right, { op: "store", slot: slotR }, { op: "load", slot: slotL }];
  if (expr.op === "+") return [...head, { op: "add", slot: slotR }];
  if (expr.op === "-") return [...head, { op: "sub", slot: slotR }];
  if (expr.op === "*") return [...head, { op: "mul", slot: slotR }];
  return [...head, { op: "cmp", cc: ccOf(expr), slot: slotR }];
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

function tryResult(expr: HwExpr, ctx: Ctx): Insn[] | null {
  if (ctx.bag && closed(expr, new Set())) ctx.bag.results.push(expr);
  if (!ctx.box || !closed(expr, new Set())) return null;
  const raw = lowerExpr(expr, ctx);
  const sealed = seal<Insn[] | null, Proposal>({
    predict: () => ctx.predict("result", fingerprint(expr)),
    verify: (proposal) => {
      if (proposal.tag !== "result") return { ok: false, reason: "not a result" };
      try {
        const value = evalExpr(expr, new Map(), ctx.fns, { n: 100000 });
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

function emitStmtList(stmts: HwStmt[], ctx: Ctx, labels: { n: number }, out: Insn[]) {
  ctx.slots.push(new Map());
  for (const stmt of stmts) {
    if (stmt.k === "let" || stmt.k === "set") {
      const slot = stmt.k === "let" ? bind(ctx, stmt.name) : lookupSlot(ctx, stmt.name);
      const fast = tryResult(stmt.x, ctx);
      out.push(...(fast ?? emitExpr(stmt.x, ctx)), { op: "store", slot });
    } else if (stmt.k === "say" || stmt.k === "ret" || stmt.k === "expr") {
      const fast = tryResult(stmt.x, ctx);
      out.push(...(fast ?? emitExpr(stmt.x, ctx)));
      if (stmt.k === "say") out.push({ op: "say" });
      if (stmt.k === "ret") out.push({ op: "ret" });
    } else if (stmt.k === "if") {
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
        out.push(...emitExpr(stmt.c, ctx), { op: "jz", name: stmt.e.length ? elseL : endL });
        emitStmtList(stmt.t, ctx, labels, out);
        if (stmt.e.length) {
          out.push({ op: "jmp", name: endL }, { op: "label", name: elseL });
          emitStmtList(stmt.e, ctx, labels, out);
        }
        out.push({ op: "label", name: endL });
      }
    }
  }
  ctx.slots.pop();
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
    }
  }
  ctx.slots.pop();
}

function frame(locals: number, scratch: number): number {
  const bytes = (locals + scratch) * 8;
  return Math.max(8, (bytes + 15) & ~15);
}

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[] };

function select(prog: HwProg, box: boolean, bag?: SurveyBag, oracle: Oracle = abraPredict): { fns: FnEmit[]; main: FnEmit; trace: Trace[] } {
  const fns = new Map(prog.fns.map((fn) => [fn.name, fn]));
  const trace: Trace[] = [];
  const labels = { n: 0 };
  const one = (name: string, params: string[], body: HwStmt[]): FnEmit => {
    const ctx: Ctx = { slots: [], cursor: 0, nLocals: 0, scratch: 0, scratchHigh: 0, trace, box, fns, bag, predict: oracle };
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
    if (insns.length === 0 || insns[insns.length - 1].op !== "ret") insns.push({ op: "imm", value: 0n }, { op: "ret" });
    return { name, params: params.length, locals, scratch: ctx.scratchHigh, insns };
  };
  return {
    fns: prog.fns.map((fn) => one(fn.name, fn.params, fn.body)),
    main: one("main", [], prog.main),
    trace,
  };
}

function imm32(v: bigint): boolean {
  return v >= -0x80000000n && v <= 0x7fffffffn;
}

function arithImm(kind: "addq" | "subq" | "imulq", v: bigint): string[] {
  if (imm32(v)) return [`${kind} $${v}, %rax`, "jo xae_overflow"];
  return [`movabsq $${v}, %r10`, `${kind} %r10, %rax`, "jo xae_overflow"];
}

function slotMem(slot: number): string {
  return `-${(slot + 1) * 8}(%rbp)`;
}

const SETCC: Record<string, string> = { lt: "setl", le: "setle", gt: "setg", ge: "setge", eq: "sete", ne: "setne" };

function printInsns(insns: Insn[], params: number): string[] {
  const lines: string[] = [];
  for (let i = 0; i < params; i++) lines.push(`movq ${ARG[i]}, %rax`, `movq %rax, ${slotMem(i)}`);
  for (const insn of insns) {
    if (insn.op === "imm") lines.push(`movabsq $${insn.value}, %rax`);
    else if (insn.op === "load") lines.push(`movq ${slotMem(insn.slot)}, %rax`);
    else if (insn.op === "store") lines.push(`movq %rax, ${slotMem(insn.slot)}`);
    else if (insn.op === "add") lines.push(`addq ${slotMem(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "sub") lines.push(`subq ${slotMem(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "mul") lines.push(`imulq ${slotMem(insn.slot)}, %rax`, "jo xae_overflow");
    else if (insn.op === "addi") lines.push(...arithImm("addq", insn.value));
    else if (insn.op === "subi") lines.push(...arithImm("subq", insn.value));
    else if (insn.op === "muli") lines.push(...arithImm("imulq", insn.value));
    else if (insn.op === "neg") lines.push("negq %rax", "jo xae_overflow");
    else if (insn.op === "cmp") lines.push(`cmpq ${slotMem(insn.slot)}, %rax`, `${SETCC[insn.cc]} %al`, "movzbq %al, %rax");
    else if (insn.op === "cmpi") {
      if (imm32(insn.value)) lines.push(`cmpq $${insn.value}, %rax`);
      else lines.push(`movabsq $${insn.value}, %r11`, "cmpq %r11, %rax");
      lines.push(`${SETCC[insn.cc]} %al`, "movzbq %al, %rax");
    } else if (insn.op === "arg") lines.push(`movq %rax, ${ARG[insn.i]}`);
    else if (insn.op === "call") lines.push(`call xae_${insn.name}`);
    else if (insn.op === "say") lines.push("movq %rax, %rsi", "leaq .Lxae_fmt(%rip), %rdi", "xorl %eax, %eax", "call printf@PLT");
    else if (insn.op === "ret") lines.push("leave", "ret");
    else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`jmp ${insn.name}`);
    else if (insn.op === "jz") lines.push("testq %rax, %rax", `jz ${insn.name}`);
  }
  return lines;
}

function printFn(fn: FnEmit): string {
  const bytes = frame(fn.locals, fn.scratch);
  const name = fn.name === "main" ? "main" : `xae_${fn.name}`;
  const body = printInsns(fn.insns, fn.params);
  const glob = fn.name === "main" ? [] : [`.globl ${name}`];
  return [...glob, `${name}:`, "pushq %rbp", "movq %rsp, %rbp", `subq $${bytes}, %rsp`, ...body.map((line) => (line.endsWith(":") ? line : `  ${line}`))].join("\n");
}

export function assemble(selected: { fns: FnEmit[]; main: FnEmit }): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%ld\\n"',
    ".section .note.GNU-stack,\"\",@progbits",
    ".text",
    ".globl main",
    ...selected.fns.map(printFn),
    printFn(selected.main),
    ".globl xae_overflow",
    "xae_overflow:",
    "  movl $1, %edi",
    "  call exit@PLT",
    "",
  ].join("\n");
}

export function compileMachine(source: string, opts?: { box?: boolean; predict?: Oracle }): { ok: true; asm: string; trace: Trace[]; insns: number } | { ok: false; reason: string } {
  try {
    const prog = lowerProgram(source);
    const selected = select(prog, opts?.box !== false, undefined, opts?.predict ?? abraPredict);
    const asm = assemble(selected);
    const insns = [selected.main, ...selected.fns].reduce((n, fn) => n + fn.insns.length, 0);
    return { ok: true, asm, trace: selected.trace, insns };
  } catch (err) {
    return { ok: false, reason: err instanceof Error ? err.message : "failed" };
  }
}

export function insnEffects(reference: Insn[], proposed: Insn[]) {
  return verifyInsns(reference, proposed);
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

export function checkResult(exprSource: HwExpr, fns: Map<string, HwFn>, value: bigint): boolean {
  try {
    return evalExpr(exprSource, new Map(), fns, { n: 100000 }) === value;
  } catch {
    return false;
  }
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
