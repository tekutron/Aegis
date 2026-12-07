import type { Expr, Stmt } from "./ast.ts";
import { absorbPermit, freshLimits, type Limits } from "./limits.ts";
import { AegisError } from "./errors.ts";
import { parse } from "./parser.ts";
import { applyBin, freshVec, isVec, negVec, truthy, typeOf, type Value } from "./value.ts";

export const Op = {
  CONST: 1,
  NULL: 2,
  TRUE: 3,
  FALSE: 4,
  POP: 5,
  ADD: 6,
  SUB: 7,
  MUL: 8,
  DIV: 9,
  MOD: 10,
  EQ: 11,
  NE: 12,
  LT: 13,
  LE: 14,
  GT: 15,
  GE: 16,
  IS: 17,
  NEG: 18,
  NOT: 19,
  JUMP: 20,
  JUMP_IF_FALSE_POP: 21,
  JUMP_IF_TRUE_POP: 22,
  JUMP_IF_FALSE_KEEP: 23,
  JUMP_IF_TRUE_KEEP: 24,
  GET_LOCAL: 25,
  SET_LOCAL: 26,
  GET_UP: 27,
  SET_UP: 28,
  GET_GLOBAL: 29,
  SET_GLOBAL: 30,
  DEFINE_GLOBAL: 31,
  CALL: 32,
  RETURN: 33,
  SAY: 34,
  BREACH: 35,
  BREACH_BARE: 36,
  LIST: 37,
  INDEX: 38,
  SET_INDEX: 39,
  GET_FIELD: 40,
  SET_FIELD: 41,
  SEAL: 42,
  CLOSURE: 43,
  BOX: 44,
  ITER: 45,
  RANGE: 46,
  NEXT: 47,
  ADD_LL: 48,
  SUB_LL: 49,
  MUL_LL: 50,
  ADD_LK: 51,
  SUB_LK: 52,
  MUL_LK: 53,
  RANGE_OK: 54,
  JUMP_RANGE: 55,
  STEP_JUMP: 56,
  UNLESS_LT: 57,
  UNLESS_LE: 58,
  UNLESS_GT: 59,
  UNLESS_GE: 60,
  VEC: 61,
} as const;

const OP_NAME = [
  "",
  "CONST",
  "NULL",
  "TRUE",
  "FALSE",
  "POP",
  "ADD",
  "SUB",
  "MUL",
  "DIV",
  "MOD",
  "EQ",
  "NE",
  "LT",
  "LE",
  "GT",
  "GE",
  "IS",
  "NEG",
  "NOT",
  "JUMP",
  "JUMP_IF_FALSE",
  "JUMP_IF_TRUE",
  "AND",
  "OR",
  "GET_LOCAL",
  "SET_LOCAL",
  "GET_UP",
  "SET_UP",
  "GET_GLOBAL",
  "SET_GLOBAL",
  "DEFINE",
  "CALL",
  "RETURN",
  "SAY",
  "BREACH",
  "BREACH",
  "LIST",
  "INDEX",
  "SET_INDEX",
  "GET_FIELD",
  "SET_FIELD",
  "SEAL",
  "CLOSURE",
  "BOX",
  "ITER",
  "RANGE",
  "NEXT",
  "ADD_LL",
  "SUB_LL",
  "MUL_LL",
  "ADD_LK",
  "SUB_LK",
  "MUL_LK",
  "RANGE_OK",
  "JUMP_RANGE",
  "STEP_JUMP",
  "UNLESS_LT",
  "UNLESS_LE",
  "UNLESS_GT",
  "UNLESS_GE",
  "VEC",
];

export type Upvalue = { local: boolean; index: number };

export type Chunk = {
  name: string | null;
  arity: number;
  ops: number[];
  a: number[];
  b: number[];
  c: number[];
  lines: number[];
  cols: number[];
  consts: Value[];
  functions: Chunk[];
  upvalues: Upvalue[];
  slotNames: string[];
  maxSlots: number;
};

export type Compiled = {
  chunk: Chunk;
  permits: string[];
  limits: Limits;
  proved: number;
  live: number;
};

type Local = { name: string; slot: number; depth: number };
type Knowledge = { v?: Value; t?: string };
type Stats = { proved: number; live: number };

export function compile(source: string): Compiled {
  const program = parse(source);
  const stats: Stats = { proved: 0, live: 0 };
  const defined = new Set<string>();
  const permits = new Set<string>();
  const limits = freshLimits();
  const fusionBlocked = program.some(
    (stmt) => (stmt.type === "let" || stmt.type === "fn") && stmt.name === "range",
  );
  const main = new Compiler(null, 0, null, stats, defined, permits, limits, fusionBlocked);
  main.compileProgram(program);
  return {
    chunk: main.chunk,
    permits: [...permits],
    limits,
    proved: stats.proved,
    live: stats.live,
  };
}

export function listing(chunk: Chunk, limit = 8): string[] {
  const lines: string[] = [];
  const count = Math.min(limit, chunk.ops.length);
  for (let i = 0; i < count; i++) {
    lines.push(`${String(i).padStart(3, "0")}  ${OP_NAME[chunk.ops[i]] ?? "OP"}`);
  }
  if (chunk.ops.length > limit) lines.push("…");
  return lines;
}

export function countOps(chunk: Chunk): number {
  let total = chunk.ops.length;
  for (const fn of chunk.functions) total += countOps(fn);
  return total;
}

class Compiler {
  readonly chunk: Chunk;
  private readonly parent: Compiler | null;
  private readonly stats: Stats;
  private readonly defined: Set<string>;
  private readonly permits: Set<string>;
  private readonly limits: Limits;
  private readonly fusionBlocked: boolean;
  private readonly locals: Local[] = [];
  private captured = new Set<string>();
  private assigned = new Set<string>();
  private known = new Map<string, Knowledge>();
  private scopeDepth = 0;
  private slotCount = 0;
  private maxSlots = 0;
  private line = 1;
  private col = 1;

  constructor(
    name: string | null,
    arity: number,
    parent: Compiler | null,
    stats: Stats,
    defined: Set<string>,
    permits: Set<string>,
    limits: Limits,
    fusionBlocked: boolean,
  ) {
    this.parent = parent;
    this.stats = stats;
    this.defined = defined;
    this.permits = permits;
    this.limits = limits;
    this.fusionBlocked = fusionBlocked;
    this.chunk = {
      name,
      arity,
      ops: [],
      a: [],
      b: [],
      c: [],
      lines: [],
      cols: [],
      consts: [],
      functions: [],
      upvalues: [],
      slotNames: [],
      maxSlots: 0,
    };
  }

  compileProgram(stmts: Stmt[]) {
    this.scopeDepth = 0;
    this.captured = analyzeCaptures([], stmts);
    this.assigned = assignedNames(stmts);
    this.compileStmts(stmts);
    this.finish();
  }

  private finish() {
    this.emit(Op.NULL);
    this.emit(Op.RETURN);
    this.chunk.maxSlots = this.maxSlots;
  }

  private compileFunction(name: string | null, params: string[], body: Stmt[], line: number, col: number) {
    const child = new Compiler(
      name,
      params.length,
      this,
      this.stats,
      this.defined,
      this.permits,
      this.limits,
      this.fusionBlocked,
    );
    child.line = line;
    child.col = col;
    child.scopeDepth = 1;
    child.captured = analyzeCaptures(params, body);
    child.assigned = assignedNames(body);
    for (const param of params) child.addLocal(param, line, col);
    child.hoist(body);
    child.compileStmts(body);
    child.finish();
    this.chunk.functions.push(child.chunk);
    this.emit(Op.CLOSURE, this.chunk.functions.length - 1, 0, line, col);
  }

  private compileStmts(stmts: Stmt[]) {
    for (const stmt of stmts) this.compileStmt(stmt);
  }

  private compileStmt(stmt: Stmt) {
    this.at(stmt);
    switch (stmt.type) {
      case "let":
        this.compileLet(stmt);
        return;
      case "fn":
        this.compileFunction(stmt.name, stmt.params, stmt.body, stmt.line, stmt.col);
        this.storeBinding(stmt.name, stmt.line, stmt.col);
        return;
      case "assign":
        if (!this.fuseAssign(stmt)) {
          this.compileExpr(stmt.expr);
          this.storeExisting(stmt.name, stmt.line, stmt.col);
        }
        return;
      case "indexAssign":
        this.compileExpr(stmt.target);
        this.compileExpr(stmt.index);
        this.compileExpr(stmt.expr);
        this.emit(Op.SET_INDEX);
        return;
      case "fieldAssign":
        this.compileExpr(stmt.target);
        this.compileExpr(stmt.expr);
        this.emit(Op.SET_FIELD, this.constIndex(stmt.name));
        return;
      case "expr":
        this.compileExpr(stmt.expr);
        this.emit(Op.POP);
        return;
      case "say":
        this.compileExpr(stmt.expr);
        this.emit(Op.SAY);
        return;
      case "return":
        if (stmt.expr) this.compileExpr(stmt.expr);
        else this.emit(Op.NULL);
        this.emit(Op.RETURN);
        return;
      case "guard":
        this.compileGuard(stmt);
        return;
      case "if":
        this.compileIf(stmt);
        return;
      case "while":
        this.compileWhile(stmt);
        return;
      case "for":
        this.compileFor(stmt);
        return;
      case "block":
        this.enterScope(stmt.body);
        return;
      case "permit":
        this.compilePermit(stmt);
        return;
      default:
        return;
    }
  }

  private compileLet(stmt: Extract<Stmt, { type: "let" }>) {
    this.compileExpr(stmt.expr);
    if (this.scopeDepth === 0) {
      this.defineGlobal(stmt.name, stmt.line, stmt.col);
      return;
    }
    const local = this.findLocal(stmt.name);
    if (!local || local.depth !== this.scopeDepth) {
      throw new AegisError(`'${stmt.name}' is already declared in this scope`, stmt.line, stmt.col);
    }
    this.emit(Op.SET_LOCAL, local.slot, 1);
    if (!this.assigned.has(stmt.name)) {
      const value = evalConst(stmt.expr, this.known);
      if (value !== undefined) this.known.set(stmt.name, { v: value, t: typeOf(value) });
    }
  }

  private compileIf(stmt: Extract<Stmt, { type: "if" }>) {
    const elseJump = this.compileUnless(stmt.cond);
    const saved = this.snapshot();
    this.enterScope(stmt.then);
    this.known = saved;
    const endJump = stmt.else ? this.emit(Op.JUMP) : -1;
    this.patch(elseJump);
    if (stmt.else) {
      const afterThen = this.snapshot();
      this.known = saved;
      this.enterScope(stmt.else);
      this.known = afterThen;
      this.patch(endJump);
    }
  }

  private compileWhile(stmt: Extract<Stmt, { type: "while" }>) {
    const start = this.chunk.ops.length;
    const exit = this.compileUnless(stmt.cond);
    const saved = this.snapshot();
    this.enterScope(stmt.body);
    this.known = saved;
    this.emit(Op.JUMP, 0, start - this.chunk.ops.length - 1);
    this.patch(exit);
  }

  private compileFor(stmt: Extract<Stmt, { type: "for" }>) {
    const rangeArgs = this.rangeCall(stmt.expr);
    if (rangeArgs && !this.captured.has(stmt.name)) {
      this.compileCounted(stmt, rangeArgs);
      return;
    }
    if (rangeArgs) {
      if (rangeArgs.length === 1) {
        this.emit(Op.CONST, this.constIndex(0));
        this.compileExpr(rangeArgs[0]);
        this.emit(Op.CONST, this.constIndex(1));
      } else if (rangeArgs.length === 2) {
        this.compileExpr(rangeArgs[0]);
        this.compileExpr(rangeArgs[1]);
        this.emit(Op.CONST, this.constIndex(1));
      } else {
        this.compileExpr(rangeArgs[0]);
        this.compileExpr(rangeArgs[1]);
        this.compileExpr(rangeArgs[2]);
      }
      this.emit(Op.RANGE);
    } else {
      this.compileExpr(stmt.expr);
      this.emit(Op.ITER);
    }
    this.beginScope();
    const cursor = this.addLocal("*c", stmt.line, stmt.col);
    this.addLocal(stmt.name, stmt.line, stmt.col);
    this.hoist(stmt.body);
    this.emit(Op.SET_LOCAL, cursor.slot, 1);
    const loop = this.chunk.ops.length;
    const exit = this.emit(Op.NEXT, cursor.slot);
    this.emitRefresh();
    const item = this.findLocal(stmt.name);
    if (!item) throw new AegisError("missing loop name", stmt.line, stmt.col);
    this.emit(Op.SET_LOCAL, item.slot, 1);
    const saved = this.snapshot();
    this.compileStmts(stmt.body);
    this.known = saved;
    this.emit(Op.JUMP, 0, loop - this.chunk.ops.length - 1);
    this.patch(exit);
    this.endScope();
  }

  private compileCounted(stmt: Extract<Stmt, { type: "for" }>, args: Expr[]) {
    this.beginScope();
    const item = this.addLocal(stmt.name, stmt.line, stmt.col);
    const end = this.addLocal("*e", stmt.line, stmt.col);
    const step = this.addLocal("*s", stmt.line, stmt.col);
    this.hoist(stmt.body);
    if (args.length === 1) this.emit(Op.CONST, this.constIndex(0));
    else this.compileExpr(args[0]);
    this.emit(Op.SET_LOCAL, item.slot, 1);
    this.compileExpr(args.length === 1 ? args[0] : args[1]);
    this.emit(Op.SET_LOCAL, end.slot, 1);
    if (args.length === 3) this.compileExpr(args[2]);
    else this.emit(Op.CONST, this.constIndex(1));
    this.emit(Op.SET_LOCAL, step.slot, 1);
    this.emit3(Op.RANGE_OK, item.slot, end.slot, step.slot);
    const loop = this.chunk.ops.length;
    const exit = this.emit3(Op.JUMP_RANGE, item.slot, 0, end.slot);
    this.emitRefresh();
    const saved = this.snapshot();
    this.compileStmts(stmt.body);
    this.known = saved;
    this.emit3(Op.STEP_JUMP, item.slot, loop - this.chunk.ops.length - 1, step.slot);
    this.patch(exit);
    this.endScope();
  }

  private compileUnless(expr: Expr): number {
    if (expr.type === "binary") {
      const left = this.localSlot(expr.left);
      const right = this.localSlot(expr.right);
      if (left !== null && right !== null) {
        const op =
          expr.op === "<"
            ? Op.UNLESS_LT
            : expr.op === "<="
              ? Op.UNLESS_LE
              : expr.op === ">"
                ? Op.UNLESS_GT
                : expr.op === ">="
                  ? Op.UNLESS_GE
                  : 0;
        if (op) return this.emit3(op, left, 0, right);
      }
    }
    this.compileExpr(expr);
    return this.emit(Op.JUMP_IF_FALSE_POP);
  }

  private fuseAssign(stmt: Extract<Stmt, { type: "assign" }>): boolean {
    const dest = this.findLocal(stmt.name);
    if (!dest) return false;
    const expr = stmt.expr;
    if (expr.type !== "binary") return false;
    if (expr.op !== "+" && expr.op !== "-" && expr.op !== "*") return false;
    const left = this.localSlot(expr.left);
    const right = this.localSlot(expr.right);
    if (left !== null && right !== null) {
      const op = expr.op === "+" ? Op.ADD_LL : expr.op === "-" ? Op.SUB_LL : Op.MUL_LL;
      this.emit3(op, dest.slot, left, right);
      return true;
    }
    if (left !== null && expr.right.type === "number") {
      const op = expr.op === "+" ? Op.ADD_LK : expr.op === "-" ? Op.SUB_LK : Op.MUL_LK;
      this.emit3(op, dest.slot, left, this.constIndex(expr.right.value));
      return true;
    }
    if (right !== null && expr.left.type === "number" && expr.op !== "-") {
      const op = expr.op === "+" ? Op.ADD_LK : Op.MUL_LK;
      this.emit3(op, dest.slot, right, this.constIndex(expr.left.value));
      return true;
    }
    return false;
  }

  private localSlot(expr: Expr): number | null {
    if (expr.type !== "ident") return null;
    return this.findLocal(expr.name)?.slot ?? null;
  }

  private compileGuard(stmt: Extract<Stmt, { type: "guard" }>) {
    const verdict = prove(stmt.expr, this.known);
    if (verdict === "true") {
      this.stats.proved += 1;
      this.learn(stmt.expr);
      return;
    }
    if (verdict === "false") {
      const why =
        stmt.message?.type === "string" ? `shield is impossible — ${stmt.message.value}` : "shield is impossible";
      throw new AegisError(why, stmt.line, stmt.col);
    }
    this.stats.live += 1;
    this.compileExpr(stmt.expr);
    const skip = this.emit(Op.JUMP_IF_TRUE_POP);
    if (stmt.message) {
      this.compileExpr(stmt.message);
      this.emit(Op.BREACH);
    } else {
      this.emit(Op.BREACH_BARE);
    }
    this.patch(skip);
    this.learn(stmt.expr);
  }

  private compilePermit(stmt: Extract<Stmt, { type: "permit" }>) {
    absorbPermit(this.limits, this.permits, stmt);
  }

  private enterScope(stmts: Stmt[]) {
    this.beginScope();
    this.hoist(stmts);
    this.emitRefresh();
    this.compileStmts(stmts);
    this.endScope();
  }

  private compileExpr(expr: Expr) {
    this.at(expr);
    const folded = evalConst(expr, this.known);
    if (folded !== undefined && (expr.type !== "ident" || typeof folded !== "object")) {
      this.emitValue(folded);
      return;
    }
    switch (expr.type) {
      case "number":
        this.emit(Op.CONST, this.constIndex(expr.value));
        return;
      case "string":
        this.emit(Op.CONST, this.constIndex(expr.value));
        return;
      case "bool":
        this.emit(expr.value ? Op.TRUE : Op.FALSE);
        return;
      case "null":
        this.emit(Op.NULL);
        return;
      case "ident":
        this.loadName(expr.name, expr.line, expr.col);
        return;
      case "list":
        for (const item of expr.items) this.compileExpr(item);
        this.emit(Op.LIST, expr.items.length);
        return;
      case "vec":
        for (const item of expr.items) this.compileExpr(item);
        this.emit(Op.VEC, expr.items.length);
        return;
      case "seal":
        for (const field of expr.fields) {
          this.emit(Op.CONST, this.constIndex(field.name));
          this.compileExpr(field.expr);
        }
        this.emit(Op.SEAL, expr.fields.length);
        return;
      case "unary":
        this.compileExpr(expr.expr);
        this.emit(expr.op === "not" ? Op.NOT : Op.NEG);
        return;
      case "binary":
        this.compileBinary(expr);
        return;
      case "call":
        this.compileExpr(expr.callee);
        for (const arg of expr.args) this.compileExpr(arg);
        this.emit(Op.CALL, expr.args.length);
        return;
      case "index":
        this.compileExpr(expr.target);
        this.compileExpr(expr.index);
        this.emit(Op.INDEX);
        return;
      case "member":
        this.compileExpr(expr.target);
        this.emit(Op.GET_FIELD, this.constIndex(expr.name));
        return;
      case "fn":
        this.compileFunction(null, expr.params, expr.body, expr.line, expr.col);
        return;
      default:
        return;
    }
  }

  private compileBinary(expr: Extract<Expr, { type: "binary" }>) {
    if (expr.op === "and") {
      this.compileExpr(expr.left);
      const jump = this.emit(Op.JUMP_IF_FALSE_KEEP);
      this.compileExpr(expr.right);
      this.patch(jump);
      return;
    }
    if (expr.op === "or") {
      this.compileExpr(expr.left);
      const jump = this.emit(Op.JUMP_IF_TRUE_KEEP);
      this.compileExpr(expr.right);
      this.patch(jump);
      return;
    }
    if (expr.op === "is") {
      this.compileExpr(expr.left);
      const name = expr.right.type === "ident" ? expr.right.name : "";
      this.emit(Op.IS, this.constIndex(name));
      return;
    }
    this.compileExpr(expr.left);
    this.compileExpr(expr.right);
    const op =
      expr.op === "+"
        ? Op.ADD
        : expr.op === "-"
          ? Op.SUB
          : expr.op === "*"
            ? Op.MUL
            : expr.op === "/"
              ? Op.DIV
              : expr.op === "%"
                ? Op.MOD
                : expr.op === "=="
                  ? Op.EQ
                  : expr.op === "!="
                    ? Op.NE
                    : expr.op === "<"
                      ? Op.LT
                      : expr.op === "<="
                        ? Op.LE
                        : expr.op === ">"
                          ? Op.GT
                          : Op.GE;
    this.emit(op);
  }

  private storeBinding(name: string, line: number, col: number) {
    if (this.scopeDepth === 0) {
      this.defineGlobal(name, line, col);
      return;
    }
    const local = this.findLocal(name);
    if (!local) throw new AegisError(`'${name}' is already declared in this scope`, line, col);
    this.emit(Op.SET_LOCAL, local.slot, 1, line, col);
  }

  private storeExisting(name: string, line: number, col: number) {
    const local = this.findLocal(name);
    if (local) {
      this.emit(Op.SET_LOCAL, local.slot, 0, line, col);
      return;
    }
    const up = this.resolveUpvalue(name);
    if (up !== -1) {
      this.emit(Op.SET_UP, up, 0, line, col);
      return;
    }
    this.emit(Op.SET_GLOBAL, this.constIndex(name), 0, line, col);
  }

  private loadName(name: string, line: number, col: number) {
    const local = this.findLocal(name);
    if (local) {
      this.emit(Op.GET_LOCAL, local.slot, 0, line, col);
      return;
    }
    const up = this.resolveUpvalue(name);
    if (up !== -1) {
      this.emit(Op.GET_UP, up, 0, line, col);
      return;
    }
    this.emit(Op.GET_GLOBAL, this.constIndex(name), 0, line, col);
  }

  private defineGlobal(name: string, line: number, col: number) {
    if (this.defined.has(name)) {
      throw new AegisError(`'${name}' is already declared in this scope`, line, col);
    }
    this.defined.add(name);
    this.emit(Op.DEFINE_GLOBAL, this.constIndex(name), 0, line, col);
  }

  private rangeCall(expr: Expr): Expr[] | null {
    if (this.fusionBlocked) return null;
    if (expr.type !== "call" || expr.callee.type !== "ident" || expr.callee.name !== "range") return null;
    if (expr.args.length < 1 || expr.args.length > 3) return null;
    if (this.findLocal("range")) return null;
    if (this.resolveUpvalue("range") !== -1) return null;
    return expr.args;
  }

  private learn(expr: Expr) {
    if (expr.type !== "binary") return;
    if (expr.op === "and") {
      this.learn(expr.left);
      this.learn(expr.right);
      return;
    }
    if (expr.left.type !== "ident" || !this.isStable(expr.left.name)) return;
    if (expr.op === "is" && expr.right.type === "ident") {
      const prev = this.known.get(expr.left.name) ?? {};
      this.known.set(expr.left.name, { ...prev, t: expr.right.name });
      return;
    }
    if (expr.op === "==") {
      const value = evalConst(expr.right, this.known);
      if (value !== undefined) this.known.set(expr.left.name, { v: value, t: typeOf(value) });
    }
  }

  private isStable(name: string): boolean {
    return Boolean(this.findLocal(name)) && !this.assigned.has(name);
  }

  private snapshot(): Map<string, Knowledge> {
    return new Map(this.known);
  }

  private hoist(stmts: Stmt[]) {
    for (const stmt of stmts) {
      if (stmt.type === "let" || stmt.type === "fn") this.addLocal(stmt.name, stmt.line, stmt.col);
    }
  }

  private emitRefresh() {
    for (const local of this.locals) {
      if (local.depth !== this.scopeDepth) continue;
      if (local.name.startsWith("*")) continue;
      if (!this.captured.has(local.name)) continue;
      this.emit(Op.BOX, local.slot);
    }
  }

  private beginScope() {
    this.scopeDepth += 1;
  }

  private endScope() {
    this.scopeDepth -= 1;
    while (this.locals.length > 0 && this.locals[this.locals.length - 1].depth > this.scopeDepth) {
      this.locals.pop();
    }
    const last = this.locals[this.locals.length - 1];
    this.slotCount = last ? last.slot + 1 : 0;
  }

  private addLocal(name: string, line: number, col: number): Local {
    if (!name.startsWith("*")) {
      for (const local of this.locals) {
        if (local.depth === this.scopeDepth && local.name === name) {
          throw new AegisError(`'${name}' is already declared in this scope`, line, col);
        }
      }
    }
    const local = { name, slot: this.slotCount, depth: this.scopeDepth };
    this.chunk.slotNames[local.slot] = name;
    this.slotCount += 1;
    if (this.slotCount > this.maxSlots) this.maxSlots = this.slotCount;
    this.locals.push(local);
    return local;
  }

  private findLocal(name: string): Local | null {
    for (let i = this.locals.length - 1; i >= 0; i--) {
      const local = this.locals[i];
      if (local.name === name) return local;
    }
    return null;
  }

  private resolveUpvalue(name: string): number {
    if (!this.parent) return -1;
    const local = this.parent.findLocal(name);
    if (local) return this.addUpvalue(true, local.slot);
    const up = this.parent.resolveUpvalue(name);
    if (up !== -1) return this.addUpvalue(false, up);
    return -1;
  }

  private addUpvalue(local: boolean, index: number): number {
    const ups = this.chunk.upvalues;
    for (let i = 0; i < ups.length; i++) {
      if (ups[i].local === local && ups[i].index === index) return i;
    }
    ups.push({ local, index });
    return ups.length - 1;
  }

  private constIndex(value: Value): number {
    const consts = this.chunk.consts;
    for (let i = 0; i < consts.length; i++) {
      if (Object.is(consts[i], value)) return i;
    }
    consts.push(value);
    return consts.length - 1;
  }

  private emit(op: number, a = 0, b = 0, line = this.line, col = this.col, c = 0): number {
    this.chunk.ops.push(op);
    this.chunk.a.push(a);
    this.chunk.b.push(b);
    this.chunk.c.push(c);
    this.chunk.lines.push(line);
    this.chunk.cols.push(col);
    return this.chunk.ops.length - 1;
  }

  private emit3(op: number, a: number, b: number, c: number): number {
    return this.emit(op, a, b, this.line, this.col, c);
  }

  private emitValue(value: Value) {
    if (value === null) this.emit(Op.NULL);
    else if (value === true) this.emit(Op.TRUE);
    else if (value === false) this.emit(Op.FALSE);
    else if (typeof value === "number" || typeof value === "string" || isVec(value)) {
      this.emit(Op.CONST, this.constIndex(value));
    } else {
      this.emit(Op.NULL);
    }
  }

  private patch(at: number) {
    this.chunk.b[at] = this.chunk.ops.length - at - 1;
  }

  private at(node: { line: number; col: number }) {
    this.line = node.line;
    this.col = node.col;
  }
}

function prove(expr: Expr, known: Map<string, Knowledge>): "true" | "false" | "maybe" {
  const value = evalConst(expr, known);
  if (value === undefined) return "maybe";
  return truthy(value) ? "true" : "false";
}

function evalConst(expr: Expr, known: Map<string, Knowledge>): Value | undefined {
  switch (expr.type) {
    case "number":
    case "string":
    case "bool":
      return expr.value;
    case "null":
      return null;
    case "ident": {
      const fact = known.get(expr.name);
      return fact && fact.v !== undefined ? fact.v : undefined;
    }
    case "unary": {
      const value = evalConst(expr.expr, known);
      if (value === undefined) return undefined;
      if (expr.op === "not") return !truthy(value);
      if (isVec(value)) return negVec(value);
      if (typeof value !== "number") return undefined;
      return -value;
    }
    case "binary": {
      if (expr.op === "is" && expr.right.type === "ident") {
        if (expr.left.type === "ident") {
          const fact = known.get(expr.left.name);
          if (fact?.v !== undefined) return typeOf(fact.v) === expr.right.name;
          if (fact?.t) return fact.t === expr.right.name;
        }
        const left = evalConst(expr.left, known);
        if (left === undefined) return undefined;
        return typeOf(left) === expr.right.name;
      }
      if (expr.op === "and") {
        const left = evalConst(expr.left, known);
        if (left === undefined) return undefined;
        if (!truthy(left)) return left;
        return evalConst(expr.right, known);
      }
      if (expr.op === "or") {
        const left = evalConst(expr.left, known);
        if (left === undefined) return undefined;
        if (truthy(left)) return left;
        return evalConst(expr.right, known);
      }
      const left = evalConst(expr.left, known);
      const right = evalConst(expr.right, known);
      if (left === undefined || right === undefined) return undefined;
      try {
        return applyBin(expr.op, left, right);
      } catch {
        return undefined;
      }
    }
    case "vec": {
      const nums: number[] = [];
      for (const item of expr.items) {
        const value = evalConst(item, known);
        if (typeof value !== "number") return undefined;
        nums.push(value);
      }
      return freshVec(nums);
    }
    default:
      return undefined;
  }
}

function assignedNames(stmts: Stmt[]): Set<string> {
  const names = new Set<string>();
  const visitStmts = (list: Stmt[]) => {
    for (const stmt of list) visitStmt(stmt);
  };
  const visitStmt = (stmt: Stmt) => {
    if (stmt.type === "assign") names.add(stmt.name);
    if (stmt.type === "fn") visitStmts(stmt.body);
    if (stmt.type === "for" || stmt.type === "while" || stmt.type === "block") visitStmts(stmt.body);
    if (stmt.type === "if") {
      visitStmts(stmt.then);
      if (stmt.else) visitStmts(stmt.else);
    }
    const expr =
      stmt.type === "let" || stmt.type === "say" || stmt.type === "expr"
        ? stmt.expr
        : stmt.type === "return" || stmt.type === "guard"
          ? stmt.expr
          : stmt.type === "assign" || stmt.type === "indexAssign" || stmt.type === "fieldAssign"
            ? stmt.expr
            : null;
    if (expr) visitExpr(expr);
    if (stmt.type === "guard" && stmt.message) visitExpr(stmt.message);
    if (stmt.type === "indexAssign") {
      visitExpr(stmt.target);
      visitExpr(stmt.index);
    }
    if (stmt.type === "fieldAssign") visitExpr(stmt.target);
    if (stmt.type === "if") visitExpr(stmt.cond);
    if (stmt.type === "while") visitExpr(stmt.cond);
    if (stmt.type === "for") visitExpr(stmt.expr);
  };
  const visitExpr = (expr: Expr) => {
    if (expr.type === "fn") visitStmts(expr.body);
    if (expr.type === "unary") visitExpr(expr.expr);
    if (expr.type === "binary") {
      visitExpr(expr.left);
      visitExpr(expr.right);
    }
    if (expr.type === "call") {
      visitExpr(expr.callee);
      expr.args.forEach(visitExpr);
    }
    if (expr.type === "list" || expr.type === "vec") expr.items.forEach(visitExpr);
    if (expr.type === "seal") expr.fields.forEach((field) => visitExpr(field.expr));
    if (expr.type === "index" || expr.type === "member") visitExpr(expr.target);
    if (expr.type === "index") visitExpr(expr.index);
  };
  visitStmts(stmts);
  return names;
}

function analyzeCaptures(params: string[], body: Stmt[]): Set<string> {
  const mine = new Set(params);
  collectLocals(body, mine);
  const captured = new Set<string>();
  scanStmts(body, mine, captured);
  return captured;
}

function collectLocals(stmts: Stmt[], names: Set<string>) {
  for (const stmt of stmts) {
    if (stmt.type === "let" || stmt.type === "fn") names.add(stmt.name);
    if (stmt.type === "for") {
      names.add(stmt.name);
      collectLocals(stmt.body, names);
    } else if (stmt.type === "if") {
      collectLocals(stmt.then, names);
      if (stmt.else) collectLocals(stmt.else, names);
    } else if (stmt.type === "while" || stmt.type === "block") {
      collectLocals(stmt.body, names);
    }
  }
}

function scanStmts(stmts: Stmt[], mine: Set<string>, captured: Set<string>) {
  for (const stmt of stmts) {
    if (stmt.type === "fn") scanFunction(stmt.params, stmt.body, mine, captured);
    else if (stmt.type === "for") scanStmts(stmt.body, mine, captured);
    else if (stmt.type === "if") {
      scanStmts(stmt.then, mine, captured);
      if (stmt.else) scanStmts(stmt.else, mine, captured);
    } else if (stmt.type === "while" || stmt.type === "block") scanStmts(stmt.body, mine, captured);
    eachExpr(stmt, (expr) => findNestedFns(expr, mine, captured));
  }
}

function scanFunction(params: string[], body: Stmt[], mine: Set<string>, captured: Set<string>) {
  walkStmts(body, [new Set(params)], mine, captured);
}

function walkStmts(stmts: Stmt[], scopes: Set<string>[], mine: Set<string>, captured: Set<string>) {
  for (const stmt of stmts) walkStmt(stmt, scopes, mine, captured);
}

function walkStmt(stmt: Stmt, scopes: Set<string>[], mine: Set<string>, captured: Set<string>) {
  const top = scopes[scopes.length - 1];
  if (stmt.type === "let") {
    eachExpr(stmt, (expr) => walkExpr(expr, scopes, mine, captured));
    top.add(stmt.name);
    return;
  }
  if (stmt.type === "fn") {
    scanFunction(stmt.params, stmt.body, mine, captured);
    top.add(stmt.name);
    return;
  }
  if (stmt.type === "for") {
    walkExpr(stmt.expr, scopes, mine, captured);
    const next = new Set(top);
    next.add(stmt.name);
    walkStmts(stmt.body, [...scopes.slice(0, -1), next], mine, captured);
    return;
  }
  if (stmt.type === "if") {
    walkExpr(stmt.cond, scopes, mine, captured);
    walkStmts(stmt.then, [...scopes.slice(0, -1), new Set(top)], mine, captured);
    if (stmt.else) walkStmts(stmt.else, [...scopes.slice(0, -1), new Set(top)], mine, captured);
    return;
  }
  if (stmt.type === "while") {
    walkExpr(stmt.cond, scopes, mine, captured);
    walkStmts(stmt.body, [...scopes.slice(0, -1), new Set(top)], mine, captured);
    return;
  }
  if (stmt.type === "block") {
    walkStmts(stmt.body, [...scopes.slice(0, -1), new Set(top)], mine, captured);
    return;
  }
  eachExpr(stmt, (expr) => walkExpr(expr, scopes, mine, captured));
}

function walkExpr(expr: Expr, scopes: Set<string>[], mine: Set<string>, captured: Set<string>) {
  if (expr.type === "ident") {
    if (!inScopes(expr.name, scopes) && mine.has(expr.name)) captured.add(expr.name);
    return;
  }
  if (expr.type === "fn") {
    scanFunction(expr.params, expr.body, mine, captured);
    return;
  }
  if (expr.type === "unary") walkExpr(expr.expr, scopes, mine, captured);
  if (expr.type === "binary") {
    walkExpr(expr.left, scopes, mine, captured);
    walkExpr(expr.right, scopes, mine, captured);
  }
  if (expr.type === "call") {
    walkExpr(expr.callee, scopes, mine, captured);
    expr.args.forEach((arg) => walkExpr(arg, scopes, mine, captured));
  }
  if (expr.type === "list" || expr.type === "vec") expr.items.forEach((item) => walkExpr(item, scopes, mine, captured));
  if (expr.type === "seal") expr.fields.forEach((field) => walkExpr(field.expr, scopes, mine, captured));
  if (expr.type === "index") {
    walkExpr(expr.target, scopes, mine, captured);
    walkExpr(expr.index, scopes, mine, captured);
  }
  if (expr.type === "member") walkExpr(expr.target, scopes, mine, captured);
}

function inScopes(name: string, scopes: Set<string>[]): boolean {
  for (let i = scopes.length - 1; i >= 0; i--) {
    if (scopes[i].has(name)) return true;
  }
  return false;
}

function findNestedFns(expr: Expr, mine: Set<string>, captured: Set<string>) {
  if (expr.type === "fn") {
    scanFunction(expr.params, expr.body, mine, captured);
    return;
  }
  if (expr.type === "unary") findNestedFns(expr.expr, mine, captured);
  if (expr.type === "binary") {
    findNestedFns(expr.left, mine, captured);
    findNestedFns(expr.right, mine, captured);
  }
  if (expr.type === "call") {
    findNestedFns(expr.callee, mine, captured);
    expr.args.forEach((arg) => findNestedFns(arg, mine, captured));
  }
  if (expr.type === "list" || expr.type === "vec") expr.items.forEach((item) => findNestedFns(item, mine, captured));
  if (expr.type === "seal") expr.fields.forEach((field) => findNestedFns(field.expr, mine, captured));
  if (expr.type === "index") {
    findNestedFns(expr.target, mine, captured);
    findNestedFns(expr.index, mine, captured);
  }
  if (expr.type === "member") findNestedFns(expr.target, mine, captured);
}

function eachExpr(stmt: Stmt, visit: (expr: Expr) => void) {
  if (stmt.type === "let" || stmt.type === "say" || stmt.type === "expr" || stmt.type === "assign") visit(stmt.expr);
  if (stmt.type === "return" && stmt.expr) visit(stmt.expr);
  if (stmt.type === "guard") {
    visit(stmt.expr);
    if (stmt.message) visit(stmt.message);
  }
  if (stmt.type === "indexAssign") {
    visit(stmt.target);
    visit(stmt.index);
    visit(stmt.expr);
  }
  if (stmt.type === "fieldAssign") {
    visit(stmt.target);
    visit(stmt.expr);
  }
  if (stmt.type === "for") visit(stmt.expr);
  if (stmt.type === "if" || stmt.type === "while") visit(stmt.cond);
}
