import { type Chunk, type Compiled, compile, countOps, listing, Op } from "./compile.ts";
import { AegisError } from "./errors.ts";
import { executeJs } from "./jsrun.ts";
import { runNative } from "./native-run.ts";
import { deviceLine } from "./gpu.ts";
import { rangeSpan, createBuiltins } from "./stdlib.ts";
import { isTensor, readTensorIndex, writeTensorIndex } from "./tensor.ts";
import {
  applyBin,
  display,
  freshVec,
  isCursor,
  isFn,
  isNative,
  isSeal,
  isVec,
  negate,
  negVec,
  truthy,
  typeOf,
  type Box,
  type Closure,
  type Cursor,
  type Value,
} from "./value.ts";


export interface RunFailure {
  message: string;
  line: number;
  col: number;
}

export interface CoreProfile {
  cycles: number;
  instructions: number;
  proved: number;
  live: number;
  permits: string[];
  listing: string[];
  device: string;
  engine: "native" | "js";
}

export interface RunResult {
  ok: boolean;
  lines: string[];
  error?: RunFailure;
  steps: number;
  ms: number;
  core?: CoreProfile;
}

type Frame = {
  closure: Closure;
  ip: number;
  slots: Box[];
  stackBase: number;
  line: number;
  col: number;
};

export function runAegis(source: string, engine: "auto" | "js" | "native" = "auto"): RunResult {
  const started = performance.now();
  let compiled: Compiled;
  try {
    compiled = compile(source);
  } catch (err) {
    return finish(false, [], err, 0, started);
  }
  const profile = (steps: number, which: "native" | "js"): CoreProfile => ({
    cycles: steps,
    instructions: countOps(compiled.chunk),
    proved: compiled.proved,
    live: compiled.live,
    permits: compiled.permits,
    listing: listing(compiled.chunk, 5),
    device: deviceLine(),
    engine: which,
  });
  if (engine !== "js") {
    const native = runNative(source);
    const compileFailed = native?.error?.message === "native compile failed";
    if (native && !compileFailed) {
      if (native.ok) return finish(true, native.lines, null, native.steps, started, profile(native.steps, "native"));
      const failure = native.error
        ? new AegisError(native.error.message, native.error.line, native.error.col)
        : new Error("native program failed");
      return finish(false, native.lines, failure, native.steps, started, profile(native.steps, "native"));
    }
    if (engine === "native") {
      const message = native?.error?.message ?? "this program has no native lowering";
      return finish(false, [], new Error(message), 0, started, profile(0, "native"));
    }
  }
  const ran = executeJs(source, compiled.permits, compiled.limits);
  if (ran.ok) return finish(true, ran.lines, null, ran.steps, started, profile(ran.steps, "js"));
  return finish(false, ran.lines, ran.error, ran.steps, started, profile(ran.steps, "js"));
}

function finish(
  ok: boolean,
  lines: string[],
  err: unknown,
  steps: number,
  started: number,
  core?: CoreProfile,
): RunResult {
  const ms = Math.max(0, Math.round(performance.now() - started));
  if (ok) return { ok, lines, steps, ms, core };
  if (err instanceof AegisError) {
    return {
      ok: false,
      lines,
      error: { message: err.message, line: err.line, col: err.col },
      steps,
      ms,
      core,
    };
  }
  const message = err instanceof Error ? err.message : "unknown error";
  return { ok: false, lines, error: { message, line: 1, col: 1 }, steps, ms, core };
}

export class VM {
  lines: string[] = [];
  cycles = 0;
  private readonly compiled: Compiled;
  private readonly builtins: Map<string, Value>;
  private readonly globals = new Map<string, Value>();
  private readonly stack: Value[] = [];
  private readonly frames: Frame[] = [];
  private depth = 0;

  constructor(compiled: Compiled) {
    this.compiled = compiled;
    this.builtins = createBuiltins(new Set(compiled.permits), compiled.limits);
  }

  profile(): CoreProfile {
    return {
      cycles: this.cycles,
      instructions: countOps(this.compiled.chunk),
      proved: this.compiled.proved,
      live: this.compiled.live,
      permits: this.compiled.permits,
      listing: listing(this.compiled.chunk, 5),
      device: deviceLine(),
      engine: "js",
    };
  }

  run() {
    const main: Closure = {
      kind: "fn",
      name: null,
      arity: 0,
      chunk: this.compiled.chunk,
      upvalues: [],
    };
    this.frames.push(this.makeFrame(main, []));
    this.loop();
  }

  private loop() {
    while (this.frames.length > 0) {
      const frame = this.frames[this.frames.length - 1];
      const chunk = frame.closure.chunk;
      if (frame.ip >= chunk.ops.length) return;
      this.cycles += 1;
      if (this.cycles > this.compiled.limits.steps) this.fail(frame, "shield stopped the program — too many steps");
      const ip = frame.ip;
      frame.line = chunk.lines[ip] || 1;
      frame.col = chunk.cols[ip] || 1;
      const op = chunk.ops[ip];
      const a = chunk.a[ip];
      const b = chunk.b[ip];
      const c = chunk.c[ip];
      frame.ip += 1;
      this.exec(frame, chunk, op, a, b, c);
    }
  }

  private exec(frame: Frame, chunk: Chunk, op: number, a: number, b: number, c: number) {
    switch (op) {
      case Op.CONST: {
        const value = chunk.consts[a];
        this.push(isVec(value) ? freshVec(value.data) : value);
        return;
      }
      case Op.NULL:
        this.push(null);
        return;
      case Op.TRUE:
        this.push(true);
        return;
      case Op.FALSE:
        this.push(false);
        return;
      case Op.POP:
        this.pop(frame);
        return;
      case Op.ADD:
      case Op.SUB:
      case Op.MUL:
      case Op.DIV:
      case Op.MOD: {
        const right = this.pop(frame);
        const left = this.pop(frame);
        this.push(this.combine(frame, opcodeName(op), left, right));
        return;
      }
      case Op.EQ:
      case Op.NE:
      case Op.LT:
      case Op.LE:
      case Op.GT:
      case Op.GE: {
        const right = this.pop(frame);
        const left = this.pop(frame);
        this.push(this.combine(frame, opcodeName(op), left, right));
        return;
      }
      case Op.IS: {
        const value = this.pop(frame);
        this.push(typeOf(value) === chunk.consts[a]);
        return;
      }
      case Op.NEG: {
        const value = this.pop(frame);
        if (isVec(value)) {
          this.push(negVec(value));
          return;
        }
        this.push(this.guard(frame, () => negate(value)));
        return;
      }
      case Op.NOT:
        this.push(!truthy(this.pop(frame)));
        return;
      case Op.JUMP:
        frame.ip += b;
        return;
      case Op.JUMP_IF_FALSE_POP: {
        const value = this.pop(frame);
        if (!truthy(value)) frame.ip += b;
        return;
      }
      case Op.JUMP_IF_TRUE_POP: {
        const value = this.pop(frame);
        if (truthy(value)) frame.ip += b;
        return;
      }
      case Op.JUMP_IF_FALSE_KEEP:
        if (!truthy(this.peek(frame))) frame.ip += b;
        else this.pop(frame);
        return;
      case Op.JUMP_IF_TRUE_KEEP:
        if (truthy(this.peek(frame))) frame.ip += b;
        else this.pop(frame);
        return;
      case Op.GET_LOCAL:
        this.push(this.readBox(frame, frame.slots[a], chunk.slotNames[a] ?? "value"));
        return;
      case Op.SET_LOCAL:
        this.writeBox(frame, frame.slots[a], this.pop(frame), b === 1, chunk.slotNames[a] ?? "value");
        return;
      case Op.GET_UP:
        this.push(this.readBox(frame, frame.closure.upvalues[a], "value"));
        return;
      case Op.SET_UP:
        this.writeBox(frame, frame.closure.upvalues[a], this.pop(frame), false, "value");
        return;
      case Op.GET_GLOBAL:
        this.push(this.readGlobal(frame, String(chunk.consts[a])));
        return;
      case Op.SET_GLOBAL:
        this.writeGlobal(frame, String(chunk.consts[a]), this.pop(frame));
        return;
      case Op.DEFINE_GLOBAL:
        this.defineGlobal(frame, String(chunk.consts[a]), this.pop(frame));
        return;
      case Op.CALL:
        this.call(frame, a);
        return;
      case Op.RETURN: {
        const value = this.pop(frame);
        const base = frame.stackBase;
        const nested = this.frames.length > 1;
        this.frames.pop();
        this.stack.length = base;
        if (nested) this.depth -= 1;
        if (this.frames.length === 0) return;
        this.push(value);
        return;
      }
      case Op.SAY: {
        if (this.lines.length >= this.compiled.limits.lines) {
          this.fail(frame, "shield stopped the program — too much output");
        }
        this.lines.push(display(this.pop(frame), false));
        return;
      }
      case Op.BREACH:
        this.fail(frame, display(this.pop(frame), false));
        return;
      case Op.BREACH_BARE:
        this.fail(frame, "guard failed");
        return;
      case Op.LIST: {
        const items = this.stack.splice(this.stack.length - a, a);
        this.push(items);
        return;
      }
      case Op.VEC: {
        const items = this.stack.splice(this.stack.length - a, a);
        const data = new Float64Array(a);
        for (let i = 0; i < a; i++) {
          if (typeof items[i] !== "number") this.fail(frame, "vec expects numbers");
          data[i] = items[i] as number;
        }
        this.push(freshVec(data));
        return;
      }
      case Op.INDEX: {
        const index = this.pop(frame);
        const target = this.pop(frame);
        this.push(this.index(frame, target, index));
        return;
      }
      case Op.SET_INDEX: {
        const value = this.pop(frame);
        const index = this.pop(frame);
        const target = this.pop(frame);
        this.setIndex(frame, target, index, value);
        return;
      }
      case Op.GET_FIELD: {
        const target = this.pop(frame);
        this.push(this.getField(frame, target, String(chunk.consts[a])));
        return;
      }
      case Op.SET_FIELD: {
        const value = this.pop(frame);
        const target = this.pop(frame);
        this.setField(frame, target, String(chunk.consts[a]), value);
        return;
      }
      case Op.SEAL: {
        const pairs: [string, Value][] = [];
        for (let i = 0; i < a; i++) {
          const value = this.pop(frame);
          const name = String(this.pop(frame));
          pairs.push([name, value]);
        }
        pairs.reverse();
        this.push({ kind: "seal", fields: new Map(pairs) });
        return;
      }
      case Op.CLOSURE:
        this.push(this.makeClosure(frame, chunk.functions[a]));
        return;
      case Op.BOX:
        frame.slots[a] = { v: null, live: false };
        return;
      case Op.ITER:
        this.push(this.makeIter(frame, this.pop(frame)));
        return;
      case Op.RANGE: {
        const step = this.pop(frame);
        const end = this.pop(frame);
        const start = this.pop(frame);
        this.push(this.makeRange(frame, start, end, step));
        return;
      }
      case Op.NEXT:
        this.next(frame, a, b);
        return;
      case Op.ADD_LL:
        this.binSlots(frame, "+", a, b, c);
        return;
      case Op.SUB_LL:
        this.binSlots(frame, "-", a, b, c);
        return;
      case Op.MUL_LL:
        this.binSlots(frame, "*", a, b, c);
        return;
      case Op.ADD_LK:
        this.binSlotConst(frame, "+", a, b, chunk.consts[c]);
        return;
      case Op.SUB_LK:
        this.binSlotConst(frame, "-", a, b, chunk.consts[c]);
        return;
      case Op.MUL_LK:
        this.binSlotConst(frame, "*", a, b, chunk.consts[c]);
        return;
      case Op.RANGE_OK:
        this.rangeOk(frame, a, b, c);
        return;
      case Op.JUMP_RANGE:
        this.jumpRange(frame, a, c, b);
        return;
      case Op.STEP_JUMP:
        this.stepJump(frame, a, c, b);
        return;
      case Op.UNLESS_LT:
      case Op.UNLESS_LE:
      case Op.UNLESS_GT:
      case Op.UNLESS_GE:
        this.unless(frame, op, a, c, b);
        return;
      default:
        this.fail(frame, "unknown core instruction");
    }
  }

  private next(frame: Frame, slot: number, jump: number) {
    const cursor = frame.slots[slot]?.v;
    if (!isCursor(cursor)) this.fail(frame, "for expects a list, text, or vector");
    if (cursor.mode === "list") {
      if (cursor.index >= cursor.items.length) {
        frame.ip += jump;
        return;
      }
      this.push(cursor.items[cursor.index]);
      cursor.index += 1;
      return;
    }
    if (cursor.mode === "vec") {
      if (cursor.index >= cursor.data.length) {
        frame.ip += jump;
        return;
      }
      this.push(cursor.data[cursor.index]);
      cursor.index += 1;
      return;
    }
    const done = cursor.step > 0 ? cursor.cur >= cursor.end : cursor.cur <= cursor.end;
    if (done) {
      frame.ip += jump;
      return;
    }
    this.push(cursor.cur);
    cursor.cur += cursor.step;
  }

  private makeIter(frame: Frame, value: Value): Cursor {
    if (isVec(value)) return { kind: "cursor", mode: "vec", data: value.data, index: 0 };
    if (typeof value === "string") {
      return { kind: "cursor", mode: "list", items: [...value], index: 0 };
    }
    if (Array.isArray(value)) return { kind: "cursor", mode: "list", items: value, index: 0 };
    this.fail(frame, "for expects a list, text, or vector");
  }

  private makeRange(frame: Frame, start: Value, end: Value, step: Value): Cursor {
    if (typeof start !== "number" || typeof end !== "number" || typeof step !== "number") {
      this.fail(frame, "range() expects an integer");
    }
    this.guard(frame, () => rangeSpan(start, end, step, this.compiled.limits.range));
    return { kind: "cursor", mode: "range", cur: start, end, step };
  }

  private call(frame: Frame, argc: number) {
    const args = this.stack.splice(this.stack.length - argc, argc);
    const callee = this.pop(frame);
    if (this.depth + 1 > this.compiled.limits.depth) this.fail(frame, "shield stopped the program — call stack too deep");
    if (isNative(callee)) {
      this.depth += 1;
      try {
        const value = this.guard(frame, () => callee.call(args));
        this.push(value);
      } finally {
        this.depth -= 1;
      }
      return;
    }
    if (!isFn(callee)) this.fail(frame, "can only call functions");
    if (args.length !== callee.arity) {
      const label = callee.name ?? "function";
      this.fail(frame, `${label}() expects ${callee.arity} argument(s), got ${args.length}`);
    }
    this.depth += 1;
    this.frames.push(this.makeFrame(callee, args));
  }

  private makeFrame(closure: Closure, args: Value[]): Frame {
    const slots: Box[] = Array.from({ length: closure.chunk.maxSlots }, () => ({
      v: null,
      live: false,
    }));
    for (let i = 0; i < args.length; i++) slots[i] = { v: args[i], live: true };
    return {
      closure,
      ip: 0,
      slots,
      stackBase: this.stack.length,
      line: 1,
      col: 1,
    };
  }

  private makeClosure(frame: Frame, chunk: Chunk): Closure {
    const upvalues: Box[] = chunk.upvalues.map((up) =>
      up.local ? frame.slots[up.index] : frame.closure.upvalues[up.index],
    );
    return { kind: "fn", name: chunk.name, arity: chunk.arity, chunk, upvalues };
  }

  private index(frame: Frame, target: Value, index: Value): Value {
    if (typeof index !== "number" || !Number.isInteger(index)) this.fail(frame, "index must be an integer");
    if (isSeal(target)) this.fail(frame, "sealed records use .field, not an index");
    if (isVec(target)) {
      const at = index < 0 ? target.data.length + index : index;
      if (at < 0 || at >= target.data.length) this.fail(frame, "vector index out of range");
      return target.data[at];
    }
    if (isTensor(target)) {
      try {
        return readTensorIndex(target, index);
      } catch (err) {
        this.fail(frame, err instanceof Error ? err.message : "tensor index out of range");
      }
    }
    if (typeof target === "string") {
      const at = index < 0 ? target.length + index : index;
      if (at < 0 || at >= target.length) this.fail(frame, "text index out of range");
      return target[at] ?? "";
    }
    if (Array.isArray(target)) {
      const at = index < 0 ? target.length + index : index;
      if (at < 0 || at >= target.length) this.fail(frame, "list index out of range");
      return target[at];
    }
    this.fail(frame, "only text and lists can be indexed");
  }

  private setIndex(frame: Frame, target: Value, index: Value, value: Value) {
    if (isVec(target)) {
      if (typeof value !== "number") this.fail(frame, "vector slots hold numbers");
      if (typeof index !== "number" || !Number.isInteger(index)) {
        this.fail(frame, "vector index must be an integer");
      }
      const at = index < 0 ? target.data.length + index : index;
      if (at < 0 || at >= target.data.length) this.fail(frame, "vector index out of range");
      target.data[at] = value;
      return;
    }
    if (isTensor(target)) {
      if (typeof value !== "number") this.fail(frame, "tensor slots hold numbers");
      if (typeof index !== "number" || !Number.isInteger(index)) this.fail(frame, "tensor index must be an integer");
      try {
        writeTensorIndex(target, index, value);
      } catch (err) {
        this.fail(frame, err instanceof Error ? err.message : "tensor index out of range");
      }
      return;
    }
    if (!Array.isArray(target)) this.fail(frame, "only lists can be updated by index");
    if (typeof index !== "number" || !Number.isInteger(index)) {
      this.fail(frame, "list index must be an integer");
    }
    const at = index < 0 ? target.length + index : index;
    if (at < 0 || at >= target.length) this.fail(frame, "list index out of range");
    target[at] = value;
  }

  private getField(frame: Frame, target: Value, name: string): Value {
    if (!isSeal(target)) this.fail(frame, "'.' expects a seal");
    if (!target.fields.has(name)) this.fail(frame, `no field '${name}' on this seal`);
    return target.fields.get(name) as Value;
  }

  private setField(frame: Frame, target: Value, name: string, value: Value) {
    if (!isSeal(target)) this.fail(frame, "'.' expects a seal");
    if (!target.fields.has(name)) this.fail(frame, `can't add '${name}' — the seal is closed`);
    target.fields.set(name, value);
  }

  private readGlobal(frame: Frame, name: string): Value {
    if (this.globals.has(name)) return this.globals.get(name) as Value;
    if (this.builtins.has(name)) return this.builtins.get(name) as Value;
    this.fail(frame, `'${name}' is not defined`);
  }

  private writeGlobal(frame: Frame, name: string, value: Value) {
    if (this.globals.has(name)) {
      this.globals.set(name, value);
      return;
    }
    if (this.builtins.has(name)) this.fail(frame, `can't reassign builtin '${name}'`);
    this.fail(frame, `'${name}' is not defined — use let`);
  }

  private defineGlobal(frame: Frame, name: string, value: Value) {
    if (this.globals.has(name)) {
      this.fail(frame, `'${name}' is already declared in this scope`);
    }
    this.globals.set(name, value);
  }

  private readBox(frame: Frame, box: Box, name: string): Value {
    if (!box || !box.live) this.fail(frame, `'${name}' is not defined`);
    return box.v;
  }

  private writeBox(frame: Frame, box: Box, value: Value, declare: boolean, name: string) {
    if (!declare && (!box || !box.live)) this.fail(frame, `'${name}' is not defined — use let`);
    box.v = value;
    box.live = true;
  }

  private push(value: Value) {
    this.stack.push(value);
  }

  private pop(frame: Frame): Value {
    const value = this.stack.pop();
    if (value === undefined) this.fail(frame, "core stack underflow");
    return value;
  }

  private peek(frame: Frame): Value {
    const value = this.stack[this.stack.length - 1];
    if (value === undefined) this.fail(frame, "core stack underflow");
    return value;
  }

  private guard<T>(frame: Frame, run: () => T): T {
    try {
      return run();
    } catch (err) {
      if (err instanceof AegisError) throw err;
      const message = err instanceof Error ? err.message : "builtin failed";
      this.fail(frame, message);
    }
  }

  private fail(frame: Frame, message: string): never {
    throw new AegisError(message, frame.line, frame.col);
  }

  private combine(frame: Frame, op: string, left: Value, right: Value): Value {
    if (typeof left === "number" && typeof right === "number") {
      if (op === "+") return this.arith(frame, left, right, left + right);
      if (op === "-") return this.arith(frame, left, right, left - right);
      if (op === "*") return this.arith(frame, left, right, left * right);
      if (op === "/") {
        if (right === 0) this.fail(frame, "division by zero");
        return left / right;
      }
      if (op === "%") {
        if (right === 0) this.fail(frame, "modulo by zero");
        return left % right;
      }
      if (op === "==") return Object.is(left, right);
      if (op === "!=") return !Object.is(left, right);
      if (op === "<") return left < right;
      if (op === "<=") return left <= right;
      if (op === ">") return left > right;
      if (op === ">=") return left >= right;
    }
    return this.guard(frame, () => applyBin(op, left, right));
  }

  private arith(frame: Frame, left: number, right: number, result: number): number {
    if (Number.isInteger(left) && Number.isInteger(right) && !Number.isSafeInteger(result)) {
      this.fail(frame, "integer overflow");
    }
    return result;
  }

  private binSlots(frame: Frame, op: string, dest: number, left: number, right: number) {
    const chunk = frame.closure.chunk;
    const lv = this.readBox(frame, frame.slots[left], this.slotName(chunk, left));
    const rv = this.readBox(frame, frame.slots[right], this.slotName(chunk, right));
    this.writeBox(frame, frame.slots[dest], this.combine(frame, op, lv, rv), false, this.slotName(chunk, dest));
  }

  private binSlotConst(frame: Frame, op: string, dest: number, left: number, right: Value) {
    const chunk = frame.closure.chunk;
    const lv = this.readBox(frame, frame.slots[left], this.slotName(chunk, left));
    this.writeBox(frame, frame.slots[dest], this.combine(frame, op, lv, right), false, this.slotName(chunk, dest));
  }

  private rangeOk(frame: Frame, cur: number, end: number, step: number) {
    const start = this.readNum(frame, cur);
    const stop = this.readNum(frame, end);
    const by = this.readNum(frame, step);
    this.guard(frame, () => rangeSpan(start, stop, by, this.compiled.limits.range));
  }

  private jumpRange(frame: Frame, curSlot: number, endSlot: number, jump: number) {
    const cur = this.readNum(frame, curSlot);
    const end = this.readNum(frame, endSlot);
    const step = this.readNum(frame, endSlot + 1);
    if (step > 0 ? cur >= end : cur <= end) frame.ip += jump;
  }

  private stepJump(frame: Frame, curSlot: number, stepSlot: number, jump: number) {
    const cur = this.readNum(frame, curSlot);
    const step = this.readNum(frame, stepSlot);
    const next = this.arith(frame, cur, step, cur + step);
    this.writeBox(frame, frame.slots[curSlot], next, false, this.slotName(frame.closure.chunk, curSlot));
    frame.ip += jump;
  }

  private unless(frame: Frame, op: number, leftSlot: number, rightSlot: number, jump: number) {
    const chunk = frame.closure.chunk;
    const left = this.readBox(frame, frame.slots[leftSlot], this.slotName(chunk, leftSlot));
    const right = this.readBox(frame, frame.slots[rightSlot], this.slotName(chunk, rightSlot));
    let pass = false;
    if (typeof left === "number" && typeof right === "number") {
      pass =
        op === Op.UNLESS_LT
          ? left < right
          : op === Op.UNLESS_LE
            ? left <= right
            : op === Op.UNLESS_GT
              ? left > right
              : left >= right;
    } else if (typeof left === "string" && typeof right === "string") {
      pass =
        op === Op.UNLESS_LT
          ? left < right
          : op === Op.UNLESS_LE
            ? left <= right
            : op === Op.UNLESS_GT
              ? left > right
              : left >= right;
    } else this.fail(frame, "can't compare those values");
    if (!pass) frame.ip += jump;
  }

  private readNum(frame: Frame, slot: number): number {
    const value = this.readBox(frame, frame.slots[slot], this.slotName(frame.closure.chunk, slot));
    if (typeof value !== "number") this.fail(frame, "range() expects an integer");
    return value;
  }

  private slotName(chunk: Chunk, slot: number): string {
    const name = chunk.slotNames[slot] ?? "value";
    return name.startsWith("*") ? "value" : name;
  }
}

function opcodeName(op: number): string {
  switch (op) {
    case Op.ADD:
      return "+";
    case Op.SUB:
      return "-";
    case Op.MUL:
      return "*";
    case Op.DIV:
      return "/";
    case Op.MOD:
      return "%";
    case Op.EQ:
      return "==";
    case Op.NE:
      return "!=";
    case Op.LT:
      return "<";
    case Op.LE:
      return "<=";
    case Op.GT:
      return ">";
    case Op.GE:
      return ">=";
    default:
      return "?";
  }
}
