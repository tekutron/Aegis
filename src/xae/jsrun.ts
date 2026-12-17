import { XaeError } from "./errors.ts";
import { emitJs } from "./jsemit.ts";
import { DEFAULT_LIMITS, permitGap, permitsIn, type Limits } from "./limits.ts";
import { parse } from "./parser.ts";
import { rangeSpan, createBuiltins } from "./stdlib.ts";
import { isTensor, readFlat, readTensorIndex, writeTensorIndex } from "./tensor.ts";
import {
  applyBin,
  deepEqual,
  display,
  freshVec,
  isNative,
  isSeal,
  isVec,
  negate,
  negVec,
  typeOf,
  type Seal,
  type Value,
  type Vec,
} from "./value.ts";

export type JsOutcome = {
  ok: boolean;
  lines: string[];
  steps: number;
  error?: unknown;
};

type Span = { start: number; end: number; step: number; count: number; maxAbs: number; exact: boolean };

function num(op: string, left: Value, right: Value, run: (a: number, b: number) => number): Value {
  if (typeof left === "number" && typeof right === "number") {
    const result = run(left, right);
    if (Number.isInteger(left) && Number.isInteger(right) && !Number.isSafeInteger(result)) {
      throw new Error("integer overflow");
    }
    return result;
  }
  return applyBin(op, left, right);
}

function cmp(op: string, left: Value, right: Value): boolean {
  if (typeof left === "number" && typeof right === "number") {
    if (op === "<") return left < right;
    if (op === "<=") return left <= right;
    if (op === ">") return left > right;
    return left >= right;
  }
  if (typeof left === "string" && typeof right === "string") {
    if (op === "<") return left < right;
    if (op === "<=") return left <= right;
    if (op === ">") return left > right;
    return left >= right;
  }
  const value = applyBin(op, left, right);
  return value === true;
}

function at(index: number, length: number): number {
  return index < 0 ? length + index : index;
}

function failIndex(message: string, line: number, col: number): never {
  throw new XaeError(message, line, col);
}

function createRuntime(permits: string[], limits: Limits) {
  const lines: string[] = [];
  const builtins = createBuiltins(new Set(permits), limits);
  let depth = 0;
  const globals = new Map<string, Value>();
  const rt = {
    lines,
    steps: 0,
    line: 1,
    col: 1,
    add: (left: Value, right: Value) => num("+", left, right, (a, b) => a + b),
    sub: (left: Value, right: Value) => num("-", left, right, (a, b) => a - b),
    mul: (left: Value, right: Value) => num("*", left, right, (a, b) => a * b),
    div: (left: Value, right: Value) => applyBin("/", left, right),
    mod: (left: Value, right: Value) => applyBin("%", left, right),
    eq: (left: Value, right: Value) => deepEqual(left, right),
    ne: (left: Value, right: Value) => !deepEqual(left, right),
    lt: (left: Value, right: Value) => cmp("<", left, right),
    le: (left: Value, right: Value) => cmp("<=", left, right),
    gt: (left: Value, right: Value) => cmp(">", left, right),
    ge: (left: Value, right: Value) => cmp(">=", left, right),
    truthy: (value: Value) => value !== false && value !== null,
    neg: (value: Value) => (isVec(value) ? negVec(value) : negate(value)),
    typeOf,
    show: (value: Value) => display(value, false),
    fail(message: string, line: number, col: number): never {
      throw new XaeError(message, line, col);
    },
    say(value: Value, line: number, col: number) {
      if (lines.length >= limits.lines) {
        throw new XaeError("shield stopped the program — too much output", line, col);
      }
      lines.push(display(value, false));
    },
    enter(line: number, col: number) {
      if (depth + 1 > limits.depth) {
        throw new XaeError("shield stopped the program — call stack too deep", line, col);
      }
      depth += 1;
    },
    leave() {
      depth -= 1;
    },
    get(name: string, line: number, col: number): Value {
      if (globals.has(name)) return globals.get(name) as Value;
      const builtin = builtins.get(name);
      if (builtin) return builtin;
      throw new XaeError(`'${name}' is not defined`, line, col);
    },
    set(name: string, value: Value, line: number, col: number) {
      if (globals.has(name)) {
        globals.set(name, value);
        return;
      }
      if (builtins.has(name)) throw new XaeError(`can't reassign builtin '${name}'`, line, col);
      throw new XaeError(`'${name}' is not defined — use let`, line, col);
    },
    fn(fn: (...args: Value[]) => Value, arity: number, name: string | null) {
      const tagged = fn as ((...args: Value[]) => Value) & { $arity?: number; $name?: string };
      tagged.$arity = arity;
      if (name) tagged.$name = name;
      return tagged;
    },
    call(callee: Value, args: Value[], line: number, col: number): Value {
      if (typeof callee === "function") {
        const tagged = callee as ((...args: Value[]) => Value) & { $arity?: number; $name?: string };
        if (tagged.$arity !== undefined && args.length !== tagged.$arity) {
          const label = tagged.$name ?? "function";
          throw new XaeError(`${label}() expects ${tagged.$arity} argument(s), got ${args.length}`, line, col);
        }
        return tagged(...args);
      }
      if (isNative(callee)) return rt.callBuiltin(callee.name, line, col, ...args);
      throw new XaeError("can only call functions", line, col);
    },
    callBuiltin(name: string, line: number, col: number, ...args: Value[]): Value {
      rt.line = line;
      rt.col = col;
      const builtin = builtins.get(name);
      if (!builtin || !isNative(builtin)) throw new XaeError(`'${name}' is not defined`, line, col);
      return builtin.call(args);
    },
    vec(items: Value[], line: number, col: number): Vec {
      const data = new Float64Array(items.length);
      for (let i = 0; i < items.length; i++) {
        if (typeof items[i] !== "number") throw new XaeError("vec expects numbers", line, col);
        data[i] = items[i] as number;
      }
      return freshVec(data);
    },
    seal(pairs: [string, Value][]): Seal {
      return { kind: "seal", fields: new Map(pairs) };
    },
    field(target: Value, name: string, line: number, col: number): Value {
      if (!isSeal(target)) throw new XaeError("'.' expects a seal", line, col);
      if (!target.fields.has(name)) throw new XaeError(`no field '${name}' on this seal`, line, col);
      return target.fields.get(name) as Value;
    },
    setField(target: Value, name: string, value: Value, line: number, col: number) {
      if (!isSeal(target)) throw new XaeError("'.' expects a seal", line, col);
      if (!target.fields.has(name)) {
        throw new XaeError(`can't add '${name}' — the seal is closed`, line, col);
      }
      target.fields.set(name, value);
    },
    index(target: Value, index: Value, line: number, col: number): Value {
      if (typeof index !== "number" || !Number.isInteger(index)) failIndex("index must be an integer", line, col);
      if (isSeal(target)) failIndex("sealed records use .field, not an index", line, col);
      if (isVec(target)) {
        const slot = at(index, target.data.length);
        if (slot < 0 || slot >= target.data.length) failIndex("vector index out of range", line, col);
        return target.data[slot];
      }
      if (isTensor(target)) {
        try {
          return readTensorIndex(target, index);
        } catch (err) {
          failIndex(err instanceof Error ? err.message : "tensor index out of range", line, col);
        }
      }
      if (typeof target === "string") {
        const slot = at(index, target.length);
        if (slot < 0 || slot >= target.length) failIndex("text index out of range", line, col);
        return target[slot] ?? "";
      }
      if (Array.isArray(target)) {
        const slot = at(index, target.length);
        if (slot < 0 || slot >= target.length) failIndex("list index out of range", line, col);
        return target[slot];
      }
      failIndex("only text and lists can be indexed", line, col);
    },
    setIndex(target: Value, index: Value, value: Value, line: number, col: number) {
      if (isVec(target)) {
        if (typeof value !== "number") failIndex("vector slots hold numbers", line, col);
        if (typeof index !== "number" || !Number.isInteger(index)) {
          failIndex("vector index must be an integer", line, col);
        }
        const slot = at(index, target.data.length);
        if (slot < 0 || slot >= target.data.length) failIndex("vector index out of range", line, col);
        target.data[slot] = value;
        return;
      }
      if (isTensor(target)) {
        if (typeof value !== "number") failIndex("tensor slots hold numbers", line, col);
        if (typeof index !== "number" || !Number.isInteger(index)) failIndex("tensor index must be an integer", line, col);
        try {
          writeTensorIndex(target, index, value);
        } catch (err) {
          failIndex(err instanceof Error ? err.message : "tensor index out of range", line, col);
        }
        return;
      }
      if (!Array.isArray(target)) failIndex("only lists can be updated by index", line, col);
      if (typeof index !== "number" || !Number.isInteger(index)) {
        failIndex("list index must be an integer", line, col);
      }
      const slot = at(index, target.length);
      if (slot < 0 || slot >= target.length) failIndex("list index out of range", line, col);
      target[slot] = value;
    },
    bounds(start: Value, end: Value, step: Value, line: number, col: number): Span {
      try {
        if (typeof start !== "number" || !Number.isInteger(start)) throw new Error("range() expects an integer");
        if (typeof end !== "number" || !Number.isInteger(end)) throw new Error("range() expects an integer");
        if (typeof step !== "number" || !Number.isInteger(step)) throw new Error("range() expects an integer");
        const count = rangeSpan(start, end, step, limits.range);
        let maxAbs = Math.max(Math.abs(start), Math.abs(end), Math.abs(step));
        let exact =
          Number.isSafeInteger(start) && Number.isSafeInteger(end) && Number.isSafeInteger(step);
        if (count > 0) {
          const last = start + (count - 1) * step;
          const past = last + step;
          exact = exact && Number.isSafeInteger(last) && Number.isSafeInteger(past);
          maxAbs = Math.max(maxAbs, Math.abs(last), Math.abs(past));
        }
        if (!Number.isFinite(maxAbs)) exact = false;
        return { start, end, step, count, maxAbs, exact };
      } catch (err) {
        if (err instanceof XaeError) throw err;
        const message = err instanceof Error ? err.message : "unknown error";
        throw new XaeError(message, line, col);
      }
    },
    iter(value: Value, line: number, col: number): Value[] {
      if (typeof value === "string") return [...value];
      if (Array.isArray(value)) return value;
      if (isVec(value)) {
        const out: number[] = [];
        for (const item of value.data) out.push(item);
        return out;
      }
      if (isTensor(value)) {
        if (value.shape.length !== 1) {
          throw new XaeError("for expects a list, text, vector, or rank-1 tensor", line, col);
        }
        const out: number[] = [];
        for (let i = 0; i < value.shape[0]; i++) out.push(readFlat(value, i));
        return out;
      }
      throw new XaeError("for expects a list, text, vector, or rank-1 tensor", line, col);
    },
  };
  return rt;
}

export function executeJs(source: string, permits: string[], limits: Limits = DEFAULT_LIMITS): JsOutcome {
  let ast;
  try {
    ast = parse(source);
  } catch (error) {
    return { ok: false, lines: [], steps: 0, error };
  }
  const open = permitsIn(ast);
  for (const name of permits) open.add(name);
  const gap = permitGap(ast, open);
  if (gap) return { ok: false, lines: [], steps: 0, error: new XaeError(gap, 1, 1) };
  const rt = createRuntime([...open], limits);
  let main: () => void;
  try {
    const code = emitJs(ast, limits);
    main = new Function("rt", `"use strict";\n${code}\nreturn __main;\n`)(rt) as () => void;
  } catch (error) {
    return { ok: false, lines: rt.lines, steps: rt.steps, error };
  }
  try {
    main();
    return { ok: true, lines: rt.lines, steps: rt.steps };
  } catch (error) {
    if (error instanceof RangeError) {
      return {
        ok: false,
        lines: rt.lines,
        steps: rt.steps,
        error: new XaeError("shield stopped the program — call stack too deep", rt.line, rt.col),
      };
    }
    if (error instanceof XaeError) return { ok: false, lines: rt.lines, steps: rt.steps, error };
    const message = error instanceof Error ? error.message : "unknown error";
    return { ok: false, lines: rt.lines, steps: rt.steps, error: new XaeError(message, rt.line, rt.col) };
  }
}
