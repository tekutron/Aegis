import type { Chunk } from "./compile.ts";
import { formatTensor, isTensor, type Tensor } from "./tensor.ts";
import type { Profile } from "./train.ts";
import type { Vocab } from "./tokenizer.ts";
import { isProfile } from "./train.ts";
import { isVocab } from "./tokenizer.ts";

export type Box = { v: Value; live: boolean };

export type Closure = {
  kind: "fn";
  name: string | null;
  arity: number;
  chunk: Chunk;
  upvalues: Box[];
};

export type NativeFn = {
  kind: "native";
  name: string;
  effect: string | null;
  call: (args: Value[]) => Value;
};

export type Seal = {
  kind: "seal";
  fields: Map<string, Value>;
};

export type Vec = {
  kind: "vec";
  data: Float64Array;
};

/** Hidden loop cursor. Programs cannot name one. */
export type Cursor =
  | { kind: "cursor"; mode: "list"; items: Value[]; index: number }
  | { kind: "cursor"; mode: "vec"; data: Float64Array; index: number }
  | { kind: "cursor"; mode: "range"; cur: number; end: number; step: number };

export type Value =
  | number
  | string
  | boolean
  | null
  | Value[]
  | Closure
  | NativeFn
  | Seal
  | Vec
  | Cursor
  | Vocab
  | Profile
  | Tensor;

export function isFn(value: Value): value is Closure {
  return typeof value === "object" && value !== null && !Array.isArray(value) && value.kind === "fn";
}

export function isNative(value: Value): value is NativeFn {
  return (
    typeof value === "object" && value !== null && !Array.isArray(value) && value.kind === "native"
  );
}

export function isSeal(value: Value): value is Seal {
  return typeof value === "object" && value !== null && !Array.isArray(value) && value.kind === "seal";
}

export function isVec(value: Value): value is Vec {
  return typeof value === "object" && value !== null && !Array.isArray(value) && value.kind === "vec";
}

export function freshVec(data: ArrayLike<number>): Vec {
  return { kind: "vec", data: Float64Array.from(data) };
}

export function isCursor(value: Value): value is Cursor {
  return (
    typeof value === "object" && value !== null && !Array.isArray(value) && value.kind === "cursor"
  );
}

export function typeOf(value: Value): string {
  if (value === null) return "null";
  if (typeof value === "number") return "number";
  if (typeof value === "string") return "text";
  if (typeof value === "boolean") return "bool";
  if (Array.isArray(value)) return "list";
  if (isFn(value) || isNative(value)) return "fn";
  if (isSeal(value)) return "seal";
  if (isVec(value)) return "vec";
  if (isTensor(value)) return "tensor";
  if (isVocab(value)) return "vocab";
  if (isProfile(value)) return "profile";
  return "null";
}

export function deepEqual(a: Value, b: Value): boolean {
  if (Object.is(a, b)) return true;
  if (Array.isArray(a) && Array.isArray(b)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      if (!deepEqual(a[i], b[i])) return false;
    }
    return true;
  }
  if (isSeal(a) && isSeal(b)) {
    if (a.fields.size !== b.fields.size) return false;
    for (const [key, value] of a.fields) {
      if (!b.fields.has(key) || !deepEqual(value, b.fields.get(key) as Value)) return false;
    }
    return true;
  }
  if (isVec(a) && isVec(b)) {
    if (a.data.length !== b.data.length) return false;
    for (let i = 0; i < a.data.length; i++) {
      if (!Object.is(a.data[i], b.data[i])) return false;
    }
    return true;
  }
  if (isTensor(a) && isTensor(b)) {
    if (a.dtype !== b.dtype || a.shape.length !== b.shape.length) return false;
    for (let i = 0; i < a.shape.length; i++) if (a.shape[i] !== b.shape[i]) return false;
    if (a.storage.length !== b.storage.length) return false;
    for (let i = 0; i < a.storage.length; i++) if (a.storage[i] !== b.storage[i]) return false;
    return true;
  }
  return false;
}

/** `quote` wraps text in quotes when the value is nested inside a list or seal. */
export function display(value: Value, quote: boolean): string {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return formatNum(value);
  if (typeof value === "string") return quote ? JSON.stringify(value) : value;
  if (Array.isArray(value)) return `[${value.map((item) => display(item, true)).join(", ")}]`;
  if (isVec(value)) {
    const parts: string[] = [];
    for (const n of value.data) parts.push(formatNum(n));
    return `vec [${parts.join(", ")}]`;
  }
  if (isTensor(value)) return formatTensor(value);
  if (isSeal(value)) {
    const parts = [...value.fields.entries()].map(([key, item]) => `${key}: ${display(item, true)}`);
    return `seal {${parts.join(", ")}}`;
  }
  if (isFn(value)) return value.name ? `<fn ${value.name}>` : "<fn>";
  if (isNative(value)) return `<fn ${value.name}>`;
  if (isVocab(value)) return `vocab ${value.tokens.length}`;
  if (isProfile(value)) return `profile ${value.vocab}x${value.dim}`;
  return "<value>";
}

export function formatNum(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  if (Object.is(n, -0)) return "0";
  return String(Number(n.toPrecision(12)));
}

export function truthy(value: Value): boolean {
  return value !== false && value !== null;
}

export function applyBin(op: string, left: Value, right: Value): Value {
  if (op === "+") {
    if (isVec(left) || isVec(right)) return vecAlgebra("+", left, right);
    if (typeof left === "string" || typeof right === "string") {
      return display(left, false) + display(right, false);
    }
    if (typeof left === "number" && typeof right === "number") return addNum(left, right);
    throw new Error("can't add those values");
  }
  if (op === "-") {
    if (isVec(left) || isVec(right)) return vecAlgebra("-", left, right);
  }
  if (op === "*") {
    if (isVec(left) || isVec(right)) return vecAlgebra("*", left, right);
  }
  if (op === "/" && isVec(left)) return vecAlgebra("/", left, right);
  if (op === "==") return deepEqual(left, right);
  if (op === "!=") return !deepEqual(left, right);

  if (typeof left === "number" && typeof right === "number") {
    if (op === "-") return subNum(left, right);
    if (op === "*") return mulNum(left, right);
    if (op === "/") {
      if (right === 0) throw new Error("division by zero");
      return left / right;
    }
    if (op === "%") {
      if (right === 0) throw new Error("modulo by zero");
      return left % right;
    }
    if (op === "<") return left < right;
    if (op === "<=") return left <= right;
    if (op === ">") return left > right;
    if (op === ">=") return left >= right;
  }

  if (typeof left === "string" && typeof right === "string") {
    if (op === "<") return left < right;
    if (op === "<=") return left <= right;
    if (op === ">") return left > right;
    if (op === ">=") return left >= right;
  }

  if (op === "-" || op === "*" || op === "/" || op === "%") {
    throw new Error(`'${op}' expects numbers`);
  }
  throw new Error("can't compare those values");
}

export function negVec(value: Vec): Vec {
  const data = new Float64Array(value.data.length);
  for (let i = 0; i < data.length; i++) data[i] = -value.data[i];
  return { kind: "vec", data };
}

function vecAlgebra(op: "+" | "-" | "*" | "/", left: Value, right: Value): Vec {
  if (isVec(left) && isVec(right)) {
    if (op === "/") throw new Error("divide a vector by a number");
    if (left.data.length !== right.data.length) throw new Error("vector lengths differ");
    const data = new Float64Array(left.data.length);
    for (let i = 0; i < data.length; i++) {
      const a = left.data[i];
      const b = right.data[i];
      data[i] = op === "+" ? a + b : op === "-" ? a - b : a * b;
    }
    return { kind: "vec", data };
  }
  if (isVec(left) && typeof right === "number") {
    if (op === "/" && right === 0) throw new Error("division by zero");
    const data = new Float64Array(left.data.length);
    for (let i = 0; i < data.length; i++) {
      const a = left.data[i];
      data[i] = op === "+" ? a + right : op === "-" ? a - right : op === "*" ? a * right : a / right;
    }
    return { kind: "vec", data };
  }
  if (typeof left === "number" && isVec(right) && op !== "/") {
    const data = new Float64Array(right.data.length);
    for (let i = 0; i < data.length; i++) {
      const b = right.data[i];
      data[i] = op === "+" ? left + b : op === "-" ? left - b : left * b;
    }
    return { kind: "vec", data };
  }
  throw new Error(op === "+" ? "can't add those values" : `'${op}' expects numbers`);
}

function addNum(left: number, right: number): number {
  const result = left + right;
  if (Number.isInteger(left) && Number.isInteger(right) && !Number.isSafeInteger(result)) {
    throw new Error("integer overflow");
  }
  return result;
}

function subNum(left: number, right: number): number {
  const result = left - right;
  if (Number.isInteger(left) && Number.isInteger(right) && !Number.isSafeInteger(result)) {
    throw new Error("integer overflow");
  }
  return result;
}

function mulNum(left: number, right: number): number {
  const result = left * right;
  if (Number.isInteger(left) && Number.isInteger(right) && !Number.isSafeInteger(result)) {
    throw new Error("integer overflow");
  }
  return result;
}

export function negate(value: Value): number {
  if (typeof value !== "number") throw new Error("unary minus expects a number");
  const result = -value;
  if (Number.isInteger(value) && !Number.isSafeInteger(result)) throw new Error("integer overflow");
  return result;
}
