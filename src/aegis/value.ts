import type { Chunk } from "./compile.ts";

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

/** Hidden loop cursor. Programs cannot name one. */
export type Cursor =
  | { kind: "cursor"; mode: "list"; items: Value[]; index: number }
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
  | Cursor;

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
  return false;
}

/** `quote` wraps text in quotes when the value is nested inside a list or seal. */
export function display(value: Value, quote: boolean): string {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return String(value);
  if (typeof value === "string") return quote ? JSON.stringify(value) : value;
  if (Array.isArray(value)) return `[${value.map((item) => display(item, true)).join(", ")}]`;
  if (isSeal(value)) {
    const parts = [...value.fields.entries()].map(([key, item]) => `${key}: ${display(item, true)}`);
    return `seal {${parts.join(", ")}}`;
  }
  if (isFn(value)) return value.name ? `<fn ${value.name}>` : "<fn>";
  if (isNative(value)) return `<fn ${value.name}>`;
  return "<value>";
}

export function truthy(value: Value): boolean {
  return value !== false && value !== null;
}

export function applyBin(op: string, left: Value, right: Value): Value {
  if (op === "+") {
    if (typeof left === "string" || typeof right === "string") {
      return display(left, false) + display(right, false);
    }
    if (typeof left === "number" && typeof right === "number") return addNum(left, right);
    throw new Error("can't add those values");
  }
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
