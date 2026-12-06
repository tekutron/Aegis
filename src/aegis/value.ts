import { AegisError } from "./errors.ts";

export type AegisFn = {
  kind: "fn";
  params: string[];
  body: import("./ast.ts").Stmt[];
  env: Env;
  name: string | null;
};

export type NativeFn = {
  kind: "native";
  name: string;
  call: (args: Value[]) => Value;
};

export type Value = number | string | boolean | null | Value[] | AegisFn | NativeFn;

export function isFn(value: Value): value is AegisFn {
  return typeof value === "object" && value !== null && !Array.isArray(value) && value.kind === "fn";
}

export function isNative(value: Value): value is NativeFn {
  return (
    typeof value === "object" && value !== null && !Array.isArray(value) && value.kind === "native"
  );
}

export function typeOf(value: Value): string {
  if (value === null) return "null";
  if (typeof value === "number") return "number";
  if (typeof value === "string") return "text";
  if (typeof value === "boolean") return "bool";
  if (Array.isArray(value)) return "list";
  if (isFn(value) || isNative(value)) return "fn";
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
  return false;
}

/** `quote` wraps text in quotes when the value is nested inside a list. */
export function display(value: Value, quote: boolean): string {
  if (value === null) return "null";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "number") return String(value);
  if (typeof value === "string") return quote ? JSON.stringify(value) : value;
  if (Array.isArray(value)) return `[${value.map((item) => display(item, true)).join(", ")}]`;
  if (isFn(value)) return value.name ? `<fn ${value.name}>` : "<fn>";
  if (isNative(value)) return `<fn ${value.name}>`;
  return "<value>";
}

export function truthy(value: Value): boolean {
  return value !== false && value !== null;
}

export class Env {
  private readonly bindings = new Map<string, Value>();
  sealed = false;
  readonly parent: Env | null;

  constructor(parent: Env | null = null) {
    this.parent = parent;
  }

  define(name: string, value: Value, line: number, col: number): void {
    if (this.bindings.has(name)) {
      throw new AegisError(`'${name}' is already declared in this scope`, line, col);
    }
    this.bindings.set(name, value);
  }

  get(name: string, line: number, col: number): Value {
    if (this.bindings.has(name)) return this.bindings.get(name) as Value;
    if (this.parent) return this.parent.get(name, line, col);
    throw new AegisError(`'${name}' is not defined`, line, col);
  }

  assign(name: string, value: Value, line: number, col: number): void {
    if (this.bindings.has(name)) {
      if (this.sealed) {
        throw new AegisError(`can't reassign builtin '${name}'`, line, col);
      }
      this.bindings.set(name, value);
      return;
    }
    if (this.parent) {
      this.parent.assign(name, value, line, col);
      return;
    }
    throw new AegisError(`'${name}' is not defined — use let`, line, col);
  }
}
