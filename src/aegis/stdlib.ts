import { Env, type Value, deepEqual, display, typeOf } from "./value.ts";

const RANGE_CAP = 100_000;

function expectArity(name: string, args: Value[], min: number, max = min) {
  if (args.length < min || args.length > max) {
    const span = min === max ? String(min) : `${min} to ${max}`;
    throw new Error(`${name}() expects ${span} argument(s)`);
  }
}

function expectNumber(value: Value, name: string): number {
  if (typeof value !== "number") throw new Error(`${name} expects a number`);
  return value;
}

function expectInt(value: Value, name: string): number {
  const n = expectNumber(value, name);
  if (!Number.isInteger(n)) throw new Error(`${name} expects an integer`);
  return n;
}

function expectText(value: Value, name: string): string {
  if (typeof value !== "string") throw new Error(`${name} expects text`);
  return value;
}

function expectList(value: Value, name: string): Value[] {
  if (!Array.isArray(value)) throw new Error(`${name} expects a list`);
  return value;
}

function numbersFrom(name: string, args: Value[]): number[] {
  if (args.length === 1 && Array.isArray(args[0])) {
    return args[0].map((item, i) => expectNumber(item, `${name}() item ${i + 1}`));
  }
  if (args.length === 0) throw new Error(`${name}() expects a number or a list`);
  return args.map((item) => expectNumber(item, name));
}

function indexAt(length: number, index: number): number {
  return index < 0 ? length + index : index;
}

export function installStdlib(env: Env) {
  const def = (name: string, call: (args: Value[]) => Value) => {
    env.define(name, { kind: "native", name, call }, 1, 1);
  };

  def("len", (args) => {
    expectArity("len", args, 1);
    const value = args[0];
    if (typeof value === "string" || Array.isArray(value)) return value.length;
    throw new Error("len() expects text or a list");
  });

  def("str", (args) => {
    expectArity("str", args, 1);
    return display(args[0], false);
  });

  def("num", (args) => {
    expectArity("num", args, 1);
    const value = args[0];
    if (typeof value === "number") return value;
    if (typeof value === "string") {
      const n = Number(value.trim());
      if (value.trim() === "" || Number.isNaN(n)) throw new Error("num() could not read a number");
      return n;
    }
    throw new Error("num() expects text or a number");
  });

  def("type", (args) => {
    expectArity("type", args, 1);
    return typeOf(args[0]);
  });

  def("abs", (args) => {
    expectArity("abs", args, 1);
    return Math.abs(expectNumber(args[0], "abs()"));
  });

  def("floor", (args) => {
    expectArity("floor", args, 1);
    return Math.floor(expectNumber(args[0], "floor()"));
  });

  def("min", (args) => {
    const nums = numbersFrom("min", args);
    if (nums.length === 0) throw new Error("min() expects a number");
    return Math.min(...nums);
  });

  def("max", (args) => {
    const nums = numbersFrom("max", args);
    if (nums.length === 0) throw new Error("max() expects a number");
    return Math.max(...nums);
  });

  def("sum", (args) => {
    expectArity("sum", args, 1);
    const list = expectList(args[0], "sum()");
    let total = 0;
    for (const item of list) total += expectNumber(item, "sum()");
    return total;
  });

  def("range", (args) => {
    expectArity("range", args, 1, 3);
    let start = 0;
    let end: number;
    let step = 1;
    if (args.length === 1) {
      end = expectInt(args[0], "range()");
    } else if (args.length === 2) {
      start = expectInt(args[0], "range()");
      end = expectInt(args[1], "range()");
    } else {
      start = expectInt(args[0], "range()");
      end = expectInt(args[1], "range()");
      step = expectInt(args[2], "range()");
    }
    if (step === 0) throw new Error("range() step cannot be 0");
    const out: number[] = [];
    if (step > 0) {
      for (let n = start; n < end; n += step) {
        out.push(n);
        if (out.length > RANGE_CAP) throw new Error("range() is too large");
      }
    } else {
      for (let n = start; n > end; n += step) {
        out.push(n);
        if (out.length > RANGE_CAP) throw new Error("range() is too large");
      }
    }
    return out;
  });

  def("push", (args) => {
    expectArity("push", args, 2);
    const list = expectList(args[0], "push()");
    list.push(args[1]);
    return list;
  });

  def("pop", (args) => {
    expectArity("pop", args, 1);
    const list = expectList(args[0], "pop()");
    if (list.length === 0) throw new Error("pop() on an empty list");
    return list.pop() ?? null;
  });

  def("slice", (args) => {
    expectArity("slice", args, 2, 3);
    const list = expectList(args[0], "slice()");
    const start = indexAt(list.length, expectInt(args[1], "slice()"));
    const end = args.length === 3 ? indexAt(list.length, expectInt(args[2], "slice()")) : list.length;
    return list.slice(start, end);
  });

  def("reverse", (args) => {
    expectArity("reverse", args, 1);
    return [...expectList(args[0], "reverse()")].reverse();
  });

  def("join", (args) => {
    expectArity("join", args, 1, 2);
    const list = expectList(args[0], "join()");
    const sep = args.length === 2 ? expectText(args[1], "join()") : "";
    return list.map((item) => display(item, false)).join(sep);
  });

  def("split", (args) => {
    expectArity("split", args, 2);
    const text = expectText(args[0], "split()");
    const sep = expectText(args[1], "split()");
    if (sep === "") return [...text];
    return text.split(sep);
  });

  def("upper", (args) => {
    expectArity("upper", args, 1);
    return expectText(args[0], "upper()").toUpperCase();
  });

  def("lower", (args) => {
    expectArity("lower", args, 1);
    return expectText(args[0], "lower()").toLowerCase();
  });

  def("contains", (args) => {
    expectArity("contains", args, 2);
    const hay = args[0];
    if (typeof hay === "string") {
      return hay.includes(expectText(args[1], "contains()"));
    }
    if (Array.isArray(hay)) return hay.some((item) => deepEqual(item, args[1]));
    throw new Error("contains() expects text or a list");
  });
}
