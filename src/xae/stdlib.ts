import { decodeBundle, decodeCheckpoint, encodeBundle, encodeCheckpoint } from "./checkpoint.ts";
import { readBytes, readText, writeBytes, writeText } from "./files.ts";
import { callForeign } from "./foreign.ts";
import { installKernels } from "./kernel.ts";
import { DEFAULT_LIMITS, type Limits } from "./limits.ts";
import {
  isDType,
  isTensor,
  makeTensor,
  tensorAt,
  tensorPut,
  zerosTensor,
  type DType,
} from "./tensor.ts";
import { isProfile, modelFrom, step } from "./train.ts";
import { decode, encode, isVocab, trainVocab } from "./tokenizer.ts";
import { type Value, deepEqual, display, isVec, typeOf } from "./value.ts";

export const RANGE_CAP = 100_000;

export function rangeSpan(start: number, end: number, step: number, cap = RANGE_CAP) {
  if (!Number.isInteger(start) || !Number.isInteger(end) || !Number.isInteger(step)) {
    throw new Error("range() expects an integer");
  }
  if (step === 0) throw new Error("range() step cannot be 0");
  let count = 0;
  if (step > 0) {
    if (end > start) count = Math.ceil((end - start) / step);
  } else if (start > end) {
    count = Math.ceil((start - end) / -step);
  }
  if (!Number.isFinite(count) || count > cap) throw new Error("range() is too large");
  return count;
}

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
  if (args.length === 1 && isVec(args[0])) return Array.from(args[0].data);
  if (args.length === 1 && Array.isArray(args[0])) {
    return args[0].map((item, i) => expectNumber(item, `${name}() item ${i + 1}`));
  }
  if (args.length === 0) throw new Error(`${name}() expects a number or a list`);
  return args.map((item) => expectNumber(item, name));
}

function indexAt(length: number, index: number): number {
  return index < 0 ? length + index : index;
}

export function createBuiltins(permits: Set<string>, limits: Limits = DEFAULT_LIMITS): Map<string, Value> {
  const builtins = new Map<string, Value>();

  const def = (name: string, effect: string | null, call: (args: Value[]) => Value) => {
    builtins.set(name, {
      kind: "native",
      name,
      effect,
      call: (args) => {
        if (effect && !permits.has(effect)) {
          throw new Error(`${name}() is sealed — add 'permit ${effect}'`);
        }
        return call(args);
      },
    });
  };

  def("mem", "memory", (args) => {
    expectArity("mem", args, 1);
    const n = expectNumber(args[0], "mem()");
    if (!(n > 0)) throw new Error("out of memory");
    return 1;
  });
  def("syscall", "syscall", (args) => {
    expectArity("syscall", args, 1);
    expectNumber(args[0], "syscall()");
    return 1;
  });
  def("libcall", "libsystem", (args) => {
    expectArity("libcall", args, 1);
    expectNumber(args[0], "libcall()");
    return 1;
  });
  def("simd", "simd", (args) => {
    expectArity("simd", args, 2);
    return expectNumber(args[0], "simd()") + expectNumber(args[1], "simd()");
  });
  def("gpu", "metal", (args) => {
    expectArity("gpu", args, 1);
    expectNumber(args[0], "gpu()");
    return 0;
  });
  def("devmap", "device", (args) => {
    expectArity("devmap", args, 1);
    expectNumber(args[0], "devmap()");
    return 1;
  });
  def("layer", "layer", (args) => {
    expectArity("layer", args, 1);
    const n = expectNumber(args[0], "layer()");
    if (n < 0 || n > 6) return -1;
    return n;
  });

  def("len", null, (args) => {
    expectArity("len", args, 1);
    const value = args[0];
    if (typeof value === "string" || Array.isArray(value)) return value.length;
    if (isVec(value)) return value.data.length;
    if (isTensor(value)) return value.storage.length;
    throw new Error("len() expects text, a list, a vector, or a tensor");
  });

  def("str", null, (args) => {
    expectArity("str", args, 1);
    return display(args[0], false);
  });

  def("num", null, (args) => {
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

  def("type", null, (args) => {
    expectArity("type", args, 1);
    return typeOf(args[0]);
  });

  def("exp", null, (args) => {
    expectArity("exp", args, 1);
    return Math.exp(expectNumber(args[0], "exp()"));
  });

  def("log", null, (args) => {
    expectArity("log", args, 1);
    return Math.log(expectNumber(args[0], "log()"));
  });

  def("sqrt", null, (args) => {
    expectArity("sqrt", args, 1);
    return Math.sqrt(expectNumber(args[0], "sqrt()"));
  });

  def("tanh", null, (args) => {
    expectArity("tanh", args, 1);
    return Math.tanh(expectNumber(args[0], "tanh()"));
  });

  def("abs", null, (args) => {
    expectArity("abs", args, 1);
    return Math.abs(expectNumber(args[0], "abs()"));
  });

  def("floor", null, (args) => {
    expectArity("floor", args, 1);
    return Math.floor(expectNumber(args[0], "floor()"));
  });

  def("min", null, (args) => {
    const nums = numbersFrom("min", args);
    if (nums.length === 0) throw new Error("min() expects a number");
    return Math.min(...nums);
  });

  def("max", null, (args) => {
    const nums = numbersFrom("max", args);
    if (nums.length === 0) throw new Error("max() expects a number");
    return Math.max(...nums);
  });

  def("sum", null, (args) => {
    expectArity("sum", args, 1);
    if (isVec(args[0])) {
      let total = 0;
      for (const n of args[0].data) total += n;
      return total;
    }
    const list = expectList(args[0], "sum()");
    let total = 0;
    for (const item of list) total += expectNumber(item, "sum()");
    return total;
  });

  def("range", null, (args) => {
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
    rangeSpan(start, end, step, limits.range);
    const out: number[] = [];
    if (step > 0) {
      for (let n = start; n < end; n += step) out.push(n);
    } else {
      for (let n = start; n > end; n += step) out.push(n);
    }
    return out;
  });

  def("push", null, (args) => {
    expectArity("push", args, 2);
    const list = expectList(args[0], "push()");
    list.push(args[1]);
    return list;
  });

  def("pop", null, (args) => {
    expectArity("pop", args, 1);
    const list = expectList(args[0], "pop()");
    if (list.length === 0) throw new Error("pop() on an empty list");
    return list.pop() ?? null;
  });

  def("slice", null, (args) => {
    expectArity("slice", args, 2, 3);
    const list = expectList(args[0], "slice()");
    const start = indexAt(list.length, expectInt(args[1], "slice()"));
    const end = args.length === 3 ? indexAt(list.length, expectInt(args[2], "slice()")) : list.length;
    return list.slice(start, end);
  });

  def("reverse", null, (args) => {
    expectArity("reverse", args, 1);
    return [...expectList(args[0], "reverse()")].reverse();
  });

  def("join", null, (args) => {
    expectArity("join", args, 1, 2);
    const list = expectList(args[0], "join()");
    const sep = args.length === 2 ? expectText(args[1], "join()") : "";
    return list.map((item) => display(item, false)).join(sep);
  });

  def("split", null, (args) => {
    expectArity("split", args, 2);
    const text = expectText(args[0], "split()");
    const sep = expectText(args[1], "split()");
    if (sep === "") return [...text];
    return text.split(sep);
  });

  def("upper", null, (args) => {
    expectArity("upper", args, 1);
    return expectText(args[0], "upper()").toUpperCase();
  });

  def("lower", null, (args) => {
    expectArity("lower", args, 1);
    return expectText(args[0], "lower()").toLowerCase();
  });

  def("contains", null, (args) => {
    expectArity("contains", args, 2);
    const hay = args[0];
    if (typeof hay === "string") {
      return hay.includes(expectText(args[1], "contains()"));
    }
    if (Array.isArray(hay)) return hay.some((item) => deepEqual(item, args[1]));
    throw new Error("contains() expects text or a list");
  });

  def("chr", null, (args) => {
    expectArity("chr", args, 1);
    const n = expectInt(args[0], "chr()");
    if (n < 0 || n > 255) throw new Error("chr() expects a byte");
    return String.fromCharCode(n);
  });

  def("bytes", null, (args) => {
    expectArity("bytes", args, 1);
    const text = expectText(args[0], "bytes()");
    const out: number[] = [];
    for (let i = 0; i < text.length; i++) out.push(text.charCodeAt(i));
    return out;
  });

  def("ints", null, (args) => {
    expectArity("ints", args, 1);
    const n = expectInt(args[0], "ints()");
    if (n < 0 || n > 8_388_608) throw new Error("ints() is over the element cap");
    return Array.from({ length: n }, () => 0);
  });

  def("hash", null, (args) => {
    expectArity("hash", args, 1);
    const text = expectText(args[0], "hash()");
    let hash = 0x811c9dc5;
    for (let i = 0; i < text.length; i++) {
      hash ^= text.charCodeAt(i);
      hash = Math.imul(hash, 0x01000193);
    }
    return hash >>> 0;
  });

  def("clock", "clock", (args) => {
    expectArity("clock", args, 0);
    return Date.now();
  });

  def("roll", "entropy", (args) => {
    expectArity("roll", args, 1);
    const bound = expectInt(args[0], "roll()");
    if (bound <= 0) throw new Error("roll() bound must be positive");
    return Math.floor(Math.random() * bound);
  });

  def("trainVocab", null, (args) => {
    expectArity("trainVocab", args, 2);
    return trainVocab(expectText(args[0], "trainVocab()"), expectInt(args[1], "trainVocab()"), limits.merges);
  });

  def("encode", null, (args) => {
    expectArity("encode", args, 2);
    if (!isVocab(args[0])) throw new Error("encode() expects a vocab");
    return encode(args[0], expectText(args[1], "encode()"));
  });

  def("decode", null, (args) => {
    expectArity("decode", args, 2);
    if (!isVocab(args[0])) throw new Error("decode() expects a vocab");
    if (!Array.isArray(args[1])) throw new Error("decode() expects a list of token ids");
    const ids: number[] = [];
    for (const item of args[1]) {
      if (typeof item !== "number" || !Number.isInteger(item)) throw new Error("decode() expects integer token ids");
      ids.push(item);
    }
    return decode(args[0], ids);
  });

  def("initModel", null, (args) => {
    expectArity("initModel", args, 2);
    const dim = expectInt(args[1], "initModel()");
    if (isVocab(args[0])) return modelFrom(args[0], dim, limits.dim);
    if (typeof args[0] === "number") return modelFrom(expectInt(args[0], "initModel()"), dim, limits.dim);
    throw new Error("initModel() expects a vocab or a size");
  });

  def("step", null, (args) => {
    if (args.length < 2 || args.length > 3) throw new Error("step() expects 2 to 3 argument(s)");
    if (!isProfile(args[0])) throw new Error("step() expects a profile");
    if (!Array.isArray(args[1])) throw new Error("step() expects a list of token ids");
    const ids: number[] = [];
    for (const item of args[1]) {
      if (typeof item !== "number" || !Number.isInteger(item)) throw new Error("step() expects integer token ids");
      ids.push(item);
    }
    const lr = args.length === 3 ? expectNumber(args[2], "step()") : 0.2;
    return step(args[0], ids, lr);
  });

  def("tensor", null, (args) => {
    if (args.length < 2 || args.length > 3) throw new Error("tensor() expects 2 to 3 argument(s)");
    const shape = shapeOf(args[0]);
    const data = flatNumbers(args[1], "tensor()");
    const dtype = args.length === 3 ? dtypeOf(args[2]) : "f64";
    return makeTensor(dtype, shape, data);
  });

  def("zeros", null, (args) => {
    if (args.length < 1 || args.length > 2) throw new Error("zeros() expects 1 to 2 argument(s)");
    const dtype = args.length === 2 ? dtypeOf(args[1]) : "f64";
    return zerosTensor(dtype, shapeOf(args[0]));
  });

  def("shape", null, (args) => {
    expectArity("shape", args, 1);
    if (!isTensor(args[0])) throw new Error("shape() expects a tensor");
    return [...args[0].shape];
  });

  def("dtype", null, (args) => {
    expectArity("dtype", args, 1);
    if (!isTensor(args[0])) throw new Error("dtype() expects a tensor");
    return args[0].dtype;
  });

  def("rank", null, (args) => {
    expectArity("rank", args, 1);
    if (!isTensor(args[0])) throw new Error("rank() expects a tensor");
    return args[0].shape.length;
  });

  def("at", null, (args) => {
    if (args.length < 2) throw new Error("at() expects a tensor and indexes");
    if (!isTensor(args[0])) throw new Error("at() expects a tensor");
    const indexes = args.slice(1).map((item, i) => expectInt(item, `at() index ${i + 1}`));
    return tensorAt(args[0], indexes);
  });

  def("put", null, (args) => {
    if (args.length < 3) throw new Error("put() expects a tensor, a number, and indexes");
    if (!isTensor(args[0])) throw new Error("put() expects a tensor");
    const value = expectNumber(args[1], "put()");
    const indexes = args.slice(2).map((item, i) => expectInt(item, `put() index ${i + 1}`));
    tensorPut(args[0], indexes, value);
    return args[0];
  });

  def("readFile", "files", (args) => {
    expectArity("readFile", args, 1);
    return readText(expectText(args[0], "readFile()"));
  });

  def("writeFile", "files", (args) => {
    expectArity("writeFile", args, 2);
    writeText(expectText(args[0], "writeFile()"), expectText(args[1], "writeFile()"));
    return null;
  });

  def("saveModel", "files", (args) => {
    expectArity("saveModel", args, 2);
    if (!isProfile(args[0])) throw new Error("saveModel() expects a profile");
    writeBytes(expectText(args[1], "saveModel()"), encodeCheckpoint(args[0]));
    return null;
  });

  def("loadModel", "files", (args) => {
    expectArity("loadModel", args, 1);
    return decodeCheckpoint(readBytes(expectText(args[0], "loadModel()")), limits);
  });

  def("saveTensor", "files", (args) => {
    expectArity("saveTensor", args, 2);
    if (!isTensor(args[0])) throw new Error("saveTensor() expects a tensor");
    writeBytes(expectText(args[1], "saveTensor()"), encodeBundle([{ name: "w", tensor: args[0] }]));
    return null;
  });

  def("loadTensor", "files", (args) => {
    expectArity("loadTensor", args, 1);
    const entries = decodeBundle(readBytes(expectText(args[0], "loadTensor()")));
    if (entries.length !== 1) throw new Error("loadTensor() expects one tensor");
    return entries[0].tensor;
  });

  def("foreign", "foreign", (args) => {
    if (args.length < 1) throw new Error("foreign() expects a name");
    const name = expectText(args[0], "foreign()");
    return callForeign(name, args.slice(1));
  });

  installKernels((name, call) => def(name, null, call));

  return builtins;
}

function shapeOf(value: Value): number[] {
  if (!Array.isArray(value) || value.length < 1 || value.length > 4) {
    throw new Error("tensor shape must be a list of 1 to 4 integers");
  }
  return value.map((item, i) => {
    if (typeof item !== "number" || !Number.isInteger(item) || item < 1) {
      throw new Error(`tensor shape item ${i + 1} must be a positive integer`);
    }
    return item;
  });
}

function flatNumbers(value: Value, name: string): number[] {
  if (isVec(value)) return Array.from(value.data);
  if (!Array.isArray(value)) throw new Error(`${name} expects a list of numbers`);
  return value.map((item, i) => {
    if (typeof item !== "number") throw new Error(`${name} item ${i + 1} must be a number`);
    return item;
  });
}

function dtypeOf(value: Value): DType {
  if (typeof value !== "string" || !isDType(value)) throw new Error("dtype must be f64, f32, f16, or bf16");
  return value;
}
