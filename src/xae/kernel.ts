import {
  coreAttentionPacked,
  coreDot,
  coreGelu,
  coreGemmPacked,
  coreRmsnorm,
  coreSilu,
  coreSoftmax,
} from "./core.ts";
import { cpuGemmF32 } from "./machine.ts";
import { gelu1 } from "./numeric.ts";
import {
  isTensor,
  makeTensor,
  tensorToF32,
  tensorToF64,
  type DType,
  type Tensor,
} from "./tensor.ts";
import { freshVec, isVec, type Value, type Vec } from "./value.ts";

function expectVec(value: Value, name: string): Vec {
  if (!isVec(value)) throw new Error(`${name} expects a vector`);
  return value;
}

function expectNumber(value: Value, name: string): number {
  if (typeof value !== "number") throw new Error(`${name} expects a number`);
  return value;
}

function same(a: Vec, b: Vec, name: string) {
  if (a.data.length !== b.data.length) throw new Error(`${name} vectors differ in length`);
}

function rowsOf(value: Value, name: string): Vec[] {
  if (!Array.isArray(value) || value.length === 0 || !value.every(isVec)) {
    throw new Error(`${name} expects a matrix of vectors`);
  }
  return value;
}

function packRows(rows: Vec[]): Float64Array {
  const width = rows[0].data.length;
  const out = new Float64Array(rows.length * width);
  for (let i = 0; i < rows.length; i++) {
    if (rows[i].data.length !== width) throw new Error("rows differ in length");
    out.set(rows[i].data, i * width);
  }
  return out;
}

function unpackRows(flat: Float64Array, cols: number): Vec[] {
  const out: Vec[] = [];
  for (let i = 0; i < flat.length; i += cols) out.push(freshVec(flat.subarray(i, i + cols)));
  return out;
}

function promoted(left: DType, right: DType): DType {
  return left === "f64" && right === "f64" ? "f64" : "f32";
}

function alongLast(tensor: Tensor, fn: (row: Float64Array) => Float64Array): Tensor {
  const last = tensor.shape[tensor.shape.length - 1];
  const flat = tensorToF64(tensor);
  const out = new Float64Array(flat.length);
  const rows = flat.length / last;
  for (let r = 0; r < rows; r++) out.set(fn(flat.subarray(r * last, (r + 1) * last)), r * last);
  const dtype: DType = tensor.dtype === "f64" ? "f64" : "f32";
  return makeTensor(dtype, tensor.shape, out);
}

export function installKernels(def: (name: string, call: (args: Value[]) => Value) => void) {
  def("dot", (args) => {
    if (args.length !== 2) throw new Error("dot() expects 2 argument(s)");
    const left = expectVec(args[0], "dot()");
    const right = expectVec(args[1], "dot()");
    same(left, right, "dot()");
    return coreDot(left.data, right.data);
  });

  def("norm", (args) => {
    if (args.length !== 1) throw new Error("norm() expects 1 argument(s)");
    const vec = expectVec(args[0], "norm()");
    let sum = 0;
    for (const n of vec.data) sum += n * n;
    return Math.sqrt(sum);
  });

  def("dist", (args) => {
    if (args.length !== 2) throw new Error("dist() expects 2 argument(s)");
    const left = expectVec(args[0], "dist()");
    const right = expectVec(args[1], "dist()");
    same(left, right, "dist()");
    let sum = 0;
    for (let i = 0; i < left.data.length; i++) {
      const d = left.data[i] - right.data[i];
      sum += d * d;
    }
    return Math.sqrt(sum);
  });

  def("lerp", (args) => {
    if (args.length !== 3) throw new Error("lerp() expects 3 argument(s)");
    const t = expectNumber(args[2], "lerp()");
    if (typeof args[0] === "number" && typeof args[1] === "number") {
      return args[0] + (args[1] - args[0]) * t;
    }
    const left = expectVec(args[0], "lerp()");
    const right = expectVec(args[1], "lerp()");
    same(left, right, "lerp()");
    const data = new Float64Array(left.data.length);
    for (let i = 0; i < data.length; i++) data[i] = left.data[i] + (right.data[i] - left.data[i]) * t;
    return freshVec(data);
  });

  def("clamp", (args) => {
    if (args.length !== 3) throw new Error("clamp() expects 3 argument(s)");
    const lo = expectNumber(args[1], "clamp()");
    const hi = expectNumber(args[2], "clamp()");
    if (lo > hi) throw new Error("clamp() low is above high");
    if (typeof args[0] === "number") return Math.min(hi, Math.max(lo, args[0]));
    const vec = expectVec(args[0], "clamp()");
    const data = new Float64Array(vec.data.length);
    for (let i = 0; i < data.length; i++) data[i] = Math.min(hi, Math.max(lo, vec.data[i]));
    return freshVec(data);
  });

  def("remap", (args) => {
    if (args.length !== 5) throw new Error("remap() expects 5 argument(s)");
    const x = expectNumber(args[0], "remap()");
    const in0 = expectNumber(args[1], "remap()");
    const in1 = expectNumber(args[2], "remap()");
    const out0 = expectNumber(args[3], "remap()");
    const out1 = expectNumber(args[4], "remap()");
    if (in0 === in1) throw new Error("remap() input range is empty");
    return out0 + ((x - in0) / (in1 - in0)) * (out1 - out0);
  });

  def("relu", (args) => {
    if (args.length !== 1) throw new Error("relu() expects 1 argument(s)");
    if (typeof args[0] === "number") return args[0] < 0 ? 0 : args[0];
    const vec = expectVec(args[0], "relu()");
    const data = new Float64Array(vec.data.length);
    for (let i = 0; i < data.length; i++) data[i] = vec.data[i] < 0 ? 0 : vec.data[i];
    return freshVec(data);
  });

  def("softmax", (args) => {
    if (args.length !== 1) throw new Error("softmax() expects 1 argument(s)");
    if (isTensor(args[0])) {
      if (args[0].shape[args[0].shape.length - 1] === 0) throw new Error("softmax() expects a non-empty vector");
      return alongLast(args[0], (row) => coreSoftmax(row));
    }
    const vec = expectVec(args[0], "softmax()");
    if (vec.data.length === 0) throw new Error("softmax() expects a non-empty vector");
    return freshVec(coreSoftmax(vec.data));
  });

  def("matmul", (args) => {
    if (args.length !== 2) throw new Error("matmul() expects 2 argument(s)");
    if (isTensor(args[0]) || isTensor(args[1])) {
      if (!isTensor(args[0]) || !isTensor(args[1])) throw new Error("matmul() tensor sides differ");
      if (args[0].shape.length !== 2 || args[1].shape.length !== 2) throw new Error("matmul() expects rank-2 tensors");
      if (args[0].shape[1] !== args[1].shape[0]) throw new Error("matmul() inner dimensions differ");
      const rows = args[0].shape[0];
      const inner = args[0].shape[1];
      const cols = args[1].shape[1];
      const dtype = promoted(args[0].dtype, args[1].dtype);
      if (dtype === "f64") {
        return makeTensor("f64", [rows, cols], coreGemmPacked(tensorToF64(args[0]), tensorToF64(args[1]), rows, inner, cols));
      }
      return makeTensor(
        "f32",
        [rows, cols],
        cpuGemmF32(tensorToF32(args[0]), tensorToF32(args[1]), rows, inner, cols),
      );
    }
    const a = rowsOf(args[0], "matmul()");
    const b = rowsOf(args[1], "matmul()");
    const n = a[0].data.length;
    const p = b[0].data.length;
    if (b.length !== n) throw new Error("matmul() inner dimensions differ");
    for (const row of a) {
      if (row.data.length !== n) throw new Error("matmul() rows differ in length");
    }
    for (const row of b) {
      if (row.data.length !== p) throw new Error("matmul() rows differ in length");
    }
    return unpackRows(coreGemmPacked(packRows(a), packRows(b), a.length, n, p), p);
  });

  def("rmsnorm", (args) => {
    if (args.length < 1 || args.length > 2) throw new Error("rmsnorm() expects 1 to 2 argument(s)");
    if (isTensor(args[0])) {
      const vec = args[0];
      const last = vec.shape[vec.shape.length - 1];
      if (last === 0) throw new Error("rmsnorm() expects a non-empty vector");
      const weight = args.length === 2 ? expectVec(args[1], "rmsnorm()") : null;
      if (weight && weight.data.length !== last) throw new Error("rmsnorm() vectors differ in length");
      const w = weight ? weight.data : new Float64Array(last).fill(1);
      return alongLast(vec, (row) => coreRmsnorm(row, w, 1e-6));
    }
    const vec = expectVec(args[0], "rmsnorm()");
    const weight = args.length === 2 ? expectVec(args[1], "rmsnorm()") : null;
    if (weight) same(vec, weight, "rmsnorm()");
    if (vec.data.length === 0) throw new Error("rmsnorm() expects a non-empty vector");
    const weightData = weight ? weight.data : new Float64Array(vec.data.length).fill(1);
    return freshVec(coreRmsnorm(vec.data, weightData, 1e-6));
  });

  def("gelu", (args) => {
    if (args.length !== 1) throw new Error("gelu() expects 1 argument(s)");
    if (typeof args[0] === "number") return gelu1(args[0]);
    if (isTensor(args[0])) return alongLast(args[0], (row) => coreGelu(row));
    const vec = expectVec(args[0], "gelu()");
    return freshVec(coreGelu(vec.data));
  });

  def("argmax", (args) => {
    if (args.length !== 1) throw new Error("argmax() expects 1 argument(s)");
    const vec = expectVec(args[0], "argmax()");
    if (vec.data.length === 0) throw new Error("argmax() expects a non-empty vector");
    let best = 0;
    for (let i = 1; i < vec.data.length; i++) if (vec.data[i] > vec.data[best]) best = i;
    return best;
  });

  def("silu", (args) => {
    if (args.length !== 1) throw new Error("silu() expects 1 argument(s)");
    if (typeof args[0] === "number") {
      const x = args[0];
      return x / (1 + Math.exp(-x));
    }
    if (isTensor(args[0])) return alongLast(args[0], (row) => coreSilu(row));
    const vec = expectVec(args[0], "silu()");
    return freshVec(coreSilu(vec.data));
  });

  def("attention", (args) => {
    if (args.length !== 3) throw new Error("attention() expects 3 argument(s)");
    if (isTensor(args[0]) || isTensor(args[1]) || isTensor(args[2])) {
      if (!isTensor(args[0]) || !isTensor(args[1]) || !isTensor(args[2])) {
        throw new Error("attention() tensor sides differ");
      }
      const q = args[0];
      const k = args[1];
      const v = args[2];
      if (q.shape.length !== 2 || k.shape.length !== 2 || v.shape.length !== 2) {
        throw new Error("attention() expects rank-2 tensors");
      }
      if (q.shape[1] !== k.shape[1] || q.shape[1] !== v.shape[1] || k.shape[0] !== v.shape[0]) {
        throw new Error("attention() rows differ in length");
      }
      if (q.shape[1] === 0) throw new Error("attention() expects a non-empty vector");
      const out = coreAttentionPacked(
        tensorToF64(q),
        tensorToF64(k),
        tensorToF64(v),
        q.shape[0],
        k.shape[0],
        q.shape[1],
      );
      return makeTensor("f64", [q.shape[0], q.shape[1]], out);
    }
    const q = rowsOf(args[0], "attention()");
    const k = rowsOf(args[1], "attention()");
    const v = rowsOf(args[2], "attention()");
    if (k.length !== v.length) throw new Error("attention() key and value lengths differ");
    const d = q[0].data.length;
    if (d === 0) throw new Error("attention() expects a non-empty vector");
    const width = (rows: Vec[], name: string) => {
      for (const row of rows) {
        if (row.data.length !== d) throw new Error(`${name} rows differ in length`);
      }
    };
    width(q, "attention()");
    width(k, "attention()");
    width(v, "attention()");
    return unpackRows(
      coreAttentionPacked(packRows(q), packRows(k), packRows(v), q.length, k.length, d),
      d,
    );
  });
}
