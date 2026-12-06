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

export function installKernels(def: (name: string, call: (args: Value[]) => Value) => void) {
  def("dot", (args) => {
    if (args.length !== 2) throw new Error("dot() expects 2 argument(s)");
    const left = expectVec(args[0], "dot()");
    const right = expectVec(args[1], "dot()");
    same(left, right, "dot()");
    let sum = 0;
    const a = left.data;
    const b = right.data;
    for (let i = 0; i < a.length; i++) sum += a[i] * b[i];
    return sum;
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
    const vec = expectVec(args[0], "softmax()");
    if (vec.data.length === 0) throw new Error("softmax() expects a non-empty vector");
    let max = vec.data[0];
    for (const n of vec.data) if (n > max) max = n;
    const data = new Float64Array(vec.data.length);
    let sum = 0;
    for (let i = 0; i < data.length; i++) {
      data[i] = Math.exp(vec.data[i] - max);
      sum += data[i];
    }
    if (sum === 0) throw new Error("softmax() could not normalize");
    for (let i = 0; i < data.length; i++) data[i] /= sum;
    return freshVec(data);
  });

  def("matmul", (args) => {
    if (args.length !== 2) throw new Error("matmul() expects 2 argument(s)");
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
    const out: Vec[] = [];
    for (let i = 0; i < a.length; i++) {
      const data = new Float64Array(p);
      const ai = a[i].data;
      for (let j = 0; j < p; j++) {
        let sum = 0;
        for (let k = 0; k < n; k++) sum += ai[k] * b[k].data[j];
        data[j] = sum;
      }
      out.push(freshVec(data));
    }
    return out;
  });

  def("rmsnorm", (args) => {
    if (args.length < 1 || args.length > 2) throw new Error("rmsnorm() expects 1 to 2 argument(s)");
    const vec = expectVec(args[0], "rmsnorm()");
    const weight = args.length === 2 ? expectVec(args[1], "rmsnorm()") : null;
    if (weight) same(vec, weight, "rmsnorm()");
    if (vec.data.length === 0) throw new Error("rmsnorm() expects a non-empty vector");
    let sum = 0;
    for (const n of vec.data) sum += n * n;
    const scale = 1 / Math.sqrt(sum / vec.data.length + 1e-6);
    const data = new Float64Array(vec.data.length);
    for (let i = 0; i < data.length; i++) {
      const w = weight ? weight.data[i] : 1;
      data[i] = vec.data[i] * scale * w;
    }
    return freshVec(data);
  });

  def("gelu", (args) => {
    if (args.length !== 1) throw new Error("gelu() expects 1 argument(s)");
    const gelu1 = (x: number) => {
      const inner = 0.7978845608028654 * (x + 0.044715 * x * x * x);
      return 0.5 * x * (1 + Math.tanh(inner));
    };
    if (typeof args[0] === "number") return gelu1(args[0]);
    const vec = expectVec(args[0], "gelu()");
    const data = new Float64Array(vec.data.length);
    for (let i = 0; i < data.length; i++) data[i] = gelu1(vec.data[i]);
    return freshVec(data);
  });

  def("argmax", (args) => {
    if (args.length !== 1) throw new Error("argmax() expects 1 argument(s)");
    const vec = expectVec(args[0], "argmax()");
    if (vec.data.length === 0) throw new Error("argmax() expects a non-empty vector");
    let best = 0;
    for (let i = 1; i < vec.data.length; i++) if (vec.data[i] > vec.data[best]) best = i;
    return best;
  });

  def("attention", (args) => {
    if (args.length !== 3) throw new Error("attention() expects 3 argument(s)");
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
    const scale = 1 / Math.sqrt(d);
    const out: Vec[] = [];
    for (let i = 0; i < q.length; i++) {
      const scores = new Float64Array(k.length);
      let max = -Infinity;
      for (let j = 0; j < k.length; j++) {
        let score = 0;
        for (let t = 0; t < d; t++) score += q[i].data[t] * k[j].data[t];
        scores[j] = score * scale;
        if (scores[j] > max) max = scores[j];
      }
      const weight = new Float64Array(k.length);
      let sum = 0;
      for (let j = 0; j < k.length; j++) {
        weight[j] = Math.exp(scores[j] - max);
        sum += weight[j];
      }
      if (sum === 0) throw new Error("attention() could not normalize");
      const data = new Float64Array(d);
      for (let j = 0; j < k.length; j++) {
        const p = weight[j] / sum;
        for (let t = 0; t < d; t++) data[t] += p * v[j].data[t];
      }
      out.push(freshVec(data));
    }
    return out;
  });
}
