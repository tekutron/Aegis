import { wasmPort } from "./machine.ts";

// One door. Aegis runs the op itself. WebAssembly is used only when a single
// call is faster than that loop. Tiny calls stay on this side of the door.

const DOT_WASM = 64;
const GEMM_FLOPS = 128;

export function coreName(): string {
  return wasmPort ? "wasm" : "aegis";
}

export function coreDot(left: Float64Array, right: Float64Array): number {
  const n = left.length;
  if (wasmPort && n >= DOT_WASM) return wasmPort.dot(left, right);
  let sum = 0;
  for (let i = 0; i < n; i++) sum += left[i] * right[i];
  return sum;
}

export function coreGemm(left: Float64Array[], right: Float64Array[]): Float64Array[] {
  const rows = left.length;
  const inner = left[0]?.length ?? 0;
  const cols = right[0]?.length ?? 0;
  if (wasmPort && rows * inner * cols >= GEMM_FLOPS) return wasmPort.gemm(left, right);
  const out: Float64Array[] = [];
  for (let i = 0; i < rows; i++) {
    const row = new Float64Array(cols);
    const ai = left[i];
    for (let j = 0; j < cols; j++) {
      let sum = 0;
      for (let k = 0; k < inner; k++) sum += ai[k] * right[k][j];
      row[j] = sum;
    }
    out.push(row);
  }
  return out;
}

export function coreRmsnorm(data: Float64Array, weight: Float64Array, eps: number): Float64Array {
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
  const scale = 1 / Math.sqrt(sum / data.length + eps);
  const out = new Float64Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = data[i] * scale * weight[i];
  return out;
}

export function coreSilu(data: Float64Array): Float64Array {
  const out = new Float64Array(data.length);
  for (let i = 0; i < data.length; i++) {
    const x = data[i];
    out[i] = x / (1 + Math.exp(-x));
  }
  return out;
}

export function coreAttention(q: Float64Array[], k: Float64Array[], v: Float64Array[]): Float64Array[] {
  const rows = q.length;
  const keys = k.length;
  const d = q[0]?.length ?? 0;
  const transposed: Float64Array[] = [];
  for (let t = 0; t < d; t++) {
    const row = new Float64Array(keys);
    for (let j = 0; j < keys; j++) row[j] = k[j][t];
    transposed.push(row);
  }
  const scale = 1 / Math.sqrt(d);
  const scores = coreGemm(q, transposed);
  const weights: Float64Array[] = [];
  for (let i = 0; i < rows; i++) {
    const row = scores[i];
    let max = -Infinity;
    for (let j = 0; j < keys; j++) {
      row[j] *= scale;
      if (row[j] > max) max = row[j];
    }
    const weight = new Float64Array(keys);
    let sum = 0;
    for (let j = 0; j < keys; j++) {
      weight[j] = Math.exp(row[j] - max);
      sum += weight[j];
    }
    for (let j = 0; j < keys; j++) weight[j] /= sum;
    weights.push(weight);
  }
  return coreGemm(weights, v);
}
