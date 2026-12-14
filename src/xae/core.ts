import { gpuGemmBatch } from "./gpu.ts";
import { coreName, port, wasmPort } from "./machine.ts";

// One door. The wasm port runs the packed kernels. JavaScript is the fallback
// when that port is missing or the call does not fit in the shared arena.
// Large f32 products can also take the async GPU batch; a synchronous program
// stays on this door.

export { coreName };

function numeric() {
  return wasmPort ?? port();
}

export function coreDot(left: Float64Array, right: Float64Array): number {
  return numeric().dot(left, right);
}

export function coreGemm(left: Float64Array[], right: Float64Array[]): Float64Array[] {
  return numeric().gemm(left, right);
}

export function coreGemmPacked(
  a: Float64Array,
  b: Float64Array,
  rows: number,
  inner: number,
  cols: number,
): Float64Array {
  return numeric().gemmPacked(a, b, rows, inner, cols);
}

export function coreRmsnorm(data: Float64Array, weight: Float64Array, eps: number): Float64Array {
  return numeric().rmsnorm(data, weight, eps);
}

export function coreSilu(data: Float64Array): Float64Array {
  return numeric().silu(data);
}

export function coreGelu(data: Float64Array): Float64Array {
  return numeric().gelu(data);
}

export function coreSoftmax(data: Float64Array): Float64Array {
  return numeric().softmax(data);
}

export function coreAttention(q: Float64Array[], k: Float64Array[], v: Float64Array[]): Float64Array[] {
  const rows = q.length;
  const keys = k.length;
  const d = q[0]?.length ?? 0;
  const pack = (rowsIn: Float64Array[]) => {
    const out = new Float64Array(rowsIn.length * d);
    for (let i = 0; i < rowsIn.length; i++) out.set(rowsIn[i], i * d);
    return out;
  };
  const flat = numeric().attention(pack(q), pack(k), pack(v), rows, keys, d);
  const out: Float64Array[] = [];
  for (let i = 0; i < rows; i++) out.push(flat.slice(i * d, (i + 1) * d));
  return out;
}

export function coreAttentionPacked(
  q: Float64Array,
  k: Float64Array,
  v: Float64Array,
  rows: number,
  keys: number,
  d: number,
): Float64Array {
  return numeric().attention(q, k, v, rows, keys, d);
}

export function coreStep(
  embed: Float64Array,
  out: Float64Array,
  ids: ArrayLike<number>,
  V: number,
  D: number,
  lr: number,
): number {
  const packed = ids instanceof Int32Array ? ids : Int32Array.from(ids);
  return numeric().step(embed, out, packed, V, D, lr);
}

export async function coreGemmF32(
  a: Float32Array,
  b: Float32Array,
  rows: number,
  inner: number,
  cols: number,
): Promise<{ port: "webgpu" | "cpu"; data: Float32Array }> {
  const ran = await gpuGemmBatch([{ a, b, rows, inner, cols }]);
  return { port: ran.port, data: ran.results[0] };
}
