import { numericWasmBytes } from "./port/numeric.wasm.ts";
import {
  jsAttention,
  jsDot,
  jsGelu,
  jsGemmF32,
  jsGemmPacked,
  jsRmsnorm,
  jsSilu,
  jsSoftmax,
  jsStep,
} from "./numeric.ts";

// Packed numeric port. Wasm memory is the shared buffer: weights allocated
// with allocDurableF64 are passed by offset, with no per-call copy.

export type NumericPort = {
  readonly name: string;
  dot(left: Float64Array, right: Float64Array): number;
  gemm(left: Float64Array[], right: Float64Array[]): Float64Array[];
  gemmPacked(a: Float64Array, b: Float64Array, rows: number, inner: number, cols: number): Float64Array;
  silu(data: Float64Array): Float64Array;
  gelu(data: Float64Array): Float64Array;
  softmax(data: Float64Array): Float64Array;
  rmsnorm(data: Float64Array, weight: Float64Array, eps: number): Float64Array;
  attention(q: Float64Array, k: Float64Array, v: Float64Array, rows: number, keys: number, d: number): Float64Array;
  step(embed: Float64Array, out: Float64Array, ids: Int32Array, V: number, D: number, lr: number): number;
};

export const copyStats = {
  dot: 0,
  dotCopy: 0,
  gemm: 0,
  gemmCopy: 0,
  step: 0,
  stepCopy: 0,
  attention: 0,
  attentionCopy: 0,
};

type WasmExports = {
  memory: WebAssembly.Memory;
  aegis_dot(a: number, b: number, n: number): number;
  aegis_gemm(a: number, b: number, out: number, rows: number, inner: number, cols: number): number;
  aegis_gemm_f32(a: number, b: number, out: number, rows: number, inner: number, cols: number): number;
  aegis_rmsnorm(x: number, w: number, out: number, n: number, eps: number): number;
  aegis_silu(x: number, out: number, n: number): number;
  aegis_gelu(x: number, out: number, n: number): number;
  aegis_softmax(x: number, out: number, n: number): number;
  aegis_attention(
    q: number,
    k: number,
    v: number,
    out: number,
    rows: number,
    keys: number,
    d: number,
    scores: number,
  ): number;
  aegis_step(
    embed: number,
    wout: number,
    ids: number,
    nIds: number,
    V: number,
    D: number,
    lr: number,
    scratch: number,
    loss: number,
  ): number;
  aegis_arena_base(): number;
  aegis_arena_bytes(): number;
};

let exp: WasmExports | null = null;
let arenaBase = 0;
let arenaBytes = 0;
let durable = 0;

function mem(): ArrayBuffer {
  if (!exp) throw new Error("wasm port is off");
  return exp.memory.buffer;
}

class Scratch {
  private cursor = durable;
  alloc(bytes: number, align: number): number | null {
    const rel = (this.cursor + align - 1) & ~(align - 1);
    if (rel + bytes > arenaBytes) return null;
    this.cursor = rel + bytes;
    return arenaBase + rel;
  }
  f64(n: number): number | null {
    return this.alloc(n * 8, 8);
  }
  f32(n: number): number | null {
    return this.alloc(n * 4, 4);
  }
  i32(n: number): number | null {
    return this.alloc(n * 4, 4);
  }
}

function viewF64(offset: number, n: number): Float64Array {
  return new Float64Array(mem(), offset, n);
}

function offOf(view: Float64Array): number | null {
  if (!exp || view.buffer !== mem() || view.byteOffset % 8 !== 0) return null;
  if (view.byteOffset < arenaBase || view.byteOffset + view.byteLength > arenaBase + arenaBytes) return null;
  return view.byteOffset;
}

export function inArena(view: ArrayBufferView): boolean {
  if (!exp || view.buffer !== mem()) return false;
  return view.byteOffset >= arenaBase && view.byteOffset + view.byteLength <= arenaBase + arenaBytes;
}

export function allocDurableF64(n: number): Float64Array | null {
  if (!exp || n <= 0) return null;
  const rel = (durable + 7) & ~7;
  const bytes = n * 8;
  if (rel + bytes > arenaBytes) return null;
  durable = rel + bytes;
  return new Float64Array(mem(), arenaBase + rel, n);
}

function must(status: number, name: string) {
  if (status !== 0) throw new Error(`${name} failed`);
}

function placeF64(scratch: Scratch, data: Float64Array, known: number | null): number | null {
  if (known != null) return known;
  const ptr = scratch.f64(data.length);
  if (ptr == null) return null;
  viewF64(ptr, data.length).set(data);
  return ptr;
}

const wasmImpl: NumericPort = {
  name: "wasm",
  dot(left, right) {
    copyStats.dot += 1;
    const n = left.length;
    const ao = offOf(left);
    const bo = offOf(right);
    if (ao != null && bo != null) return exp!.aegis_dot(ao, bo, n);
    copyStats.dotCopy += 1;
    const scratch = new Scratch();
    const a = scratch.f64(n);
    const b = scratch.f64(n);
    if (a == null || b == null) return jsDot(left, right);
    viewF64(a, n).set(left);
    viewF64(b, n).set(right);
    return exp!.aegis_dot(a, b, n);
  },
  gemm(left, right) {
    const rows = left.length;
    const inner = left[0]?.length ?? 0;
    const cols = right[0]?.length ?? 0;
    const a = new Float64Array(rows * inner);
    const b = new Float64Array(inner * cols);
    for (let i = 0; i < rows; i++) a.set(left[i], i * inner);
    for (let i = 0; i < inner; i++) b.set(right[i], i * cols);
    const packed = this.gemmPacked(a, b, rows, inner, cols);
    const out: Float64Array[] = [];
    for (let r = 0; r < rows; r++) out.push(packed.slice(r * cols, (r + 1) * cols));
    return out;
  },
  gemmPacked(a, b, rows, inner, cols) {
    copyStats.gemm += 1;
    const aIn = offOf(a);
    const bIn = offOf(b);
    if (aIn == null || bIn == null) copyStats.gemmCopy += 1;
    const scratch = new Scratch();
    const ao = placeF64(scratch, a, aIn);
    const bo = placeF64(scratch, b, bIn);
    const oo = scratch.f64(rows * cols);
    if (ao == null || bo == null || oo == null) return jsGemmPacked(a, b, rows, inner, cols);
    must(exp!.aegis_gemm(ao, bo, oo, rows, inner, cols), "gemm");
    return new Float64Array(viewF64(oo, rows * cols));
  },
  silu(data) {
    const scratch = new Scratch();
    const inn = placeF64(scratch, data, offOf(data));
    const out = scratch.f64(data.length);
    if (inn == null || out == null) return jsSilu(data);
    must(exp!.aegis_silu(inn, out, data.length), "silu");
    return new Float64Array(viewF64(out, data.length));
  },
  gelu(data) {
    const scratch = new Scratch();
    const inn = placeF64(scratch, data, offOf(data));
    const out = scratch.f64(data.length);
    if (inn == null || out == null) return jsGelu(data);
    must(exp!.aegis_gelu(inn, out, data.length), "gelu");
    return new Float64Array(viewF64(out, data.length));
  },
  softmax(data) {
    const scratch = new Scratch();
    const inn = placeF64(scratch, data, offOf(data));
    const out = scratch.f64(data.length);
    if (inn == null || out == null) return jsSoftmax(data);
    must(exp!.aegis_softmax(inn, out, data.length), "softmax");
    return new Float64Array(viewF64(out, data.length));
  },
  rmsnorm(data, weight, eps) {
    const scratch = new Scratch();
    const x = placeF64(scratch, data, offOf(data));
    const w = placeF64(scratch, weight, offOf(weight));
    const out = scratch.f64(data.length);
    if (x == null || w == null || out == null) return jsRmsnorm(data, weight, eps);
    must(exp!.aegis_rmsnorm(x, w, out, data.length, eps), "rmsnorm");
    return new Float64Array(viewF64(out, data.length));
  },
  attention(q, k, v, rows, keys, d) {
    copyStats.attention += 1;
    const scratch = new Scratch();
    const qIn = offOf(q) != null && offOf(k) != null && offOf(v) != null;
    if (!qIn) copyStats.attentionCopy += 1;
    const qo = placeF64(scratch, q, offOf(q));
    const ko = placeF64(scratch, k, offOf(k));
    const vo = placeF64(scratch, v, offOf(v));
    const out = scratch.f64(rows * d);
    const scores = scratch.f64(keys);
    if (qo == null || ko == null || vo == null || out == null || scores == null) {
      return jsAttention(q, k, v, rows, keys, d);
    }
    must(exp!.aegis_attention(qo, ko, vo, out, rows, keys, d, scores), "attention");
    return new Float64Array(viewF64(out, rows * d));
  },
  step(embed, out, ids, V, D, lr) {
    copyStats.step += 1;
    const scratch = new Scratch();
    const embedIn = offOf(embed);
    const outIn = offOf(out);
    if (embedIn == null || outIn == null) copyStats.stepCopy += 1;
    const eo = placeF64(scratch, embed, embedIn);
    const oo = placeF64(scratch, out, outIn);
    const idPtr = scratch.i32(ids.length);
    const grads = scratch.f64(2 * V * D + 2 * V + D);
    const lossPtr = scratch.f64(1);
    if (eo == null || oo == null || idPtr == null || grads == null || lossPtr == null) {
      return jsStep(embed, out, ids, V, D, lr);
    }
    new Int32Array(mem(), idPtr, ids.length).set(ids);
    must(exp!.aegis_step(eo, oo, idPtr, ids.length, V, D, lr, grads, lossPtr), "step");
    if (embedIn == null) embed.set(viewF64(eo, embed.length));
    if (outIn == null) out.set(viewF64(oo, out.length));
    return viewF64(lossPtr, 1)[0];
  },
};

export function cpuGemmF32(
  a: Float32Array,
  b: Float32Array,
  rows: number,
  inner: number,
  cols: number,
): Float32Array {
  if (!exp) return jsGemmF32(a, b, rows, inner, cols);
  const scratch = new Scratch();
  const ap = scratch.f32(a.length);
  const bp = scratch.f32(b.length);
  const op = scratch.f32(rows * cols);
  if (ap == null || bp == null || op == null) return jsGemmF32(a, b, rows, inner, cols);
  new Float32Array(mem(), ap, a.length).set(a);
  new Float32Array(mem(), bp, b.length).set(b);
  if (exp.aegis_gemm_f32(ap, bp, op, rows, inner, cols) !== 0) return jsGemmF32(a, b, rows, inner, cols);
  return new Float32Array(new Float32Array(mem(), op, rows * cols));
}

function loadWasm(): NumericPort | null {
  try {
    const bytes = numericWasmBytes();
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes as BufferSource));
    const got = instance.exports as unknown as WasmExports;
    if (typeof got.aegis_dot !== "function" || !got.memory) return null;
    const base = got.aegis_arena_base();
    const size = got.aegis_arena_bytes();
    if (base % 8 !== 0 || size < 1024) return null;
    exp = got;
    arenaBase = base;
    arenaBytes = size;
    durable = 0;
    return wasmImpl;
  } catch {
    exp = null;
    return null;
  }
}

export const jsPort: NumericPort = {
  name: "js",
  dot: jsDot,
  gemm(left, right) {
    const rows = left.length;
    const inner = left[0]?.length ?? 0;
    const cols = right[0]?.length ?? 0;
    const a = new Float64Array(rows * inner);
    const b = new Float64Array(inner * cols);
    for (let i = 0; i < rows; i++) a.set(left[i], i * inner);
    for (let i = 0; i < inner; i++) b.set(right[i], i * cols);
    const packed = jsGemmPacked(a, b, rows, inner, cols);
    const out: Float64Array[] = [];
    for (let r = 0; r < rows; r++) out.push(packed.slice(r * cols, (r + 1) * cols));
    return out;
  },
  gemmPacked: jsGemmPacked,
  silu: jsSilu,
  gelu: jsGelu,
  softmax: jsSoftmax,
  rmsnorm: jsRmsnorm,
  attention: jsAttention,
  step: jsStep,
};

export const wasmPort: NumericPort | null = loadWasm();

export function port(): NumericPort {
  return wasmPort ?? jsPort;
}

export function coreName(): string {
  return wasmPort ? "wasm" : "aegis";
}

export function portsMatch(left: Float64Array, right: Float64Array): boolean {
  if (!wasmPort) return false;
  const a = jsPort.dot(left, right);
  const b = wasmPort.dot(left, right);
  return a === b || Math.abs(a - b) <= Math.abs(a) * 1e-12;
}

const MAX_SAFE = Number.MAX_SAFE_INTEGER;
export { MAX_SAFE };
