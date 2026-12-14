/** Packed N-D tensor. One contiguous buffer, rank 1–4. f16 and bf16 are storage only. */

export const TENSOR_ELEMENTS = 8_388_608;

export type DType = "f64" | "f32" | "f16" | "bf16";

export type Tensor = {
  kind: "tensor";
  dtype: DType;
  shape: number[];
  storage: Float64Array | Float32Array | Uint16Array;
};

const DTYPES = new Set<DType>(["f64", "f32", "f16", "bf16"]);

const scratch = new ArrayBuffer(4);
const scratchF32 = new Float32Array(scratch);
const scratchU32 = new Uint32Array(scratch);

export function isDType(value: string): value is DType {
  return DTYPES.has(value as DType);
}

export function isTensor(value: unknown): value is Tensor {
  return typeof value === "object" && value !== null && (value as { kind?: string }).kind === "tensor";
}

export function volume(shape: number[]): number {
  let n = 1;
  for (const dim of shape) {
    if (!Number.isInteger(dim) || dim < 1) throw new Error("tensor shape must be positive integers");
    n *= dim;
    if (!Number.isSafeInteger(n)) throw new Error("tensor is too large");
  }
  return n;
}

export function f32ToF16Bits(value: number): number {
  scratchF32[0] = value;
  const x = scratchU32[0];
  const sign = (x >>> 16) & 0x8000;
  const mant = x & 0x7fffff;
  const exp = (x >>> 23) & 0xff;
  if (exp === 0xff) {
    if (mant === 0) return sign | 0x7c00;
    return sign | 0x7e00;
  }
  const halfExp = exp - 127 + 15;
  if (halfExp >= 31) return sign | 0x7c00;
  if (halfExp <= 0) {
    if (halfExp < -10) return sign;
    let m = (mant | 0x800000) >> (1 - halfExp);
    const shift = 1 - halfExp;
    const round = (mant | 0x800000) >> (shift - 1);
    if ((round & 1) !== 0 && ((m & 1) !== 0 || (mant & ((1 << (shift - 1)) - 1)) !== 0)) m += 1;
    return sign | (m >> 13);
  }
  let halfMant = mant + 0x1000;
  let outExp = halfExp;
  if (halfMant >= 0x800000) {
    halfMant = 0;
    outExp += 1;
    if (outExp >= 31) return sign | 0x7c00;
  }
  return sign | (outExp << 10) | (halfMant >> 13);
}

export function f16BitsToF32(bits: number): number {
  const h = bits & 0xffff;
  const sign = (h & 0x8000) << 16;
  const exp = (h >> 10) & 0x1f;
  const mant = h & 0x3ff;
  if (exp === 0) {
    if (mant === 0) {
      scratchU32[0] = sign;
      return scratchF32[0];
    }
    let m = mant;
    let e = 0;
    while ((m & 0x400) === 0) {
      m <<= 1;
      e += 1;
    }
    m &= 0x3ff;
    scratchU32[0] = sign | ((127 - 15 - e + 1) << 23) | (m << 13);
    return scratchF32[0];
  }
  if (exp === 31) {
    scratchU32[0] = sign | 0x7f800000 | (mant << 13);
    return scratchF32[0];
  }
  scratchU32[0] = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  return scratchF32[0];
}

export function f32ToBf16Bits(value: number): number {
  scratchF32[0] = value;
  const x = scratchU32[0];
  const exp = (x >>> 23) & 0xff;
  if (exp === 0xff) return (x >>> 16) & 0xffff;
  const lsb = (x >>> 16) & 1;
  return ((x + 0x7fff + lsb) >>> 16) & 0xffff;
}

export function bf16BitsToF32(bits: number): number {
  scratchU32[0] = (bits & 0xffff) << 16;
  return scratchF32[0];
}

export function makeTensor(dtype: DType, shape: number[], values: ArrayLike<number>): Tensor {
  if (shape.length < 1 || shape.length > 4) throw new Error("tensor rank must be 1 to 4");
  const n = volume(shape);
  if (n > TENSOR_ELEMENTS) throw new Error("tensor is over the element cap");
  if (values.length !== n) throw new Error("tensor data length does not match the shape");
  if (dtype === "f64") {
    const storage = new Float64Array(n);
    for (let i = 0; i < n; i++) storage[i] = values[i];
    return { kind: "tensor", dtype, shape: [...shape], storage };
  }
  if (dtype === "f32") {
    const storage = new Float32Array(n);
    for (let i = 0; i < n; i++) storage[i] = values[i];
    return { kind: "tensor", dtype, shape: [...shape], storage };
  }
  const storage = new Uint16Array(n);
  const pack = dtype === "f16" ? f32ToF16Bits : f32ToBf16Bits;
  for (let i = 0; i < n; i++) storage[i] = pack(values[i]);
  return { kind: "tensor", dtype, shape: [...shape], storage };
}

export function zerosTensor(dtype: DType, shape: number[]): Tensor {
  const n = volume(shape);
  if (shape.length < 1 || shape.length > 4) throw new Error("tensor rank must be 1 to 4");
  if (n > TENSOR_ELEMENTS) throw new Error("tensor is over the element cap");
  return makeTensor(dtype, shape, new Float64Array(n));
}

export function readFlat(tensor: Tensor, index: number): number {
  if (tensor.dtype === "f64") return (tensor.storage as Float64Array)[index];
  if (tensor.dtype === "f32") return (tensor.storage as Float32Array)[index];
  const bits = (tensor.storage as Uint16Array)[index];
  return tensor.dtype === "f16" ? f16BitsToF32(bits) : bf16BitsToF32(bits);
}

export function writeFlat(tensor: Tensor, index: number, value: number) {
  if (tensor.dtype === "f64") (tensor.storage as Float64Array)[index] = value;
  else if (tensor.dtype === "f32") (tensor.storage as Float32Array)[index] = value;
  else if (tensor.dtype === "f16") (tensor.storage as Uint16Array)[index] = f32ToF16Bits(value);
  else (tensor.storage as Uint16Array)[index] = f32ToBf16Bits(value);
}

export function tensorToF64(tensor: Tensor): Float64Array {
  if (tensor.dtype === "f64") return tensor.storage as Float64Array;
  const out = new Float64Array(tensor.storage.length);
  for (let i = 0; i < out.length; i++) out[i] = readFlat(tensor, i);
  return out;
}

export function tensorToF32(tensor: Tensor): Float32Array {
  if (tensor.dtype === "f32") return tensor.storage as Float32Array;
  const out = new Float32Array(tensor.storage.length);
  for (let i = 0; i < out.length; i++) out[i] = readFlat(tensor, i);
  return out;
}

function slot(index: number, length: number): number {
  return index < 0 ? length + index : index;
}

export function readTensorIndex(tensor: Tensor, index: number): number | Tensor {
  const at = slot(index, tensor.shape[0]);
  if (at < 0 || at >= tensor.shape[0]) throw new Error("tensor index out of range");
  if (tensor.shape.length === 1) return readFlat(tensor, at);
  const rest = tensor.shape.slice(1);
  const stride = volume(rest);
  const start = at * stride;
  const storage = tensor.storage.subarray(start, start + stride) as Tensor["storage"];
  return { kind: "tensor", dtype: tensor.dtype, shape: rest, storage };
}

export function writeTensorIndex(tensor: Tensor, index: number, value: number) {
  if (tensor.shape.length !== 1) throw new Error("assign a number on a rank-1 tensor, or use put()");
  const at = slot(index, tensor.shape[0]);
  if (at < 0 || at >= tensor.shape[0]) throw new Error("tensor index out of range");
  writeFlat(tensor, at, value);
}

export function tensorAt(tensor: Tensor, indexes: number[]): number {
  if (indexes.length !== tensor.shape.length) throw new Error("at() index count must match the rank");
  let flat = 0;
  let stride = tensor.storage.length;
  for (let i = 0; i < indexes.length; i++) {
    stride /= tensor.shape[i];
    const at = slot(indexes[i], tensor.shape[i]);
    if (at < 0 || at >= tensor.shape[i]) throw new Error("tensor index out of range");
    flat += at * stride;
  }
  return readFlat(tensor, flat);
}

export function tensorPut(tensor: Tensor, indexes: number[], value: number) {
  if (indexes.length !== tensor.shape.length) throw new Error("put() index count must match the rank");
  let flat = 0;
  let stride = tensor.storage.length;
  for (let i = 0; i < indexes.length; i++) {
    stride /= tensor.shape[i];
    const at = slot(indexes[i], tensor.shape[i]);
    if (at < 0 || at >= tensor.shape[i]) throw new Error("tensor index out of range");
    flat += at * stride;
  }
  writeFlat(tensor, flat, value);
}

export function formatTensor(tensor: Tensor, limit = 12): string {
  const n = tensor.storage.length;
  const shown = Math.min(n, limit);
  const parts: string[] = [];
  for (let i = 0; i < shown; i++) parts.push(formatElem(readFlat(tensor, i)));
  if (n > shown) parts.push("…");
  return `tensor ${tensor.dtype} [${tensor.shape.join(", ")}] [${parts.join(", ")}]`;
}

function formatElem(n: number): string {
  if (!Number.isFinite(n)) return String(n);
  if (Object.is(n, -0)) return "0";
  return String(Number(n.toPrecision(12)));
}
