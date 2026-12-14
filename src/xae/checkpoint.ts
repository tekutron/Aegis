import { DEFAULT_LIMITS, type Limits } from "./limits.ts";
import {
  bf16BitsToF32,
  f16BitsToF32,
  isDType,
  TENSOR_ELEMENTS,
  type DType,
  type Tensor,
} from "./tensor.ts";
import type { Profile } from "./train.ts";

const MODEL = [0x41, 0x47, 0x43, 0x4b]; // AGCK
const BUNDLE = [0x41, 0x47, 0x57, 0x54]; // AGWT
const WEIGHTS = 8_388_608;

const DTYPE_CODE: Record<DType, number> = { f64: 0, f32: 1, f16: 2, bf16: 3 };
const CODE_DTYPE: DType[] = ["f64", "f32", "f16", "bf16"];

function viewOf(bytes: Uint8Array): DataView {
  return new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
}

function checkMagic(bytes: Uint8Array, magic: number[]) {
  if (bytes.length < 12) throw new Error("checkpoint is truncated");
  for (let i = 0; i < 4; i++) if (bytes[i] !== magic[i]) throw new Error("checkpoint magic does not match");
}

function align(n: number): number {
  return (n + 7) & ~7;
}

function widthOf(dtype: DType): number {
  if (dtype === "f64") return 8;
  if (dtype === "f32") return 4;
  return 2;
}

export function encodeCheckpoint(model: Profile): Uint8Array {
  const n = model.vocab * model.dim;
  const bytes = new Uint8Array(32 + n * 2 * 8);
  bytes.set(MODEL, 0);
  const view = viewOf(bytes);
  view.setUint32(4, 1, true);
  view.setUint32(8, model.vocab, true);
  view.setUint32(12, model.dim, true);
  view.setUint32(16, model.seen >>> 0, true);
  view.setFloat64(24, model.loss, true);
  new Float64Array(bytes.buffer, 32, n).set(model.embed);
  new Float64Array(bytes.buffer, 32 + n * 8, n).set(model.out);
  return bytes;
}

export function decodeCheckpoint(bytes: Uint8Array, limits: Pick<Limits, "dim"> = DEFAULT_LIMITS): Profile {
  checkMagic(bytes, MODEL);
  const view = viewOf(bytes);
  if (view.getUint32(4, true) !== 1) throw new Error("checkpoint version is not supported");
  const vocab = view.getUint32(8, true);
  const dim = view.getUint32(12, true);
  const seen = view.getUint32(16, true);
  const loss = view.getFloat64(24, true);
  if (vocab < 2) throw new Error("checkpoint vocab is invalid");
  if (dim < 1 || dim > limits.dim) throw new Error("checkpoint dim is over the permit");
  const n = vocab * dim;
  if (!Number.isSafeInteger(n) || n > WEIGHTS) throw new Error("checkpoint is over the weight cap");
  if (bytes.byteLength !== 32 + n * 2 * 8) throw new Error("checkpoint is the wrong size");
  if (!Number.isFinite(loss)) throw new Error("checkpoint loss is not finite");
  const embed = new Float64Array(new Float64Array(bytes.buffer, bytes.byteOffset + 32, n));
  const out = new Float64Array(new Float64Array(bytes.buffer, bytes.byteOffset + 32 + n * 8, n));
  return { kind: "profile", vocab, dim, embed, out, seen, loss };
}

export function encodeBundle(entries: { name: string; tensor: Tensor }[]): Uint8Array {
  if (entries.length < 1 || entries.length > 64) throw new Error("bundle must hold 1 to 64 tensors");
  const names = entries.map((entry) => {
    if (entry.name.length < 1 || entry.name.length > 256 || entry.name.includes("\0")) {
      throw new Error("tensor name is invalid");
    }
    return new TextEncoder().encode(entry.name);
  });
  let size = 12;
  const starts: number[] = [];
  for (let i = 0; i < entries.length; i++) {
    const header = 2 + names[i].length + 2 + entries[i].tensor.shape.length * 4;
    const start = align(size + header);
    starts.push(start);
    size = start + entries[i].tensor.storage.byteLength;
  }
  const bytes = new Uint8Array(size);
  bytes.set(BUNDLE, 0);
  const view = viewOf(bytes);
  view.setUint32(4, 1, true);
  view.setUint32(8, entries.length, true);
  let cursor = 12;
  for (let i = 0; i < entries.length; i++) {
    const tensor = entries[i].tensor;
    view.setUint16(cursor, names[i].length, true);
    bytes.set(names[i], cursor + 2);
    cursor += 2 + names[i].length;
    bytes[cursor] = DTYPE_CODE[tensor.dtype];
    bytes[cursor + 1] = tensor.shape.length;
    cursor += 2;
    for (const dim of tensor.shape) {
      view.setUint32(cursor, dim, true);
      cursor += 4;
    }
    const raw = new Uint8Array(tensor.storage.buffer, tensor.storage.byteOffset, tensor.storage.byteLength);
    bytes.set(raw, starts[i]);
    cursor = starts[i] + raw.byteLength;
  }
  return bytes;
}

export function decodeBundle(bytes: Uint8Array): { name: string; tensor: Tensor }[] {
  checkMagic(bytes, BUNDLE);
  const view = viewOf(bytes);
  if (view.getUint32(4, true) !== 1) throw new Error("checkpoint version is not supported");
  const count = view.getUint32(8, true);
  if (count < 1 || count > 64) throw new Error("bundle count is invalid");
  const out: { name: string; tensor: Tensor }[] = [];
  let cursor = 12;
  const dec = new TextDecoder("utf-8", { fatal: true });
  for (let n = 0; n < count; n++) {
    if (cursor + 2 > bytes.length) throw new Error("checkpoint is truncated");
    const nameLen = view.getUint16(cursor, true);
    cursor += 2;
    if (nameLen < 1 || nameLen > 256 || cursor + nameLen + 2 > bytes.length) {
      throw new Error("checkpoint name is invalid");
    }
    let name: string;
    try {
      name = dec.decode(bytes.subarray(cursor, cursor + nameLen));
    } catch {
      throw new Error("checkpoint name is invalid");
    }
    if (name.includes("\0")) throw new Error("checkpoint name is invalid");
    cursor += nameLen;
    const code = bytes[cursor];
    const rank = bytes[cursor + 1];
    cursor += 2;
    const dtype = CODE_DTYPE[code];
    if (!isDType(dtype) || rank < 1 || rank > 4) throw new Error("checkpoint tensor header is invalid");
    if (cursor + rank * 4 > bytes.length) throw new Error("checkpoint is truncated");
    const shape: number[] = [];
    let countElems = 1;
    for (let d = 0; d < rank; d++) {
      const dim = view.getUint32(cursor, true);
      cursor += 4;
      if (dim < 1) throw new Error("checkpoint shape is invalid");
      countElems *= dim;
      if (!Number.isSafeInteger(countElems) || countElems > TENSOR_ELEMENTS) {
        throw new Error("checkpoint tensor is over the element cap");
      }
      shape.push(dim);
    }
    const start = align(cursor);
    const nbytes = countElems * widthOf(dtype);
    if (start < cursor || start + nbytes > bytes.length) throw new Error("checkpoint is truncated");
    const slice = bytes.slice(start, start + nbytes);
    const storage = storageFrom(dtype, slice, countElems);
    out.push({ name, tensor: { kind: "tensor", dtype, shape, storage } });
    cursor = start + nbytes;
  }
  if (cursor !== bytes.length) throw new Error("checkpoint has trailing bytes");
  return out;
}

function storageFrom(dtype: DType, slice: Uint8Array, n: number): Tensor["storage"] {
  const copy = slice.buffer.slice(slice.byteOffset, slice.byteOffset + slice.byteLength);
  if (dtype === "f64") return new Float64Array(copy);
  if (dtype === "f32") return new Float32Array(copy);
  const bits = new Uint16Array(copy);
  if (bits.length !== n) throw new Error("checkpoint payload is misaligned");
  // Touch a decoded value so a corrupt payload fails closed on NaN-boxing mistakes.
  const sample = dtype === "f16" ? f16BitsToF32(bits[0] ?? 0) : bf16BitsToF32(bits[0] ?? 0);
  if (typeof sample !== "number") throw new Error("checkpoint payload is invalid");
  return bits;
}
