// The numeric port is the boundary a model runs on.
// JavaScript and WebAssembly are two ports of the same operations.
// A native or GPU port implements this same surface: dot, gemm, silu, rmsnorm.

export type NumericPort = {
  readonly name: string;
  dot(left: Float64Array, right: Float64Array): number;
  gemm(left: Float64Array[], right: Float64Array[]): Float64Array[];
  silu(data: Float64Array): Float64Array;
  rmsnorm(data: Float64Array, weight: Float64Array, eps: number): Float64Array;
};

const MAX_SAFE = Number.MAX_SAFE_INTEGER;

export function silu(data: Float64Array): Float64Array {
  const out = new Float64Array(data.length);
  for (let i = 0; i < data.length; i++) {
    const x = data[i];
    out[i] = x / (1 + Math.exp(-x));
  }
  return out;
}

export function rmsnorm(data: Float64Array, weight: Float64Array, eps: number): Float64Array {
  if (data.length !== weight.length) throw new Error("rmsnorm() vectors differ in length");
  if (!(eps >= 0)) throw new Error("rmsnorm() epsilon must be >= 0");
  let sum = 0;
  for (let i = 0; i < data.length; i++) sum += data[i] * data[i];
  const inv = 1 / Math.sqrt(sum / data.length + eps);
  const out = new Float64Array(data.length);
  for (let i = 0; i < data.length; i++) out[i] = data[i] * inv * weight[i];
  return out;
}

function gemmJs(left: Float64Array[], right: Float64Array[]): Float64Array[] {
  const rows = left.length;
  const inner = left[0]?.length ?? 0;
  const cols = right[0]?.length ?? 0;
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

export const jsPort: NumericPort = {
  name: "js",
  dot(left, right) {
    let sum = 0;
    for (let i = 0; i < left.length; i++) sum += left[i] * right[i];
    return sum;
  },
  gemm: gemmJs,
  silu,
  rmsnorm,
};

function leb(value: number): number[] {
  const out: number[] = [];
  let n = value >>> 0;
  do {
    let byte = n & 0x7f;
    n >>>= 7;
    if (n) byte |= 0x80;
    out.push(byte);
  } while (n);
  return out;
}

function sleb(value: number): number[] {
  const out: number[] = [];
  let more = true;
  let n = value | 0;
  while (more) {
    let byte = n & 0x7f;
    n >>= 7;
    if ((n === 0 && (byte & 0x40) === 0) || (n === -1 && (byte & 0x40) !== 0)) more = false;
    else byte |= 0x80;
    out.push(byte);
  }
  return out;
}

function section(id: number, body: number[]): number[] {
  return [id, ...leb(body.length), ...body];
}

function flat(parts: number[][]): number[] {
  const out: number[] = [];
  for (const part of parts) out.push(...part);
  return out;
}

// (param i32 i32 i32) (result f64)  — dot at byte offsets
const dotBody = [
  0x02,
  0x01,
  0x7f,
  0x01,
  0x7c,
  0x02,
  0x40,
  0x03,
  0x40,
  0x20,
  0x03,
  0x20,
  0x02,
  0x4e,
  0x0d,
  0x01,
  0x20,
  0x04,
  0x20,
  0x00,
  0x20,
  0x03,
  0x41,
  ...sleb(3),
  0x74,
  0x6a,
  0x2b,
  0x03,
  0x00,
  0x20,
  0x01,
  0x20,
  0x03,
  0x41,
  ...sleb(3),
  0x74,
  0x6a,
  0x2b,
  0x03,
  0x00,
  0xa2,
  0xa0,
  0x21,
  0x04,
  0x20,
  0x03,
  0x41,
  ...sleb(1),
  0x6a,
  0x21,
  0x03,
  0x0c,
  0x00,
  0x0b,
  0x0b,
  0x20,
  0x04,
  0x0b,
];

// (param i32 i32 i32 i32 i32 i32) — a, b, out, rows, inner, cols. Locals: r, c, k, sum
const gemmBody = (() => {
  const op = [
    // for r in 0..rows
    0x02, 0x40, 0x03, 0x40, 0x20, 0x06, 0x20, 0x03, 0x4e, 0x0d, 0x01,
    // for c in 0..cols
    0x02, 0x40, 0x03, 0x40, 0x20, 0x07, 0x20, 0x05, 0x4e, 0x0d, 0x01, 0x44,
  ];
  const zero = new Uint8Array(8);
  new DataView(zero.buffer).setFloat64(0, 0, true);
  op.push(...zero, 0x21, 0x09, 0x41, ...sleb(0), 0x21, 0x08);
  // for k in 0..inner
  op.push(
    0x02, 0x40, 0x03, 0x40, 0x20, 0x08, 0x20, 0x04, 0x4e, 0x0d, 0x01, 0x20, 0x09,
    // a[(r * inner + k) * 8]
    0x20, 0x00, 0x20, 0x06, 0x20, 0x04, 0x6c, 0x20, 0x08, 0x6a, 0x41, ...sleb(3), 0x74, 0x6a, 0x2b, 0x03,
    0x00,
    // b[(k * cols + c) * 8]
    0x20, 0x01, 0x20, 0x08, 0x20, 0x05, 0x6c, 0x20, 0x07, 0x6a, 0x41, ...sleb(3), 0x74, 0x6a, 0x2b, 0x03,
    0x00, 0xa2, 0xa0, 0x21, 0x09, 0x20, 0x08, 0x41, ...sleb(1), 0x6a, 0x21, 0x08, 0x0c, 0x00, 0x0b, 0x0b,
    // store out[(r * cols + c) * 8]
    0x20, 0x02, 0x20, 0x06, 0x20, 0x05, 0x6c, 0x20, 0x07, 0x6a, 0x41, ...sleb(3), 0x74, 0x6a, 0x20, 0x09,
    0x39, 0x03, 0x00, 0x20, 0x07, 0x41, ...sleb(1), 0x6a, 0x21, 0x07, 0x0c, 0x00, 0x0b, 0x0b, 0x41,
    ...sleb(0), 0x21, 0x07, 0x20, 0x06, 0x41, ...sleb(1), 0x6a, 0x21, 0x06, 0x0c, 0x00, 0x0b, 0x0b, 0x0b,
  );
  return op;
})();

function codeSection(bodies: number[][]): number[] {
  const parts: number[] = [bodies.length];
  for (const body of bodies) parts.push(...leb(body.length), ...body);
  return section(10, parts);
}

function wasmModule(): Uint8Array | null {
  try {
    const type = section(1, [
      0x02,
      0x60,
      0x03,
      0x7f,
      0x7f,
      0x7f,
      0x01,
      0x7c,
      0x60,
      0x06,
      0x7f,
      0x7f,
      0x7f,
      0x7f,
      0x7f,
      0x7f,
      0x00,
    ]);
    const func = section(3, [0x02, 0x00, 0x01]);
    const memory = section(5, [0x01, 0x00, 0x01]);
    const dotName = [...Buffer.from("dot")];
    const gemmName = [...Buffer.from("gemm")];
    const memName = [...Buffer.from("mem")];
    const exports = section(7, [
      0x03,
      ...leb(dotName.length),
      ...dotName,
      0x00,
      0x00,
      ...leb(gemmName.length),
      ...gemmName,
      0x00,
      0x01,
      ...leb(memName.length),
      ...memName,
      0x02,
      0x00,
    ]);
    // locals for gemm: r, c, k i32 and sum f64. Declared at the front of the body.
    const gemmLocals = [0x02, 0x03, 0x7f, 0x01, 0x7c];
    const code = codeSection([dotBody, [...gemmLocals, ...gemmBody]]);
    const bytes = flat([[0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00], type, func, memory, exports, code]);
    return new Uint8Array(bytes);
  } catch {
    return null;
  }
}

type WasmExports = {
  dot(a: number, b: number, n: number): number;
  gemm(a: number, b: number, out: number, rows: number, inner: number, cols: number): void;
  mem: WebAssembly.Memory;
};

function loadWasm(): NumericPort | null {
  const bytes = wasmModule();
  if (!bytes) return null;
  try {
    const instance = new WebAssembly.Instance(new WebAssembly.Module(bytes as BufferSource));
    const exp = instance.exports as unknown as WasmExports;
    const fit = (bytesNeeded: number) => {
      const page = 65536;
      const have = exp.mem.buffer.byteLength / page;
      const need = Math.ceil(bytesNeeded / page);
      if (need > have) exp.mem.grow(need - have);
    };
    return {
      name: "wasm",
      dot(left, right) {
        const n = left.length;
        fit(n * 16);
        const view = new Float64Array(exp.mem.buffer);
        view.set(left, 0);
        view.set(right, n);
        return exp.dot(0, n * 8, n);
      },
      gemm(left, right) {
        const rows = left.length;
        const inner = left[0]?.length ?? 0;
        const cols = right[0]?.length ?? 0;
        const aN = rows * inner;
        const bN = inner * cols;
        const oN = rows * cols;
        fit((aN + bN + oN) * 8);
        const view = new Float64Array(exp.mem.buffer);
        let at = 0;
        for (const row of left) {
          view.set(row, at);
          at += row.length;
        }
        const bAt = at;
        for (const row of right) {
          view.set(row, at);
          at += row.length;
        }
        const oAt = at;
        exp.gemm(0, bAt * 8, oAt * 8, rows, inner, cols);
        const fresh = new Float64Array(exp.mem.buffer);
        const out: Float64Array[] = [];
        for (let r = 0; r < rows; r++) out.push(fresh.slice(oAt + r * cols, oAt + (r + 1) * cols));
        return out;
      },
      silu,
      rmsnorm,
    };
  } catch {
    return null;
  }
}

export const wasmPort: NumericPort | null = loadWasm();

export function port(): NumericPort {
  return wasmPort ?? jsPort;
}

export function portsMatch(left: Float64Array, right: Float64Array): boolean {
  if (!wasmPort) return false;
  const a = jsPort.dot(left, right);
  const b = wasmPort.dot(left, right);
  return a === b || Math.abs(a - b) <= Math.abs(a) * 1e-12;
}

export { MAX_SAFE };
