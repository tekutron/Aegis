import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { decodeBundle, decodeCheckpoint, encodeBundle, encodeCheckpoint } from "./checkpoint.ts";
import { gemmPortFor, gpuGemmBatch } from "./gpu.ts";
import { allocDurableF64, copyStats, cpuGemmF32, inArena, jsPort, wasmPort } from "./machine.ts";
import { bf16BitsToF32, f16BitsToF32, f32ToBf16Bits, f32ToF16Bits, makeTensor } from "./tensor.ts";
import { initModel } from "./train.ts";

const numericC = fileURLToPath(new URL("./port/numeric.c", import.meta.url));

function fill(n: number, seed: number): Float64Array {
  const out = new Float64Array(n);
  for (let i = 0; i < n; i++) out[i] = ((i * seed) % 50 - 25) / 25;
  return out;
}

function rel(a: number, b: number): number {
  const scale = Math.max(1, Math.abs(a), Math.abs(b));
  return Math.abs(a - b) / scale;
}

function maxRel(a: ArrayLike<number>, b: ArrayLike<number>): number {
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, rel(a[i], b[i]));
  return worst;
}

describe("numeric ports", () => {
  it("matches js and wasm on packed kernels", () => {
    assert.ok(wasmPort);
    for (const n of [2, 8, 32, 64]) {
      const a = fill(n * n, 3);
      const b = fill(n * n, 5);
      const js = jsPort.gemmPacked(a, b, n, n, n);
      const wa = wasmPort.gemmPacked(a, b, n, n, n);
      assert.ok(maxRel(js, wa) < 1e-12, `gemm ${n}`);
    }
    const x = fill(32, 9);
    const w = fill(32, 4);
    assert.ok(maxRel(jsPort.rmsnorm(x, w, 1e-6), wasmPort.rmsnorm(x, w, 1e-6)) < 1e-9);
    assert.ok(maxRel(jsPort.silu(x), wasmPort.silu(x)) < 1e-9);
    assert.ok(maxRel(jsPort.gelu(x), wasmPort.gelu(x)) < 1e-9);
    assert.ok(maxRel(jsPort.softmax(x), wasmPort.softmax(x)) < 1e-9);
    for (const n of [4, 16, 32]) {
      const q = fill(n * n, 3);
      const k = fill(n * n, 5);
      const v = fill(n * n, 7);
      const js = jsPort.attention(q, k, v, n, n, n);
      const wa = wasmPort.attention(q, k, v, n, n, n);
      assert.ok(maxRel(js, wa) < 1e-9, `attention ${n}`);
    }
    const V = 6;
    const D = 4;
    const e1 = fill(V * D, 17);
    const o1 = fill(D * V, 13);
    const e2 = new Float64Array(e1);
    const o2 = new Float64Array(o1);
    const ids = Int32Array.from([0, 1, 2, 3, 1, 4, 2]);
    const lj = jsPort.step(e1, o1, ids, V, D, 0.2);
    const lw = wasmPort.step(e2, o2, ids, V, D, 0.2);
    assert.ok(rel(lj, lw) < 1e-9);
    assert.ok(maxRel(e1, e2) < 1e-9);
    assert.ok(maxRel(o1, o2) < 1e-9);
  });

  it("keeps model weights in the wasm arena and steps without copying them", () => {
    assert.ok(wasmPort);
    const model = initModel(8, 4);
    assert.equal(inArena(model.embed), true);
    assert.equal(inArena(model.out), true);
    const before = copyStats.stepCopy;
    const loss = wasmPort.step(model.embed, model.out, Int32Array.from([0, 1, 2, 1, 0]), 8, 4, 0.2);
    assert.equal(copyStats.stepCopy, before);
    assert.ok(Number.isFinite(loss));
    const a = allocDurableF64(16);
    const b = allocDurableF64(16);
    assert.ok(a && b);
    a.fill(1);
    b.fill(2);
    const dots = copyStats.dotCopy;
    assert.equal(wasmPort.dot(a, b), 32);
    assert.equal(copyStats.dotCopy, dots);
  });

  it("matches the C demo to the js kernels", () => {
    const dir = mkdtempSync(join(tmpdir(), "aegis-num-"));
    const bin = join(dir, "numeric");
    execFileSync("gcc", ["-O2", "-DAEGIS_DEMO", "-o", bin, numericC, "-lm"], { stdio: "pipe" });
    const parts = execFileSync(bin, { encoding: "utf8" }).trim().split(/\s+/).map(Number);
    assert.equal(parts[0], 32);
    assert.deepEqual(parts.slice(1, 5), [19, 22, 43, 50]);
    const silu = jsPort.silu(new Float64Array([1]))[0];
    const gelu = jsPort.gelu(new Float64Array([1]))[0];
    assert.ok(rel(parts[5], silu) < 1e-12);
    assert.ok(rel(parts[7], gelu) < 1e-12);
    assert.ok(rel(parts[8], 0.5) < 1e-12);
    const embed = new Float64Array(8);
    const out = new Float64Array(8);
    for (let i = 0; i < 8; i++) embed[i] = ((i * 17) % 100 - 50) / 500;
    for (let i = 0; i < 8; i++) out[i] = ((i * 13) % 100 - 50) / 500;
    const loss = jsPort.step(embed, out, Int32Array.from([0, 1, 2, 1]), 4, 2, 0.2);
    assert.ok(rel(parts[11], loss) < 1e-9);
    assert.ok(rel(parts[12], embed[0]) < 1e-9);
  });

  it("falls back when WebGPU is unavailable and keeps the batch interface", async () => {
    assert.equal(gemmPortFor(10, "off"), "cpu");
    assert.equal(gemmPortFor(10, "live"), "cpu");
    assert.equal(gemmPortFor(32 * 32 * 32, "live"), "webgpu");
    assert.equal(gemmPortFor(32 * 32 * 32, "off"), "cpu");
    const ran = await gpuGemmBatch(
      [
        { a: new Float32Array([1, 2, 3, 4]), b: new Float32Array([5, 6, 7, 8]), rows: 2, inner: 2, cols: 2 },
        { a: new Float32Array([1, 0, 0, 1]), b: new Float32Array([4, 5, 6, 7]), rows: 2, inner: 2, cols: 2 },
      ],
      { prefer: "cpu" },
    );
    assert.equal(ran.port, "cpu");
    assert.deepEqual([...ran.results[0]], [19, 22, 43, 50]);
    assert.deepEqual([...ran.results[1]], [4, 5, 6, 7]);
    const forced = await gpuGemmBatch(
      [{ a: new Float32Array([1, 2, 3, 4]), b: new Float32Array([5, 6, 7, 8]), rows: 2, inner: 2, cols: 2 }],
      { prefer: "webgpu" },
    );
    assert.equal(forced.port, "cpu");
    assert.deepEqual([...forced.results[0]], [...cpuGemmF32(new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8]), 2, 2, 2)]);
  });

  it("round-trips a checkpoint and a packed f16 tensor", () => {
    const model = initModel(5, 3);
    model.seen = 4;
    model.loss = 1.25;
    model.embed[0] = 0.5;
    const back = decodeCheckpoint(encodeCheckpoint(model));
    assert.equal(back.vocab, 5);
    assert.equal(back.dim, 3);
    assert.equal(back.seen, 4);
    assert.equal(back.loss, 1.25);
    assert.equal(back.embed[0], 0.5);
    assert.deepEqual([...back.out], [...model.out]);
    assert.throws(() => decodeCheckpoint(new Uint8Array([1, 2, 3, 4])));
    const tensor = makeTensor("f16", [2, 2], [1, -2.5, 0.5, 0]);
    const bundle = decodeBundle(encodeBundle([{ name: "w", tensor }]));
    assert.equal(bundle.length, 1);
    assert.equal(bundle[0].name, "w");
    assert.equal(bundle[0].tensor.dtype, "f16");
    assert.equal(f16BitsToF32(bundle[0].tensor.storage[0] as number), 1);
    assert.equal(f16BitsToF32(bundle[0].tensor.storage[1] as number), -2.5);
    assert.equal(f16BitsToF32(f32ToF16Bits(1)), 1);
    assert.equal(bf16BitsToF32(f32ToBf16Bits(-2.5)), -2.5);
    assert.throws(() => makeTensor("f64", [2, 2, 2, 2, 2], [1]));
  });

  it("reports js, wasm, and C timings for matmul and attention", () => {
    const native = wasmPort;
    assert.ok(native);
    const rows: string[] = [];
    const time = (fn: () => void, reps: number) => {
      fn();
      const t = performance.now();
      for (let i = 0; i < reps; i++) fn();
      return (performance.now() - t) / reps;
    };
    for (const [n, reps] of [
      [32, 20],
      [64, 8],
      [128, 3],
    ] as const) {
      const a = fill(n * n, 3);
      const b = fill(n * n, 5);
      const js = jsPort.gemmPacked(a, b, n, n, n);
      const wa = native.gemmPacked(a, b, n, n, n);
      assert.ok(maxRel(js, wa) < 1e-12);
      const jsMs = time(() => jsPort.gemmPacked(a, b, n, n, n), reps);
      const waMs = time(() => native.gemmPacked(a, b, n, n, n), reps);
      rows.push(`gemm ${n} js ${jsMs.toFixed(3)} ms  wasm ${waMs.toFixed(3)} ms`);
      assert.ok(jsMs > 0 && waMs > 0);
    }
    for (const [n, reps] of [
      [32, 10],
      [64, 4],
    ] as const) {
      const q = fill(n * n, 3);
      const k = fill(n * n, 5);
      const v = fill(n * n, 7);
      const jsMs = time(() => jsPort.attention(q, k, v, n, n, n), reps);
      const waMs = time(() => native.attention(q, k, v, n, n, n), reps);
      rows.push(`attn ${n} js ${jsMs.toFixed(3)} ms  wasm ${waMs.toFixed(3)} ms`);
      assert.ok(jsMs > 0 && waMs > 0);
    }
    const dir = mkdtempSync(join(tmpdir(), "aegis-bench-"));
    const bin = join(dir, "bench");
    execFileSync("gcc", ["-O2", "-DAEGIS_BENCH", "-o", bin, numericC, "-lm"], { stdio: "pipe" });
    const text = execFileSync(bin, { encoding: "utf8" });
    for (const line of text.trim().split("\n")) {
      const [kind, n, ms] = line.split(" ");
      rows.push(`${kind} ${n} c ${Number(ms).toFixed(3)} ms`);
      assert.ok(Number(ms) > 0);
    }
    console.log(rows.join("\n"));
  });
});
