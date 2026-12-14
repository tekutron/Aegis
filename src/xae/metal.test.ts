import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { compileMachine, runKernel } from "./hw/machine.ts";
import { checkMsl, inferenceLibrary } from "./hw/metal.ts";
import { jsGemmF32, jsGelu, jsRmsnorm, jsSilu, jsSoftmax } from "./numeric.ts";

function inferBin(): string {
  const dir = mkdtempSync(join(tmpdir(), "xae-metal-"));
  const bin = join(dir, "xae-infer");
  const root = join(process.cwd(), "src/xae/hw");
  execFileSync("gcc", ["-O2", "-o", bin, join(root, "metal_bench.c"), join(root, "metal_cpu.c"), join(root, "metal_fallback.c"), "-lm"], { stdio: "pipe" });
  return bin;
}

function field(text: string, name: string): number[] {
  const line = text.split("\n").find((item) => item.startsWith(name + " "));
  if (!line) throw new Error(`missing ${name}`);
  return line.split(" ").slice(1).map(Number);
}

describe("metal kernels", () => {
  it("matches the numeric reference on the CPU and checks the MSL text", () => {
    const bin = inferBin();
    const ran = execFileSync(bin, ["check"], { encoding: "utf8" });
    const gemm = field(ran, "gemm_f32");
    const want = jsGemmF32(new Float32Array([1, 2, 3, 4]), new Float32Array([5, 6, 7, 8]), 2, 2, 2);
    gemm.forEach((value, i) => assert.ok(Math.abs(value - want[i]) < 1e-5));
    const rms = field(ran, "rms");
    const rmsWant = jsRmsnorm(new Float64Array([3, 4]), new Float64Array([1, 1]), 1e-5);
    rms.forEach((value, i) => assert.ok(Math.abs(value - rmsWant[i]) < 1e-4));
    const soft = field(ran, "softmax");
    const softWant = jsSoftmax(new Float64Array([1, 1]));
    soft.forEach((value, i) => assert.ok(Math.abs(value - softWant[i]) < 1e-5));
    assert.equal(field(ran, "silu")[0], jsSilu(new Float64Array([0]))[0]);
    assert.ok(Math.abs(field(ran, "gelu")[0] - jsGelu(new Float64Array([0]))[0]) < 1e-6);
    assert.deepEqual(field(ran, "map"), [1, field(ran, "map")[1], 1]);
    assert.equal(field(ran, "map")[1] % 4096, 0);
    assert.match(ran, /device cpu/);
    assert.equal(checkMsl(inferenceLibrary()), null);
    const bench = execFileSync(bin, ["bench"], { encoding: "utf8" });
    assert.match(bench, /device cpu/);
    assert.match(bench, /steps_per_s \d/);
  });

  it("lowers an integer kernel to MSL and runs it on the CPU", () => {
    const source = "fn add(a, b) {\n  return a + b\n}\n";
    const compiled = compileMachine(source, { target: "metal", box: false });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    assert.match(compiled.asm, /kernel void xae_add/);
    assert.match(compiled.asm, /rax = rax \+ slot\[/);
    assert.equal(checkMsl(`${compiled.asm}\n${inferenceLibrary()}`), null);
    const cpu = runKernel(source, "add", [2n, 3n]);
    const metal = runKernel(source, "add", [2n, 3n], { target: "metal" });
    assert.deepEqual(metal, cpu);
    assert.deepEqual(metal, { value: 5n });
    const calling = compileMachine("fn inc(n) {\n  return n + 1\n}\nfn use(n) {\n  return inc(n)\n}\n", { target: "metal", box: false });
    assert.equal(calling.ok, true);
    if (!calling.ok) return;
    assert.match(calling.asm, /CPU/);
  });
});
