import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { TRAIN_SOURCE } from "./llm.ts";
import { compilerSource, emitNative, emitNativeSeed, emitSelf } from "./selfhost.ts";
import { runAegis } from "./vm.ts";

const GEMM = `
permit steps 100000000
permit range 10000000
fn gemm(a, b, c, rows, inner, cols) {
  guard len(a) >= rows * inner
  guard len(b) >= inner * cols
  guard len(c) >= rows * cols
  for i in range(0, rows) {
    for j in range(0, cols) {
      let s = 0
      for k in range(0, inner) {
        s = s + a[i * inner + k] * b[k * cols + j]
      }
      c[i * cols + j] = s
    }
  }
}
let n = 64
let a = zeros([n * n], "f64")
let b = zeros([n * n], "f64")
let c = zeros([n * n], "f64")
for i in range(0, n * n) {
  a[i] = i % 17
  b[i] = i % 13
}
for r in range(0, 8) {
  gemm(a, b, c, n, n, n)
}
say c[0]
`;

describe("self-hosted compiler", () => {
  it("reaches a fixed point and matches the bootstrap emitter", { timeout: 120_000 }, () => {
    const source = compilerSource();
    const stage1 = emitNativeSeed(source);
    assert.ok(stage1);
    const warmed = emitSelf("say 1\n");
    assert.equal(warmed, emitNativeSeed("say 1\n"));
    const stage2 = emitSelf(source);
    assert.equal(stage2, stage1);
    const trainSeed = emitNativeSeed(TRAIN_SOURCE);
    const trainSelf = emitNative(TRAIN_SOURCE);
    assert.equal(trainSelf, trainSeed);
    const seedStart = performance.now();
    emitNativeSeed(TRAIN_SOURCE);
    const seedMs = performance.now() - seedStart;
    const selfStart = performance.now();
    emitSelf(TRAIN_SOURCE);
    const selfMs = performance.now() - selfStart;
    const code = emitSelf(GEMM);
    assert.equal(code, emitNativeSeed(GEMM));
    assert.ok(code?.includes("v_a.d["));
    assert.ok(code?.includes("#pragma omp parallel for"));
    const dir = mkdtempSync(join(tmpdir(), "aegis-self-gemm-"));
    const file = join(dir, "g.c");
    const bin = join(dir, "g");
    writeFileSync(file, code ?? "");
    execFileSync("gcc", ["-O3", "-fopenmp", "-std=c11", "-o", bin, file, "-lm"], { stdio: "pipe" });
    const run = spawnSync(bin, [], { encoding: "utf8" });
    assert.equal(run.status, 0, run.stderr);
    const started = performance.now();
    const again = spawnSync(bin, [], { encoding: "utf8" });
    const runMs = performance.now() - started;
    assert.equal(again.stdout, run.stdout);
    const closed = runAegis(`let n = 1\nlet f = fn() { return n }\nsay f()`);
    assert.equal(closed.ok, true);
    assert.equal(closed.core?.engine, "js");
    console.log(
      `compile train seed ${seedMs.toFixed(1)} ms  self-hosted ${selfMs.toFixed(1)} ms  gemm run ${runMs.toFixed(2)} ms  fixed point identical`,
    );
  });
});
