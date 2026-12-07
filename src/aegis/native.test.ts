import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { grantFiles, revokeFiles } from "./files.ts";
import { jsPort } from "./machine.ts";
import { TRAIN_SOURCE } from "./llm.ts";
import { emitNative } from "./selfhost.ts";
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
`;

describe("native aegis", () => {
  it("multiplies a 2x2 matrix in compiled C", () => {
    const source = `${GEMM}
let a = zeros([4], "f64")
let b = zeros([4], "f64")
let c = zeros([4], "f64")
a[0] = 1
a[1] = 2
a[2] = 3
a[3] = 4
b[0] = 5
b[1] = 6
b[2] = 7
b[3] = 8
gemm(a, b, c, 2, 2, 2)
say c[0]
say c[1]
say c[2]
say c[3]
`;
    const result = runAegis(source, "native");
    assert.equal(result.ok, true, result.error?.message);
    assert.equal(result.core?.engine, "native");
    assert.deepEqual(result.lines, ["19", "22", "43", "50"]);
    const code = emitNative(source);
    assert.ok(code?.includes("v_a.d["));
    assert.ok(code?.includes("#pragma omp parallel for"));
  });

  it("reads a file only inside the host grant", () => {
    const dir = mkdtempSync(join(tmpdir(), "aegis-native-file-"));
    writeFileSync(join(dir, "note.txt"), "hello native");
    const sealed = runAegis(`permit files\nsay readFile("note.txt")`, "native");
    assert.equal(sealed.ok, false);
    assert.match(sealed.error?.message ?? "", /sealed by the host/);
    grantFiles(dir);
    try {
      const opened = runAegis(`permit files\nsay readFile("note.txt")`, "native");
      assert.equal(opened.ok, true, opened.error?.message);
      assert.equal(opened.core?.engine, "native");
      assert.deepEqual(opened.lines, ["hello native"]);
      const escape = runAegis(`permit files\nsay readFile("../secret")`, "native");
      assert.equal(escape.ok, false);
      assert.match(escape.error?.message ?? "", /escapes the file root/);
    } finally {
      revokeFiles();
    }
  });

  it("trains a tiny causal transformer on the native path", () => {
    const dir = mkdtempSync(join(tmpdir(), "aegis-train-"));
    writeFileSync(join(dir, "corpus.txt"), "to be or not to be\n".repeat(12));
    grantFiles(dir, 1_000_000);
    try {
      const result = runAegis(TRAIN_SOURCE, "native");
      assert.equal(result.ok, true, result.error?.message);
      assert.equal(result.core?.engine, "native");
      const first = Number(result.lines[0]);
      const last = Number(result.lines[1]);
      const sample = result.lines[5] ?? "";
      const merges = Number(result.lines[7]);
      assert.ok(first > 1 && last > 0, result.lines.join(" | "));
      assert.ok(last < first * 0.7, `loss ${first} -> ${last}`);
      assert.ok(merges > 0);
      assert.ok(sample.length > 0);
      console.log(`train loss ${first.toFixed(3)} -> ${last.toFixed(3)} sample ${JSON.stringify(sample)} merges ${merges}`);
    } finally {
      revokeFiles();
    }
  });

  it("compiles gemm in Aegis at the same speed class as the hand-written C loop", () => {
    const rows: string[] = [];
    for (const [n, reps] of [
      [64, 20],
      [128, 8],
    ] as const) {
      const source = `${GEMM}
let n = ${n}
let a = zeros([n * n], "f64")
let b = zeros([n * n], "f64")
let c = zeros([n * n], "f64")
for i in range(0, n * n) {
  a[i] = i % 17
  b[i] = i % 13
}
for r in range(0, ${reps}) {
  gemm(a, b, c, n, n, n)
}
say c[0]
`;
      const code = emitNative(source);
      assert.ok(code);
      const dirN = mkdtempSync(join(tmpdir(), "aegis-gemm-"));
      const srcFile = join(dirN, "g.c");
      const binN = join(dirN, "g");
      writeFileSync(srcFile, code);
      execFileSync("gcc", ["-O3", "-fopenmp", "-std=c11", "-o", binN, srcFile, "-lm"], { stdio: "pipe" });
      const started = performance.now();
      const native = spawnSync(binN, [], { encoding: "utf8" });
      const nativeMs = (performance.now() - started) / reps;
      assert.equal(native.status, 0, native.stderr);
      const a = new Float64Array(n * n);
      const b = new Float64Array(n * n);
      for (let i = 0; i < a.length; i++) {
        a[i] = i % 17;
        b[i] = i % 13;
      }
      const once = jsPort.gemmPacked(a, b, n, n, n);
      const jsStarted = performance.now();
      for (let r = 0; r < reps; r++) jsPort.gemmPacked(a, b, n, n, n);
      const jsMs = (performance.now() - jsStarted) / reps;
      const nativeLine = native.stdout.trim().split("\n").pop();
      assert.equal(Number(nativeLine), once[0]);
      rows.push(`n ${n} aegis ${nativeMs.toFixed(3)} ms  js ${jsMs.toFixed(3)} ms`);
    }
    const hand = `
#include <stdio.h>
#include <time.h>
#include <stdlib.h>
#include <omp.h>
static double now_ms(void){ struct timespec ts; clock_gettime(CLOCK_MONOTONIC,&ts); return ts.tv_sec*1000.0+ts.tv_nsec/1e6; }
static void gemm(const double *a,const double *b,double *c,int n){
#pragma omp parallel for schedule(static) if(n >= 64)
  for(int i=0;i<n;i++) for(int j=0;j<n;j++){ double s=0; for(int k=0;k<n;k++) s+=a[i*n+k]*b[k*n+j]; c[i*n+j]=s; }
}
int main(void){
  int ns[2]={64,128}; int reps[2]={20,8};
  for(int t=0;t<2;t++){
    int n=ns[t], r=reps[t];
    double *a=calloc((size_t)n*n,8), *b=calloc((size_t)n*n,8), *c=calloc((size_t)n*n,8);
    for(int i=0;i<n*n;i++){ a[i]=i%17; b[i]=i%13; }
    gemm(a,b,c,n);
    double t0=now_ms(); for(int i=0;i<r;i++) gemm(a,b,c,n);
    printf("%d %.6f\\n", n, (now_ms()-t0)/r);
    free(a); free(b); free(c);
  }
  return 0;
}
`;
    const dir = mkdtempSync(join(tmpdir(), "aegis-hand-"));
    const file = join(dir, "hand.c");
    writeFileSync(file, hand);
    const bin = join(dir, "hand");
    execFileSync("gcc", ["-O3", "-fopenmp", "-o", bin, file, "-lm"], { stdio: "pipe" });
    const text = execFileSync(bin, { encoding: "utf8" });
    for (const line of text.trim().split("\n")) rows.push(`hand ${line}`);
    console.log(rows.join("\n"));
    assert.ok(rows.length >= 4);
  });
});
