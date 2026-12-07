import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import { describe, it } from "node:test";
import { fileURLToPath } from "node:url";
import { BENCH_SOURCE, GRAD_SOURCE, LOAD_SOURCE, STACK_SOURCE } from "./autograd.ts";
import { decodeBundle } from "./checkpoint.ts";
import { TRAIN_SOURCE } from "./llm.ts";
import { emitNative, nativeLoweringError } from "./nemit.ts";
import { runAegis } from "./vm.ts";

const here = dirname(fileURLToPath(import.meta.url));
const alice = readFileSync(join(here, "corpus/alice.txt"), "utf8");

function compile(source: string, flags: string[]): string {
  const code = emitNative(source);
  assert.ok(code, nativeLoweringError() || "no native lowering");
  const dir = mkdtempSync(join(tmpdir(), "aegis-stack-"));
  const file = join(dir, "prog.c");
  const bin = join(dir, "prog");
  writeFileSync(file, code);
  execFileSync("gcc", [...flags, "-std=c11", "-o", bin, file, "-lm"], { stdio: "pipe" });
  return bin;
}

function run(bin: string, root: string) {
  const started = performance.now();
  const ran = spawnSync(bin, [root, "1000000"], { encoding: "utf8" });
  return {
    wall: performance.now() - started,
    status: ran.status,
    lines: (ran.stdout ?? "").split("\n").filter((line) => line.length > 0),
    stderr: ran.stderr ?? "",
  };
}

function quad(lines: string[], tag: string) {
  const at = lines.indexOf(tag);
  assert.ok(at >= 0, lines.join(" | "));
  const loss0 = Number(lines[at + 1]);
  const mid = Number(lines[at + 2]);
  const ms = Number(lines[at + 3]);
  const end = Number(lines[at + 4]);
  assert.ok([loss0, mid, ms, end].every(Number.isFinite), lines.slice(at, at + 5).join(" | "));
  return { loss0, mid, ms, end };
}

describe("autograd tape", () => {
  it("checks every transformer op by finite differences", () => {
    const bin = compile(GRAD_SOURCE, ["-O2", "-fopenmp"]);
    const dir = mkdtempSync(join(tmpdir(), "aegis-grad-"));
    const ran = run(bin, dir);
    assert.equal(ran.status, 0, ran.stderr);
    assert.equal(ran.lines[0], "grad");
    const names = ["gemm A", "gemm B", "add", "mul", "gelu", "silu", "rms x", "rms w", "softmax", "attn", "embed", "ce", "transpose"];
    const errors = names.map((name, i) => {
      const err = Number(ran.lines[i + 1]);
      assert.ok(Number.isFinite(err) && err < 1e-3, `${name} error ${ran.lines[i + 1]}`);
      return `${name} ${err.toExponential(2)}`;
    });
    const mass = Number(ran.lines[names.length + 1]);
    assert.ok(mass > 0.1, `gradient mass ${mass}`);
    const code = emitNative(GRAD_SOURCE);
    assert.ok(code?.includes("f_gemm_at_add"));
    assert.ok(code?.includes("#pragma omp parallel for"));
    console.log(errors.join("\n"));
    console.log(`gradient mass ${mass.toFixed(3)}`);
  });

  it("keeps the pool, the clock, and the checkpoint behind the same seals", () => {
    const round = compile(
      `
permit files
permit clock
let x = alloc(4)
let b = buf(x)
b[0] = 1.5
b[1] = -2
b[2] = 3.25
b[3] = 0.5
bind(x, "w")
mark()
let a = alloc(8)
let g = grad(a)
g[0] = 5
rewind()
let c = alloc(8)
say c
let gc = grad(c)
say gc[0]
saveBundle("w.agwt")
b[0] = 9
loadBundle("w.agwt")
say b[0]
say b[1]
say b[3]
say clock()
`,
      ["-O2"],
    );
    const dir = mkdtempSync(join(tmpdir(), "aegis-pool-"));
    const ran = run(round, dir);
    assert.equal(ran.status, 0, ran.stderr);
    assert.deepEqual(ran.lines.slice(0, 5), ["1", "0", "1.5", "-2", "0.5"]);
    assert.ok(Number(ran.lines[5]) > 0);
    const bundle = decodeBundle(new Uint8Array(readFileSync(join(dir, "w.agwt"))));
    assert.equal(bundle.length, 1);
    assert.equal(bundle[0].name, "w");
    assert.equal(bundle[0].tensor.dtype, "f32");
    assert.deepEqual(Array.from(bundle[0].tensor.storage as Float32Array), [1.5, -2, 3.25, 0.5]);
    const host = spawnSync(round, [], { encoding: "utf8" });
    assert.notEqual(host.status, 0);
    assert.match(host.stderr, /sealed by the host/);
    const sealed = runAegis(
      `let x = alloc(2)\nlet b = buf(x)\nb[0] = 1\nb[1] = 2\nbind(x, "w")\nmark()\nsaveBundle("w.agwt")`,
      "native",
    );
    assert.equal(sealed.ok, false);
    assert.match(sealed.error?.message ?? "", /permit files/);
    const escape = compile(
      `permit files\nlet x = alloc(2)\nlet b = buf(x)\nb[0] = 1\nb[1] = 2\nbind(x, "w")\nmark()\nsaveBundle("../w.agwt")`,
      ["-O2"],
    );
    const fled = run(escape, dir);
    assert.notEqual(fled.status, 0);
    assert.match(fled.stderr, /escapes the file root/);
    const clock = runAegis(`say clock()`, "native");
    assert.equal(clock.ok, false);
    assert.match(clock.error?.message ?? "", /permit clock/);
  });

  it("trains a stack, reloads the bundle, and times the tape against the hand backward", { timeout: 180_000 }, () => {
    assert.ok(alice.length > 800);
    const trainDir = mkdtempSync(join(tmpdir(), "aegis-alice-"));
    writeFileSync(join(trainDir, "corpus.txt"), `${alice.trim()}\n`.repeat(4));
    const stackBin = compile(STACK_SOURCE, ["-O3", "-fopenmp"]);
    const stack = run(stackBin, trainDir);
    assert.equal(stack.status, 0, stack.stderr);
    const l1 = quad(stack.lines, "L1");
    const l2 = quad(stack.lines, "L2");
    const l4 = quad(stack.lines, "L4");
    for (const [name, row] of [["L1", l1], ["L2", l2], ["L4", l4]] as const) {
      assert.ok(row.mid < row.loss0, `${name} did not fall by step 10`);
      assert.ok(row.end < row.loss0 * 0.97, `${name} ${row.loss0} -> ${row.end}`);
      assert.ok(row.ms > 0);
    }
    const resumeAt = stack.lines.indexOf("resume");
    const sample = stack.lines[resumeAt - 1] ?? "";
    assert.ok(sample.length > 0);
    assert.equal(sample.includes("\n"), false);
    const saved = Number(stack.lines[resumeAt + 1]);
    const e0 = Number(stack.lines[resumeAt + 2]);
    const scrambled = Number(stack.lines[resumeAt + 3]);
    const loaded = Number(stack.lines[resumeAt + 4]);
    const later = Number(stack.lines[resumeAt + 5]);
    const vocab = Number(stack.lines[resumeAt + 6]);
    assert.ok(Math.abs(loaded - saved) < 1e-4, `${loaded} vs ${saved}`);
    assert.ok(scrambled > saved + 0.3, `scramble ${scrambled} vs ${saved}`);
    assert.ok(later < saved, `resume ${saved} -> ${later}`);
    assert.ok(vocab > 256);
    const entries = decodeBundle(new Uint8Array(readFileSync(join(trainDir, "model.agwt"))));
    assert.equal(entries.length, 34);
    const embed = entries.find((entry) => entry.name === "E");
    assert.ok(embed);
    assert.equal(embed.tensor.dtype, "f32");
    assert.equal(embed.tensor.shape[0], vocab * 16);
    assert.ok(Math.abs((embed.tensor.storage as Float32Array)[0] - e0) < 1e-5);
    const loadBin = compile(LOAD_SOURCE, ["-O3", "-fopenmp"]);
    const fresh = run(loadBin, trainDir);
    assert.equal(fresh.status, 0, fresh.stderr);
    const freshLoss = Number(fresh.lines[0]);
    const freshE0 = Number(fresh.lines[1]);
    const freshLater = Number(fresh.lines[2]);
    const freshV = Number(fresh.lines[3]);
    assert.ok(Math.abs(freshLoss - saved) < 1e-4, `${freshLoss} vs ${saved}`);
    assert.ok(Math.abs(freshE0 - e0) < 1e-5);
    assert.ok(freshLater < saved, `fresh resume ${saved} -> ${freshLater}`);
    assert.equal(freshV, vocab);

    const toy = mkdtempSync(join(tmpdir(), "aegis-tobe-"));
    writeFileSync(join(toy, "corpus.txt"), "to be or not to be\n".repeat(12));
    const benchBin = compile(BENCH_SOURCE, ["-O3", "-fopenmp"]);
    const handBin = compile(TRAIN_SOURCE, ["-O3", "-fopenmp"]);
    const bench = run(benchBin, toy);
    const hand = run(handBin, toy);
    assert.equal(bench.status, 0, bench.stderr);
    assert.equal(hand.status, 0, hand.stderr);
    const tape = quad(bench.lines, "bench");
    const hand0 = Number(hand.lines[0]);
    const hand1 = Number(hand.lines[1]);
    assert.ok(Math.abs(tape.loss0 - hand0) < 1e-4, `${tape.loss0} vs ${hand0}`);
    assert.ok(tape.end < tape.loss0 * 0.7, `tape ${tape.loss0} -> ${tape.end}`);
    assert.ok(hand1 < hand0 * 0.7, `hand ${hand0} -> ${hand1}`);
    console.log(
      [
        `L1 ${l1.loss0.toFixed(3)} -> ${l1.mid.toFixed(3)} -> ${l1.end.toFixed(3)}  ${(l1.ms / 30).toFixed(3)} ms/step`,
        `L2 ${l2.loss0.toFixed(3)} -> ${l2.mid.toFixed(3)} -> ${l2.end.toFixed(3)}  ${(l2.ms / 30).toFixed(3)} ms/step`,
        `L4 ${l4.loss0.toFixed(3)} -> ${l4.mid.toFixed(3)} -> ${l4.end.toFixed(3)}  ${(l4.ms / 30).toFixed(3)} ms/step`,
        `sample ${JSON.stringify(sample)}`,
        `resume saved ${saved.toFixed(3)} scrambled ${scrambled.toFixed(3)} loaded ${loaded.toFixed(3)} later ${later.toFixed(3)} fresh ${freshLater.toFixed(3)} V ${vocab}`,
        `toy tape ${tape.loss0.toFixed(3)} -> ${tape.end.toFixed(3)} in ${tape.ms.toFixed(2)} ms  hand ${hand0.toFixed(3)} -> ${hand1.toFixed(3)} wall tape ${bench.wall.toFixed(1)} ms hand ${hand.wall.toFixed(1)} ms`,
      ].join("\n"),
    );
  });
});
