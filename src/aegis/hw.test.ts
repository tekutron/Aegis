import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { spawnSync } from "node:child_process";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import type { Proposal } from "./hw/box.ts";
import { compileMachine, reference } from "./hw/machine.ts";

function execute(asm: string) {
  const dir = mkdtempSync(join(tmpdir(), "xae-hw-"));
  const file = join(dir, "prog.s");
  writeFileSync(file, asm);
  const bin = join(dir, "prog");
  execFileSync("gcc", ["-o", bin, file], { stdio: "pipe" });
  return spawnSync(bin, { encoding: "utf8" });
}

function linesOf(stdout: string): string[] {
  if (!stdout) return [];
  const lines = stdout.split("\n");
  if (lines[lines.length - 1] === "") lines.pop();
  return lines;
}

describe("x86-64 box", () => {
  const programs = [
    "fn id(n) {\n  return n + 0\n}\nsay id(4)\n",
    "fn id(n) {\n  return n * 1\n}\nsay id(9)\n",
    "fn id(n) {\n  return n - 0\n}\nsay id(6)\n",
    "say 2 + 3\n",
    "say 8 - 1\n",
    "fn add(a, b) {\n  return a + b\n}\nsay add(20, 22)\n",
    "fn abs(n) {\n  if n < 0 { return 0 - n }\n  return n\n}\nsay abs(5)\nsay abs(0 - 3)\n",
    "fn pick(n) {\n  if 1 < 2 { return n + 1 }\n  return n + 100\n}\nsay pick(3)\n",
    "fn f(n) {\n  if n < 0 { return 0 - n }\n  return n + 0\n}\nsay f(0 - 4)\nsay f(2)\n",
    "say 40 + 2\n",
    "say 20 / 3\nsay 20 % 3\nsay (0 - 7) / 2\n",
    "fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\nsay sum(10)\n",
  ];

  it("matches the reference interpreter, and the box only shortens", () => {
    let baseline = 0;
    let boxedInsns = 0;
    let committed = 0;
    let rolled = 0;
    for (const source of programs) {
      const ref = reference(source);
      const plain = compileMachine(source, { box: false });
      const boxed = compileMachine(source);
      assert.equal(plain.ok, true);
      assert.equal(boxed.ok, true);
      assert.ok("lines" in ref, source);
      if (!plain.ok || !boxed.ok || !("lines" in ref)) continue;
      const ran = execute(boxed.asm);
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ref.lines, source);
      baseline += plain.insns;
      boxedInsns += boxed.insns;
      committed += boxed.trace.filter((row) => row.path === "committed").length;
      rolled += boxed.trace.filter((row) => row.path === "rolled-back").length;
    }
    assert.ok(committed > 0);
    assert.equal(rolled, 0);
    assert.ok(boxedInsns < baseline);
  });

  it("rolls a lying proposal back to the deterministic program", () => {
    const source = "fn add(a, b) {\n  return a + b\n}\nsay add(20, 22)\nfn pick(n) {\n  if 1 < 2 { return n + 1 }\n  return n + 100\n}\nsay pick(3)\n";
    const liar = (): Proposal => ({ tag: "result", value: 1n });
    const compiled = compileMachine(source, { predict: liar });
    const ref = reference(source);
    assert.equal(compiled.ok, true);
    assert.ok("lines" in ref);
    if (!compiled.ok || !("lines" in ref)) return;
    const ran = execute(compiled.asm);
    assert.equal(ran.status, 0, ran.stderr);
    assert.deepEqual(linesOf(ran.stdout ?? ""), ref.lines);
    assert.ok(compiled.trace.some((row) => row.path === "rolled-back"));
    assert.equal(compiled.trace.some((row) => row.path === "committed"), false);
  });

  it("refuses programs outside the integer subset", () => {
    const refused = compileMachine("say \"no\"\n");
    assert.equal(refused.ok, false);
    const range = compileMachine("for i in range(3) { say i }\n");
    assert.equal(range.ok, false);
  });

  it("traps the 53-bit integer shield and division by zero", () => {
    const source = "fn mul(a, b) {\n  return a * b\n}\nsay mul(3037000500, 3037000500)\n";
    assert.deepEqual(reference(source), { error: "integer overflow" });
    const compiled = compileMachine(source, { box: false });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    const ran = execute(compiled.asm);
    assert.equal(ran.status, 1);
    assert.equal(ran.stdout, "");
    const wide = "fn f(n) {\n  return n + n\n}\nsay f(4503599627370496)\n";
    assert.deepEqual(reference(wide), { error: "integer overflow" });
    const wideAsm = compileMachine(wide, { box: false });
    assert.equal(wideAsm.ok, true);
    if (wideAsm.ok) assert.equal(execute(wideAsm.asm).status, 1);
    const zero = compileMachine("say 1 / 0\n", { box: false });
    assert.equal(zero.ok, true);
    if (zero.ok) {
      const divided = execute(zero.asm);
      assert.equal(divided.status, 1);
      assert.equal(divided.stdout, "");
    }
  });

  it("runs the same integer program on AArch64", () => {
    const source = "fn add(a, b) {\n  return a + b\n}\nsay add(20, 22)\nsay 20 / 3\n";
    const compiled = compileMachine(source, { target: "arm64" });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    const dir = mkdtempSync(join(tmpdir(), "xae-arm-"));
    const file = join(dir, "prog.s");
    writeFileSync(file, compiled.asm);
    const bin = join(dir, "prog");
    execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, file], { stdio: "pipe" });
    const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
    assert.equal(ran.status, 0, ran.stderr);
    assert.deepEqual(linesOf(ran.stdout ?? ""), ["42", "6"]);
  });

  it("emits a PTX function through the same box", () => {
    const compiled = compileMachine("fn add(a, b) {\n  return a + b\n}\n", { target: "ptx" });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    assert.match(compiled.asm, /add\.s64/);
    assert.match(compiled.asm, /trap;/);
    const liar = compileMachine("fn add(a, b) {\n  return a + b\n}\n", {
      target: "ptx",
      predict: () => ({ tag: "result", value: 1n }),
    });
    assert.equal(liar.ok, true);
    if (!liar.ok) return;
    assert.match(liar.asm, /add\.s64/);
    assert.ok(liar.trace.some((row) => row.path === "rolled-back"));
  });
});
