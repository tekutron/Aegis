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
    const loop = compileMachine("while 1 < 2 { say 1 }\n");
    assert.equal(loop.ok, false);
  });

  it("traps a signed overflow instead of wrapping", () => {
    const source = "fn mul(a, b) {\n  return a * b\n}\nsay mul(3037000500, 3037000500)\n";
    assert.deepEqual(reference(source), { error: "integer overflow" });
    const compiled = compileMachine(source, { box: false });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    const ran = execute(compiled.asm);
    assert.equal(ran.status, 1);
    assert.equal(ran.stdout, "");
  });
});
