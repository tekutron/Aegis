import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import type { Proposal } from "./hw/box.ts";
import { resetBox, setBoxBytes } from "./hw/magic-box.ts";
import { cHeader, compileMachine, reference, runKernel } from "./hw/machine.ts";

const runtime = join(process.cwd(), "src/xae/hw/heap.c");

function linkAndRun(asm: string) {
  const dir = mkdtempSync(join(tmpdir(), "xae-hw-"));
  writeFileSync(join(dir, "prog.s"), asm);
  const bin = join(dir, "prog");
  execFileSync("gcc", ["-o", bin, join(dir, "prog.s"), runtime], { stdio: "pipe" });
  return spawnSync(bin, { encoding: "utf8" });
}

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
    "fn inc(n) {\n  return n + 1\n}\nfn go(n) {\n  let s = n\n  return inc(s)\n}\nsay go(41)\n",
    "fn s(n) {\n  let t = 0\n  for i in range(n) {\n    t = t + i\n  }\n  return t\n}\nsay s(10)\n",
    "fn boom() {\n  return 1 / 0\n}\nsay 0 and boom()\nsay 2 or boom()\nsay not 0\nsay true\nsay 3 and 8\n",
  ];

  it("matches the reference interpreter, and the box shortens the other programs", () => {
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
      const plainRan = execute(plain.asm);
      assert.equal(plainRan.status, 0, plainRan.stderr);
      assert.deepEqual(linesOf(plainRan.stdout ?? ""), ref.lines, source);
      if (!source.includes("while i < n")) {
        baseline += plain.insns;
        boxedInsns += boxed.insns;
      }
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
    const refused = compileMachine("say 1 is number\n");
    assert.equal(refused.ok, false);
    const range = compileMachine("for i in items { say i }\n");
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

  it("runs the integer subset on AArch64, including the shield", () => {
    const source = "fn s(n) {\n  let t = 0\n  for i in range(n) {\n    t = t + i\n  }\n  return t\n}\nsay s(10)\nsay 20 / 3\nsay (0 - 7) / 2\nsay 0 and 5\nsay not 0\n";
    const compiled = compileMachine(source, { target: "arm64", box: false });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    const dir = mkdtempSync(join(tmpdir(), "xae-arm-"));
    writeFileSync(join(dir, "prog.s"), compiled.asm);
    const bin = join(dir, "prog");
    execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s")], { stdio: "pipe" });
    const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
    assert.equal(ran.status, 0, ran.stderr);
    assert.deepEqual(linesOf(ran.stdout ?? ""), ["45", "6", "-3", "0", "1"]);
    const wide = compileMachine("fn f(n) {\n  return n + n\n}\nsay f(4503599627370496)\n", { target: "arm64", box: false });
    assert.equal(wide.ok, true);
    if (!wide.ok) return;
    const wideDir = mkdtempSync(join(tmpdir(), "xae-arm-"));
    writeFileSync(join(wideDir, "prog.s"), wide.asm);
    const wideBin = join(wideDir, "prog");
    execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", wideBin, join(wideDir, "prog.s")], { stdio: "pipe" });
    assert.equal(spawnSync("qemu-aarch64-static", [wideBin], { encoding: "utf8" }).status, 1);
  });

  it("skips the shield when the box has proved a constant", () => {
    const compiled = compileMachine("fn c() {\n  return 2 + 3\n}\nsay c()\n");
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    const start = compiled.asm.indexOf("xae_c:");
    const body = compiled.asm.slice(start, compiled.asm.indexOf("\nmain:"));
    assert.match(body, /movq \$5, %rax/);
    assert.doesNotMatch(body, /cmpq/);
    const ran = execute(compiled.asm);
    assert.equal(ran.status, 0, ran.stderr);
    assert.deepEqual(linesOf(ran.stdout ?? ""), ["5"]);
  });

  it("calls C, and C calls the compiled function", () => {
    const refused = compileMachine("extern fn twice(n)\nsay twice(1)\n");
    assert.equal(refused.ok, false);
    const source = "permit foreign\nextern fn twice(n)\nsay twice(21)\n";
    const compiled = compileMachine(source);
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    assert.match(compiled.asm, /\n {2}call twice\n/);
    const dir = mkdtempSync(join(tmpdir(), "xae-abi-"));
    writeFileSync(join(dir, "prog.s"), compiled.asm);
    writeFileSync(join(dir, "twice.c"), "#include <stdint.h>\nint64_t twice(int64_t n) { return n * 2; }\n");
    const bin = join(dir, "prog");
    execFileSync("gcc", ["-o", bin, join(dir, "prog.s"), join(dir, "twice.c")], { stdio: "pipe" });
    const ran = spawnSync(bin, { encoding: "utf8" });
    assert.equal(ran.status, 0, ran.stderr);
    assert.deepEqual(linesOf(ran.stdout ?? ""), ["42"]);

    const header = cHeader("fn add(a, b) {\n  return a + b\n}\n");
    const add = compileMachine("fn add(a, b) {\n  return a + b\n}\n");
    assert.equal(typeof header, "string");
    assert.equal(add.ok, true);
    if (typeof header !== "string" || !add.ok) return;
    const host = mkdtempSync(join(tmpdir(), "xae-host-"));
    assert.equal(add.asm.includes("\nmain:"), false);
    writeFileSync(join(host, "add.s"), add.asm);
    writeFileSync(join(host, "xae.h"), header);
    writeFileSync(join(host, "main.c"), '#include "xae.h"\n#include <stdio.h>\nint main(void) { printf("%ld\\n", (long)xae_add(20, 22)); return 0; }\n');
    const hostBin = join(host, "prog");
    execFileSync("gcc", ["-I", host, "-o", hostBin, join(host, "main.c"), join(host, "add.s")], { stdio: "pipe" });
    const hosted = spawnSync(hostBin, { encoding: "utf8" });
    assert.equal(hosted.status, 0, hosted.stderr);
    assert.deepEqual(linesOf(hosted.stdout ?? ""), ["42"]);
  });

  it("runs the kernel IR on the CPU", () => {
    const add = runKernel("fn add(a, b) {\n  return a + b\n}\n", "add", [20n, 22n]);
    assert.deepEqual(add, { value: 42n });
    const sum = runKernel(
      "fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\n",
      "sum",
      [10n],
    );
    assert.deepEqual(sum, { value: 45n });
    const divided = runKernel("fn q(n) {\n  return n / 0\n}\n", "q", [1n]);
    assert.deepEqual(divided, { error: "division by zero" });
    const counted = runKernel("fn s(n) {\n  let t = 0\n  for i in range(n) {\n    t = t + i\n  }\n  return t\n}\n", "s", [10n]);
    assert.deepEqual(counted, { value: 45n });
  });

  it("rejects an instruction proposal that drops a live store", () => {
    const source = "fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\nsay sum(10)\n";
    const compiled = compileMachine(source, {
      predict: (kind) => (kind === "expr" ? { tag: "insns", insns: [{ op: "imm", value: 0n }] } : null),
    });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    assert.ok(compiled.trace.some((row) => row.path === "rolled-back"));
    const dir = mkdtempSync(join(tmpdir(), "xae-store-"));
    const bin = join(dir, "prog");
    writeFileSync(join(dir, "prog.s"), compiled.asm);
    execFileSync("gcc", ["-o", bin, join(dir, "prog.s")], { stdio: "pipe" });
    const ran = spawnSync(bin, { encoding: "utf8", timeout: 2000 });
    assert.equal(ran.status, 0, ran.stderr);
    assert.deepEqual(linesOf(ran.stdout ?? ""), ["45"]);
  });

  it("runs records, vectors, and strings on both CPUs", () => {
    const programs = [
      'say "hello"\n',
      'say "a" + "b"\n',
      'say "n " + 4\n',
      'say len("hi")\n',
      'say "ab"[-1]\n',
      "let v = vec [1, 2, 3]\nsay v[1]\nv[0] = 9\nsay v\nsay v + 1\n",
      'let s = seal {a: 1, b: "z"}\nsay s\nsay s.b\ns.a = 5\nsay s.a\n',
      "fn first(v) {\n  return v[0]\n}\nsay first(vec [4, 5])\n",
      'say vec [1, 2] == vec [1, 2]\n',
    ];
    for (const source of programs) {
      const ref = reference(source);
      const x64 = compileMachine(source);
      const arm = compileMachine(source, { target: "arm64", box: false });
      assert.equal(x64.ok, true, source);
      assert.equal(arm.ok, true, source);
      assert.ok("lines" in ref, source);
      if (!x64.ok || !arm.ok || !("lines" in ref)) continue;
      const ran = linkAndRun(x64.asm);
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ref.lines, source);
      const dir = mkdtempSync(join(tmpdir(), "xae-arm-val-"));
      writeFileSync(join(dir, "prog.s"), arm.asm);
      const bin = join(dir, "prog");
      execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s"), runtime], { stdio: "pipe" });
      const qemu = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
      assert.equal(qemu.status, 0, qemu.stderr);
      assert.deepEqual(linesOf(qemu.stdout ?? ""), ref.lines, source);
    }
    const missing = reference('let s = seal {a: 1}\nsay s.b\n');
    assert.deepEqual(missing, { error: "no field 'b' on this seal" });
    const kernel = runKernel("fn first() {\n  let v = vec [4, 5]\n  return v[0]\n}\n", "first", []);
    assert.deepEqual(kernel, { value: 4n });
    const integer = compileMachine("fn id(n) {\n  return n + 1\n}\nsay id(4)\n");
    assert.equal(integer.ok, true);
    if (integer.ok) assert.equal(integer.asm.includes("xaert_"), false);
  });

  it("guards and counts with a runtime range step", () => {
    const pass = "fn f(n) {\n  guard n > 0 : \"need n\"\n  return n\n}\nsay f(4)\n";
    const step = "fn s(n, step) {\n  let t = 0\n  for i in range(0, n, step) {\n    t = t + i\n  }\n  return t\n}\nsay s(10, 2)\nsay s(5, 0 - 1)\n";
    for (const source of [pass, step]) {
      const ref = reference(source);
      const x64 = compileMachine(source, { box: false });
      const arm = compileMachine(source, { target: "arm64", box: false });
      assert.equal(x64.ok, true);
      assert.equal(arm.ok, true);
      assert.ok("lines" in ref);
      if (!x64.ok || !arm.ok || !("lines" in ref)) continue;
      const ran = linkAndRun(x64.asm);
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ref.lines);
      const dir = mkdtempSync(join(tmpdir(), "xae-arm-gr-"));
      writeFileSync(join(dir, "prog.s"), arm.asm);
      const bin = join(dir, "prog");
      execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s"), runtime], { stdio: "pipe" });
      const qemu = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
      assert.equal(qemu.status, 0, qemu.stderr);
      assert.deepEqual(linesOf(qemu.stdout ?? ""), ref.lines);
    }
    assert.deepEqual(reference("fn f(n) {\n  guard n > 0\n  return n\n}\nsay f(0)\n"), { error: "guard failed" });
    const breach = compileMachine("fn f(n) {\n  guard n > 0 : \"need n\"\n  return n\n}\nsay f(0)\n", { box: false });
    assert.equal(breach.ok, true);
    if (breach.ok) {
      const ran = linkAndRun(breach.asm);
      assert.equal(ran.status, 1);
      assert.match(ran.stderr ?? "", /need n/);
    }
    assert.deepEqual(reference("fn s(step) {\n  let t = 0\n  for i in range(0, 4, step) {\n    t = t + 1\n  }\n  return t\n}\nsay s(0)\n"), { error: "range() step cannot be 0" });
    assert.deepEqual(runKernel("fn s(n, step) {\n  let t = 0\n  for i in range(0, n, step) {\n    t = t + i\n  }\n  return t\n}\n", "s", [10n, 2n]), { value: 20n });
  });

  it("reclaims a list that dies at the end of a loop", () => {
    const source = "fn go(n) {\n  let i = 0\n  let last = 0\n  while i < n {\n    let v = [i]\n    last = v[0]\n    i = i + 1\n  }\n  return last\n}\nsay go(40000)\n";
    assert.deepEqual(reference(source.replace("40000", "3")), { lines: ["2"] });
    for (const target of [undefined, "arm64"] as const) {
      const compiled = compileMachine(source, { box: false, target });
      assert.equal(compiled.ok, true);
      if (!compiled.ok) continue;
      const dir = mkdtempSync(join(tmpdir(), "xae-list-"));
      writeFileSync(join(dir, "prog.s"), compiled.asm);
      const bin = join(dir, "prog");
      if (target === "arm64") {
        execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s"), runtime], { stdio: "pipe" });
        const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
        assert.equal(ran.status, 0, ran.stderr);
        assert.equal((ran.stdout ?? "").trim(), "39999");
      } else {
        const ran = linkAndRun(compiled.asm);
        assert.equal(ran.status, 0, ran.stderr);
        assert.equal((ran.stdout ?? "").trim(), "39999");
      }
    }
  });

  it("reclaims a vector that dies at the end of a loop", () => {
    const source = "fn go(n) {\n  let i = 0\n  let last = 0\n  while i < n {\n    let v = vec [i]\n    last = v[0]\n    i = i + 1\n  }\n  return last\n}\nsay go(40000)\n";
    assert.deepEqual(reference(source.replace("40000", "3")), { lines: ["2"] });
    for (const target of [undefined, "arm64"] as const) {
      const compiled = compileMachine(source, { box: false, target });
      assert.equal(compiled.ok, true);
      if (!compiled.ok) continue;
      const dir = mkdtempSync(join(tmpdir(), "xae-heap-"));
      writeFileSync(join(dir, "prog.s"), compiled.asm);
      const bin = join(dir, "prog");
      if (target === "arm64") {
        execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s"), runtime], { stdio: "pipe" });
        const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
        assert.equal(ran.status, 0, ran.stderr);
        assert.equal((ran.stdout ?? "").trim(), "39999");
      } else {
        const ran = linkAndRun(compiled.asm);
        assert.equal(ran.status, 0, ran.stderr);
        assert.equal((ran.stdout ?? "").trim(), "39999");
      }
    }
  });

  it("keeps a recursive argument live across the call", () => {
    const source = "fn fib(n) {\n  if n < 2 { return n }\n  return fib(n - 1) + fib(n - 2)\n}\nsay fib(0)\nsay fib(1)\nsay fib(2)\nsay fib(10)\n";
    const ref = reference(source);
    assert.deepEqual(ref, { lines: ["0", "1", "1", "55"] });
    for (const target of [undefined, "arm64"] as const) {
      const compiled = compileMachine(source, { box: false, target });
      assert.equal(compiled.ok, true);
      if (!compiled.ok) continue;
      const dir = mkdtempSync(join(tmpdir(), "xae-fib-"));
      writeFileSync(join(dir, "prog.s"), compiled.asm);
      const bin = join(dir, "prog");
      if (target === "arm64") {
        execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s")], { stdio: "pipe" });
        const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
        assert.equal(ran.status, 0, ran.stderr);
        assert.deepEqual(linesOf(ran.stdout ?? ""), ["0", "1", "1", "55"]);
      } else {
        const ran = execute(compiled.asm);
        assert.equal(ran.status, 0, ran.stderr);
        assert.deepEqual(linesOf(ran.stdout ?? ""), ["0", "1", "1", "55"]);
      }
    }
    const deep = compileMachine("fn fib(n) {\n  if n < 2 { return n }\n  return fib(n - 1) + fib(n - 2)\n}\nsay fib(32)\n", { box: false });
    assert.equal(deep.ok, true);
    if (deep.ok) {
      const ran = execute(deep.asm);
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ["2178309"]);
    }
  });

  it("sums a runtime bound, and a lying loop proposal is rolled back", () => {
    const source = "fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\nsay sum(10)\nsay sum(0)\nsay sum(0 - 3)\nsay sum(11)\n";
    const ref = reference(source);
    assert.deepEqual(ref, { lines: ["45", "0", "0", "55"] });
    const plain = compileMachine(source, { box: false });
    const boxed = compileMachine(source);
    assert.equal(plain.ok, true);
    assert.equal(boxed.ok, true);
    if (plain.ok) {
      const ran = execute(plain.asm);
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ["45", "0", "0", "55"]);
    }
    if (boxed.ok) {
      const ran = execute(boxed.asm);
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ["45", "0", "0", "55"]);
    }
    const arm = compileMachine(source, { target: "arm64" });
    assert.equal(arm.ok, true);
    if (arm.ok) {
      const dir = mkdtempSync(join(tmpdir(), "xae-sum-"));
      writeFileSync(join(dir, "prog.s"), arm.asm);
      const bin = join(dir, "prog");
      execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s")], { stdio: "pipe" });
      const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ["45", "0", "0", "55"]);
    }
    const liar = compileMachine(source, { predict: () => ({ tag: "insns", insns: [{ op: "imm", value: 1n }] }) });
    assert.equal(liar.ok, true);
    if (liar.ok) {
      const ran = execute(liar.asm);
      assert.equal(ran.status, 0, ran.stderr);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ["45", "0", "0", "55"]);
      assert.ok(liar.trace.some((row) => row.path === "rolled-back"));
    }
    const wide = compileMachine("fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\nsay sum(134217729)\n", { box: false });
    assert.equal(wide.ok, true);
    if (wide.ok) assert.equal(execute(wide.asm).status, 1);
    assert.deepEqual(runKernel("fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\n", "sum", [10n]), { value: 45n });
  });

  it("counts primes and fib with a checked proposal on both CPUs", () => {
    const fib = "fn fib(n) {\n  if n < 2 { return n }\n  return fib(n - 1) + fib(n - 2)\n}\nsay fib(0)\nsay fib(1)\nsay fib(10)\n";
    const primes = "fn primes(n) {\n  let c = 0\n  let i = 2\n  while i < n {\n    let p = 1\n    let d = 2\n    while p and d * d <= i {\n      if i % d == 0 { p = 0 }\n      if p { d = d + 1 }\n    }\n    if p { c = c + 1 }\n    i = i + 1\n  }\n  return c\n}\nsay primes(1)\nsay primes(10)\nsay primes(100)\n";
    for (const source of [fib, primes]) {
      const ref = reference(source);
      assert.ok("lines" in ref);
      for (const target of [undefined, "arm64"] as const) {
        const compiled = compileMachine(source, { target });
        assert.equal(compiled.ok, true);
        if (!compiled.ok || !("lines" in ref)) continue;
        assert.ok(compiled.trace.some((row) => row.path === "committed"));
        if (target === "arm64") {
          const dir = mkdtempSync(join(tmpdir(), "xae-q-"));
          writeFileSync(join(dir, "prog.s"), compiled.asm);
          const bin = join(dir, "prog");
          execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s")], { stdio: "pipe" });
          const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
          assert.equal(ran.status, 0, ran.stderr);
          assert.deepEqual(linesOf(ran.stdout ?? ""), ref.lines);
        } else {
          const ran = execute(compiled.asm);
          assert.equal(ran.status, 0, ran.stderr);
          assert.deepEqual(linesOf(ran.stdout ?? ""), ref.lines);
        }
      }
    }
    const lie = compileMachine(fib, { predict: () => ({ tag: "insns", insns: [{ op: "imm", value: 1n }] }) });
    assert.equal(lie.ok, true);
    if (lie.ok) {
      const ran = execute(lie.asm);
      assert.equal(ran.status, 0);
      assert.deepEqual(linesOf(ran.stdout ?? ""), ["0", "1", "55"]);
      assert.ok(lie.trace.some((row) => row.path === "rolled-back"));
    }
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

  it("commits heap pages past the old fixed buffer", () => {
    const dir = mkdtempSync(join(tmpdir(), "xae-grow-"));
    const probe = join(dir, "probe.c");
    writeFileSync(probe, "#include <stdint.h>\n#include <stdio.h>\nint64_t xaert_touch(int64_t n);\nint main(void) {\n  if (xaert_touch((int64_t)8 << 20) != 1) return 1;\n  puts(\"ok\");\n  return 0;\n}\n");
    const bin = join(dir, "probe");
    execFileSync("gcc", ["-O2", "-o", bin, probe, runtime], { stdio: "pipe" });
    const ran = spawnSync(bin, { encoding: "utf8" });
    assert.equal(ran.status, 0, ran.stderr);
    assert.equal((ran.stdout ?? "").trim(), "ok");
  });

  it("keeps the ordinary program when the sealed artifact does not match", () => {
    const source = "fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\nsay sum(10)\n";
    const off = compileMachine(source, { box: false });
    setBoxBytes(Uint8Array.from([0, 1, 2, 3]));
    try {
      const bad = compileMachine(source);
      assert.equal(off.ok && bad.ok, true);
      if (!off.ok || !bad.ok) return;
      const plain = execute(off.asm);
      const boxed = execute(bad.asm);
      assert.equal(plain.status, 0);
      assert.equal(boxed.status, 0);
      assert.equal(boxed.stdout, plain.stdout);
      assert.equal(bad.trace.some((row) => row.path === "committed"), false);
    } finally {
      resetBox();
    }
  });

  it("emits an Apple arm64 Mach-O object", () => {
    const compiled = compileMachine("say 1 + 1\n", { target: "aarch64-macos", box: false });
    assert.equal(compiled.ok, true);
    if (!compiled.ok) return;
    assert.match(compiled.asm, /\.section __TEXT,__text,regular,pure_instructions/);
    assert.match(compiled.asm, /\.section __TEXT,__const/);
    assert.match(compiled.asm, /\.globl _main/);
    assert.match(compiled.asm, /bl _printf/);
    assert.match(compiled.asm, /bl _exit/);
    assert.match(compiled.asm, /str x0, \[sp\]/);
    assert.doesNotMatch(compiled.asm, /mov x1, x0/);
    assert.match(compiled.asm, /@PAGE/);
    assert.match(compiled.asm, /@PAGEOFF/);
    assert.doesNotMatch(compiled.asm, /\bx18\b/);
    for (const line of compiled.asm.split("\n")) {
      const frame = line.match(/sub sp, sp, #(\d+)/);
      if (frame) assert.equal(Number(frame[1]) % 16, 0, line);
    }
    const foreign = compileMachine("permit foreign\nextern fn add1(n)\nsay add1(41)\n", { target: "aarch64-macos", box: false });
    assert.equal(foreign.ok, true);
    if (!foreign.ok) return;
    assert.match(foreign.asm, /bl _add1/);
    const text = compileMachine("say \"hi\"\n", { target: "aarch64-macos", box: false });
    assert.equal(text.ok, true);
    if (!text.ok) return;
    assert.match(text.asm, /bl _xaert_say/);

    const dir = mkdtempSync(join(tmpdir(), "xae-macho-"));
    writeFileSync(join(dir, "prog.s"), compiled.asm);
    const obj = join(dir, "prog.o");
    const bin = join(dir, "prog");
    execFileSync("clang", ["--target=arm64-apple-macosx14.0.0", "-c", join(dir, "prog.s"), "-o", obj], { stdio: "pipe" });
    const readobj = tool(["llvm-readobj-18", "llvm-readobj", "/usr/lib/llvm-18/bin/llvm-readobj"]);
    const objdump = tool(["llvm-objdump-18", "llvm-objdump", "/usr/lib/llvm-18/bin/llvm-objdump"]);
    const headers = execFileSync(readobj, ["--file-headers", obj], { encoding: "utf8" });
    assert.match(headers, /Mach-O arm64/);
    assert.match(headers, /Magic64/);
    assert.match(headers, /CpuType: Arm64/);
    assert.match(headers, /FileType: Relocatable/);
    const dump = execFileSync(objdump, ["-d", "--macho", obj], { encoding: "utf8" });
    assert.match(dump, /_main:/);
    assert.match(dump, /str\s+x0, \[sp\]/);
    assert.match(dump, /bl\s+_printf/);
    const linker = tool(["ld64.lld", "/usr/lib/llvm-18/bin/ld64.lld"]);
    execFileSync(linker, ["-arch", "arm64", "-platform_version", "macos", "14.0.0", "14.0.0", "-o", bin, obj, "-e", "_main", "-undefined", "dynamic_lookup"], { stdio: "pipe" });
    const linked = execFileSync(readobj, ["--file-headers", bin], { encoding: "utf8" });
    assert.match(linked, /FileType: Executable/);
    assert.match(linked, /CpuType: Arm64/);
    const priv = execFileSync(objdump, ["--macho", "--private-headers", bin], { encoding: "utf8" });
    assert.match(priv, /LC_MAIN/);
    assert.match(priv, /LC_CODE_SIGNATURE/);
  });
});

function tool(names: string[]): string {
  for (const name of names) {
    const found = spawnSync("bash", ["-lc", `command -v ${name} || true`], { encoding: "utf8" }).stdout.trim();
    if (found) return found;
  }
  throw new Error(`missing ${names.join(" or ")}`);
}
