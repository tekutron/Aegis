import assert from "node:assert/strict";
import { execFileSync, spawnSync } from "node:child_process";
import { readdirSync, readFileSync } from "node:fs";
import { mkdtempSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { executeJs } from "./jsrun.ts";
import { compileMachine, reference } from "./hw/machine.ts";

const root = join(process.cwd(), "examples");
const runtime = join(process.cwd(), "src/aegis/hw/heap.c");

function linesOf(text: string): string[] {
  const lines = text.split("\n");
  if (lines[lines.length - 1] === "") lines.pop();
  return lines;
}

function sourceOf(file: string): { body: string; expect: string; message: string } {
  const raw = readFileSync(file, "utf8");
  const notes = raw.split("\n").filter((line) => line.startsWith("# "));
  const expect = notes.find((line) => line.startsWith("# expect:"))?.slice("# expect:".length).trim() ?? "ok";
  const message = notes.find((line) => line.startsWith("# message:"))?.slice("# message:".length).trim() ?? "";
  const body = raw
    .split("\n")
    .filter((line) => !line.startsWith("#"))
    .join("\n");
  return { body, expect, message };
}

function runNative(asm: string, target: "x64" | "arm64"): { status: number | null; stdout: string; stderr: string } {
  const dir = mkdtempSync(join(tmpdir(), "xae-ex-"));
  writeFileSync(join(dir, "prog.s"), asm);
  const bin = join(dir, "prog");
  if (target === "arm64") {
    execFileSync("aarch64-linux-gnu-gcc", ["-static", "-o", bin, join(dir, "prog.s"), runtime], { stdio: "pipe" });
    const ran = spawnSync("qemu-aarch64-static", [bin], { encoding: "utf8" });
    return { status: ran.status, stdout: ran.stdout ?? "", stderr: ran.stderr ?? "" };
  }
  execFileSync("gcc", ["-o", bin, join(dir, "prog.s"), runtime], { stdio: "pipe" });
  const ran = spawnSync(bin, { encoding: "utf8" });
  return { status: ran.status, stdout: ran.stdout ?? "", stderr: ran.stderr ?? "" };
}

describe("documented examples", () => {
  it("runs every hardware example on x86-64 and AArch64", () => {
    for (const name of readdirSync(join(root, "hw")).filter((file) => file.endsWith(".xae")).sort()) {
      const { body } = sourceOf(join(root, "hw", name));
      const expected = linesOf(readFileSync(join(root, "hw", name.replace(/\.xae$/, ".out")), "utf8"));
      const ref = reference(body);
      const x64 = compileMachine(body, { box: false });
      const arm = compileMachine(body, { target: "arm64", box: false });
      assert.equal(x64.ok, true, name);
      assert.equal(arm.ok, true, name);
      assert.deepEqual(ref, { lines: expected }, name);
      if (!x64.ok || !arm.ok) continue;
      const native = runNative(x64.asm, "x64");
      assert.equal(native.status, 0, native.stderr);
      assert.deepEqual(linesOf(native.stdout), expected, name);
      const qemu = runNative(arm.asm, "arm64");
      assert.equal(qemu.status, 0, qemu.stderr);
      assert.deepEqual(linesOf(qemu.stdout), expected, name);
    }
  });

  it("runs every full-language example", () => {
    for (const name of readdirSync(join(root, "lang")).filter((file) => file.endsWith(".xae")).sort()) {
      const { body } = sourceOf(join(root, "lang", name));
      const expected = linesOf(readFileSync(join(root, "lang", name.replace(/\.xae$/, ".out")), "utf8"));
      const ran = executeJs(body, []);
      assert.equal(ran.ok, true, name);
      assert.deepEqual(ran.lines, expected, name);
    }
  });

  it("keeps the documented failures real", () => {
    for (const name of readdirSync(join(root, "errors")).filter((file) => file.endsWith(".xae")).sort()) {
      const { body, expect, message } = sourceOf(join(root, "errors", name));
      if (expect === "hw-fail") {
        const compiled = compileMachine(body, { box: false });
        assert.equal(compiled.ok, false, name);
        if (!compiled.ok) assert.match(compiled.reason, new RegExp(message));
        continue;
      }
      const compiled = compileMachine(body, { box: false });
      assert.equal(compiled.ok, true, name);
      if (!compiled.ok) continue;
      const native = runNative(compiled.asm, "x64");
      assert.notEqual(native.status, 0, name);
      if (message) assert.match(native.stderr, new RegExp(message));
    }
  });
});
