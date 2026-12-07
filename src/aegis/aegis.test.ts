import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { existsSync, mkdtempSync, symlinkSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, it } from "node:test";
import { emitC } from "./cemit.ts";
import { grantFiles, revokeFiles } from "./files.ts";
import { runAegis } from "./index.ts";
import { jsPort, wasmPort } from "./machine.ts";
import { deviceLine, probeGpu } from "./gpu.ts";

function run(source: string) {
  return runAegis(source);
}

describe("aegis", () => {
  it("prints a greeting", () => {
    const result = run(`say "Shield up, " + "Aegis"`);
    assert.equal(result.ok, true);
    assert.deepEqual(result.lines, ["Shield up, Aegis"]);
  });

  it("computes fib(10)", () => {
    const result = run(`
fn fib(n) {
  guard n >= 0 : "no"
  if n < 2 { return n }
  return fib(n - 1) + fib(n - 2)
}
say fib(10)
`);
    assert.equal(result.ok, true);
    assert.deepEqual(result.lines, ["55"]);
  });

  it("fizzbuzz else-if chain", () => {
    const result = run(`
for n in range(1, 16) {
  if n % 15 == 0 { say "FizzBuzz" }
  else if n % 3 == 0 { say "Fizz" }
  else if n % 5 == 0 { say "Buzz" }
  else { say n }
}
`);
    assert.equal(result.ok, true);
    assert.deepEqual(result.lines.slice(0, 5), ["1", "2", "Fizz", "4", "Buzz"]);
    assert.equal(result.lines[14], "FizzBuzz");
  });

  it("reports a guard breach with its line", () => {
    const result = run(`fn withdraw(balance, amount) {
  guard amount <= balance : "shield holds"
  return balance - amount
}
say withdraw(40, 100)
`);
    assert.equal(result.ok, false);
    assert.equal(result.error?.message, "shield holds");
    assert.equal(result.error?.line, 2);
  });

  it("keeps closure state", () => {
    const result = run(`
fn makeCounter(start) {
  let n = start
  return fn() {
    n = n + 1
    return n
  }
}
let next = makeCounter(0)
say next()
say next()
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["1", "2"]);
  });

  it("short-circuits or before a bad division", () => {
    const result = run(`say true or (1 / 0)\nsay false and (1 / 0)`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["true", "false"]);
  });

  it("rejects division by zero", () => {
    const result = run(`say 1 / 0`);
    assert.equal(result.ok, false);
    assert.match(result.error?.message ?? "", /division by zero/);
  });

  it("stops an infinite loop", () => {
    const result = run(`while true { say 1 }`);
    assert.equal(result.ok, false);
    assert.match(result.error?.message ?? "", /too many steps|too much output/);
  });

  it("rejects return outside a function", () => {
    const result = run(`return 1`);
    assert.equal(result.ok, false);
    assert.match(result.error?.message ?? "", /inside a function/);
  });

  it("rejects a second let in the same scope", () => {
    const result = run(`let n = 1\nlet n = 2`);
    assert.equal(result.ok, false);
    assert.match(result.error?.message ?? "", /already declared/);
  });

  it("maps with a passed function", () => {
    const result = run(`
fn map(xs, f) {
  let out = []
  for x in xs { push(out, f(x)) }
  return out
}
fn double(n) { return n * 2 }
say map([1, 2, 3], double)
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["[2, 4, 6]"]);
  });

  it("type checks with is", () => {
    const result = run(`
say 1 is number
say "a" is text
say not (1 is text)
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["true", "true", "true"]);
  });

  it("erases a shield it can prove and keeps the live one", () => {
    const result = run(`
fn id(n) {
  guard n is number
  guard n is number
  return n
}
say id(4)
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["4"]);
    assert.equal(result.core?.live, 1);
    assert.ok((result.core?.proved ?? 0) >= 1);
  });

  it("refuses an impossible shield before running", () => {
    const result = run(`
fn bad() {
  guard 1 > 2 : "no"
  return 1
}
say bad()
`);
    assert.equal(result.ok, false);
    assert.match(result.error?.message ?? "", /shield is impossible/);
  });

  it("traps integer overflow", () => {
    const result = run(`say 9007199254740991 + 1`);
    assert.equal(result.ok, false);
    assert.match(result.error?.message ?? "", /integer overflow/);
  });

  it("seals a record and refuses a new field", () => {
    const result = run(`
let vault = seal { owner: "ada", balance: 80 }
say vault.owner
vault.balance = 55
say vault.balance
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["ada", "55"]);
    const extra = run(`
let vault = seal { owner: "ada" }
vault.note = "no"
`);
    assert.equal(extra.ok, false);
    assert.match(extra.error?.message ?? "", /seal is closed/);
  });

  it("keeps clock sealed until a permit opens it", () => {
    const denied = run(`say clock()`);
    assert.equal(denied.ok, false);
    assert.match(denied.error?.message ?? "", /permit clock/);
    const opened = run(`permit clock\nsay clock() is number`);
    assert.equal(opened.ok, true, opened.error?.message);
    assert.deepEqual(opened.lines, ["true"]);
  });

  it("hashes the same text to the same number", () => {
    const result = run(`say hash("aegis")\nsay hash("aegis")`);
    assert.equal(result.ok, true, result.error?.message);
    assert.equal(result.lines[0], result.lines[1]);
    assert.match(result.lines[0] ?? "", /^\d+$/);
  });

  it("gives each loop closure its own binding", () => {
    const result = run(`
fn collect() {
  let out = []
  for n in [1, 2, 3] {
    push(out, fn() { return n })
  }
  return out
}
let fs = collect()
say fs[0]()
say fs[1]()
say fs[2]()
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["1", "2", "3"]);
  });

  it("sees a let that lands after the closure is built", () => {
    const result = run(`
fn demo() {
  let f = fn() { return n }
  let n = 4
  return f()
}
say demo()
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["4"]);
  });

  it("runs a counted range with less traffic than a stack add", () => {
    const result = run(`
fn sumTo(n) {
  let total = 0
  for i in range(0, n) {
    total = total + i
  }
  return total
}
say sumTo(1000)
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["499500"]);
    assert.ok((result.steps ?? 0) < 5500, String(result.steps));
  });

  it("does vector algebra, a layer, and a layout", () => {
    const result = run(`
say vec [1, 2] + vec [3, 4]
say vec [1, 2] * 3
say relu(dot(vec [1, -2, 1], vec [1, 0, 1]))
say matmul([vec [1, 2], vec [3, 4]], [vec [5, 6], vec [7, 8]])
say lerp(vec [0, 0], vec [12, 8], 0.5)
say dist(vec [0, 0], vec [3, 4])
say remap(5, 0, 10, 0, 100)
say softmax(vec [0, 0])
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, [
      "vec [4, 6]",
      "vec [3, 6]",
      "2",
      "[vec [19, 22], vec [43, 50]]",
      "vec [6, 4]",
      "5",
      "50",
      "vec [0.5, 0.5]",
    ]);
  });

  it("copies a vector template before a write", () => {
    const result = run(`
for i in range(0, 2) {
  let v = vec [1, 2]
  v[0] = i
  say v
}
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["vec [0, 2]", "vec [1, 2]"]);
  });

  it("runs one attention step of a tiny model", () => {
    const result = run(`
let q = [vec [1, 0], vec [0, 1]]
let k = [vec [1, 0], vec [0, 1]]
let v = [vec [2, 0], vec [0, 3]]
let y = attention(q, k, v)
say y[0]
say argmax(y[0])
say rmsnorm(vec [3, 4])
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.equal(result.lines[1], "0");
    assert.match(result.lines[0] ?? "", /^vec \[/);
    assert.match(result.lines[2] ?? "", /^vec \[/);
  });

  it("ports a numeric program to C", () => {
    const source = `
fn sumTo(n) {
  let total = 0
  for i in range(0, n) { total = total + i }
  return total
}
say sumTo(1000)
`;
    const dir = mkdtempSync(join(tmpdir(), "aegis-c-"));
    const file = join(dir, "sum.c");
    writeFileSync(file, emitC(source));
    const bin = join(dir, "sum");
    execFileSync("gcc", ["-O2", "-o", bin, file, "-lm"], { stdio: "pipe" });
    const out = execFileSync(bin, { encoding: "utf8" });
    assert.equal(out.trim(), "499500");
  });

  it("multiplies matrices on the wasm port", () => {
    assert.ok(wasmPort);
    const left = [new Float64Array([1, 2]), new Float64Array([3, 4])];
    const right = [new Float64Array([5, 6]), new Float64Array([7, 8])];
    const got = wasmPort.gemm(left, right).map((row) => [...row]);
    const want = jsPort.gemm(left, right).map((row) => [...row]);
    assert.deepEqual(got, want);
    const result = run(`say silu(1)`);
    assert.equal(result.ok, true, result.error?.message);
    assert.equal(result.lines[0], "0.73105857863");
  });

  it("trains a weight profile on a byte-pair vocab", () => {
    const result = run(`
let text = "to be or not to be"
let vocab = trainVocab(text, 8)
let ids = encode(vocab, text)
say decode(vocab, ids)
let model = initModel(vocab, 8)
let first = step(model, ids)
let loss = first
for i in range(0, 20) { loss = step(model, ids) }
say first > loss
say model
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.equal(result.lines[0], "to be or not to be");
    assert.equal(result.lines[1], "true");
    assert.match(result.lines[2] ?? "", /^profile /);
    assert.match(deviceLine(), /^core (wasm|aegis) · gpu /);
    return probeGpu().then((state) => {
      assert.ok(state === "off" || state === "live");
    });
  });

  it("runs a vector dot in Aegis without a foreign call", () => {
    const result = run(`
fn dot2(a, b) {
  let s = 0
  let n = len(a)
  for i in range(0, n) {
    s = s + a[i] * b[i]
  }
  return s
}
say dot2(vec [1, 2, 3], vec [4, 5, 6])
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, ["32"]);
  });

  it("indexes a packed tensor and multiplies f32 matrices", () => {
    const result = run(`
let t = tensor([2, 2, 2, 2], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15])
say rank(t)
say t[1][0][1][0]
say at(t, 1, 0, 1, 0)
put(t, 99, 1, 0, 1, 0)
say t[1][0][1][0]
let a = tensor([2, 2], [1, 2, 3, 4], "f32")
let b = tensor([2, 2], [5, 6, 7, 8], "f32")
say dtype(a)
say matmul(a, b)
say t is tensor
`);
    assert.equal(result.ok, true, result.error?.message);
    assert.deepEqual(result.lines, [
      "4",
      "10",
      "10",
      "99",
      "f32",
      "tensor f32 [2, 2] [19, 22, 43, 50]",
      "true",
    ]);
  });

  it("raises run caps only through an explicit permit", () => {
    const stopped = run(`permit steps 30\nlet n = 0\nfor i in range(0, 100) { n = n + 1 }\nsay n`);
    assert.equal(stopped.ok, false);
    assert.match(stopped.error?.message ?? "", /too many steps/);
    const quiet = run(`permit output 1\nsay 1\nsay 2`);
    assert.equal(quiet.ok, false);
    assert.match(quiet.error?.message ?? "", /too much output/);
    const wide = run(`permit dim 300\nsay initModel(4, 300)`);
    assert.equal(wide.ok, true, wide.error?.message);
    assert.equal(wide.lines[0], "profile 4x300");
    const capped = run(`let m = initModel(4, 300)`);
    assert.equal(capped.ok, false);
    assert.match(capped.error?.message ?? "", /1 to 256/);
    const ceiling = run(`permit dim 9000\nsay 1`);
    assert.equal(ceiling.ok, false);
    assert.match(ceiling.error?.message ?? "", /cannot exceed 4096/);
    const shallow = run(`
permit depth 4
fn f(n) {
  if n < 1 { return 0 }
  return f(n - 1)
}
say f(8)
`);
    assert.equal(shallow.ok, false);
    assert.match(shallow.error?.message ?? "", /call stack too deep/);
  });

  it("does not let a string break out of the emitted JavaScript", () => {
    const result = run('say "a\u2028rt.lines.push(1)//"');
    assert.equal(result.ok, true, result.error?.message);
    assert.equal(result.lines.length, 1);
    assert.equal(result.lines[0], "a\u2028rt.lines.push(1)//");
  });

  it("gates files on a permit and a host root", () => {
    const sealed = run(`say readFile("note.txt")`);
    assert.equal(sealed.ok, false);
    assert.match(sealed.error?.message ?? "", /permit files/);
    const hosted = run(`permit files\nwriteFile("note.txt", "hello")`);
    assert.equal(hosted.ok, false);
    assert.match(hosted.error?.message ?? "", /sealed by the host/);
    const dir = mkdtempSync(join(tmpdir(), "aegis-files-"));
    grantFiles(dir);
    try {
      const opened = run(`
permit files
let model = initModel(6, 4)
saveModel(model, "m.agck")
let loaded = loadModel("m.agck")
say loaded
writeFile("note.txt", "hello")
say readFile("note.txt")
let w = tensor([2], [1, -2], "f16")
saveTensor(w, "w.agwt")
say dtype(loadTensor("w.agwt"))
`);
      assert.equal(opened.ok, true, opened.error?.message);
      assert.deepEqual(opened.lines, ["profile 6x4", "hello", "f16"]);
      const outside = `no-${Date.now()}`;
      const escape = run(`permit files\nwriteFile("../${outside}", "no")`);
      assert.equal(escape.ok, false);
      assert.match(escape.error?.message ?? "", /escapes the file root/);
      assert.equal(existsSync(join(dir, "..", outside)), false);
      symlinkSync("/etc/passwd", join(dir, "link"));
      const link = run(`permit files\nsay readFile("link")`);
      assert.equal(link.ok, false);
      assert.match(link.error?.message ?? "", /escapes the file root/);
    } finally {
      revokeFiles();
    }
  });

  it("calls only the named numeric exports", () => {
    const sealed = run(`say foreign("dot", vec [1, 2], vec [3, 4])`);
    assert.equal(sealed.ok, false);
    assert.match(sealed.error?.message ?? "", /permit foreign/);
    const dot = run(`permit foreign\nsay foreign("dot", vec [1, 2, 3], vec [4, 5, 6])`);
    assert.equal(dot.ok, true, dot.error?.message);
    assert.deepEqual(dot.lines, ["32"]);
    const missing = run(`permit foreign\nsay foreign("system")`);
    assert.equal(missing.ok, false);
    assert.match(missing.error?.message ?? "", /no export 'system'/);
    const gemm = run(`
permit foreign
let a = tensor([2, 2], [1, 2, 3, 4])
let b = tensor([2, 2], [5, 6, 7, 8])
say foreign("gemm", a, b)
`);
    assert.equal(gemm.ok, true, gemm.error?.message);
    assert.equal(gemm.lines[0], "tensor f64 [2, 2] [19, 22, 43, 50]");
  });

  it("escapes guard text in the C port", () => {
    const source = `
fn boom() {
  guard 0 : "bad \\" %s \\\\ end"
  return 1
}
say boom()
`;
    const dir = mkdtempSync(join(tmpdir(), "aegis-cstr-"));
    const file = join(dir, "boom.c");
    writeFileSync(file, emitC(source));
    const bin = join(dir, "boom");
    execFileSync("gcc", ["-O2", "-o", bin, file, "-lm"], { stdio: "pipe" });
    let stderr = "";
    try {
      execFileSync(bin, { encoding: "utf8", stdio: ["ignore", "pipe", "pipe"] });
    } catch (err) {
      stderr = (err as { stderr?: string }).stderr ?? "";
    }
    assert.match(stderr, /bad " %s \\ end/);
  });
});


