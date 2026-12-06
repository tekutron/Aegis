import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { runAegis } from "./index.ts";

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
});
