// Build step. Writes magic-box.seal.json. The running backend does not call this file.

import { writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { fingerprint, verifyInsns, type Insn, type Proposal } from "./box.ts";
import { checkArm, checkResult, proveFib, provePrimes, proveSum, provenConstant, survey } from "./machine.ts";

type Row = { tag: "insns"; insns: Insn[] } | { tag: "result"; value: string } | { tag: "arm"; take: 0 | 1 };

function rng(seed: number) {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function program(rand: () => number, i: number): string {
  const name = `f${i}`;
  const kind = rand();
  if (kind < 0.25) return `fn ${name}(n) {\n  return n + 0\n}\nsay ${name}(${Math.floor(rand() * 20)})\n`;
  if (kind < 0.4) return `fn ${name}(n) {\n  return n * 1\n}\nsay ${name}(${Math.floor(rand() * 12)})\n`;
  if (kind < 0.55) return `fn ${name}(n) {\n  return n - 0\n}\nsay ${name}(${Math.floor(rand() * 15)})\n`;
  if (kind < 0.7) {
    const a = Math.floor(rand() * 9);
    const b = Math.floor(rand() * 9);
    const op = ["+", "-", "*"][Math.floor(rand() * 3)];
    return `say ${a} ${op} ${b}\n`;
  }
  if (kind < 0.85) {
    const left = Math.floor(rand() * 6);
    const right = Math.floor(rand() * 6);
    const op = ["<", ">", "=="][Math.floor(rand() * 3)];
    const n = Math.floor(rand() * 10);
    return `fn ${name}(n) {\n  if ${left} ${op} ${right} { return n + 1 }\n  return n + 5\n}\nsay ${name}(${n})\n`;
  }
  const x = Math.floor(rand() * 8) + 1;
  return `fn ${name}(n) {\n  if n < 0 { return 0 - n }\n  return n\n}\nsay ${name}(${x})\nsay ${name}(0 - ${x})\n`;
}

function deletions(insns: Insn[]): Insn[][] {
  const out: Insn[][] = [];
  if (insns.length <= 12) {
    const total = 1 << insns.length;
    for (let mask = 1; mask < total - 1; mask++) {
      const picked: Insn[] = [];
      for (let i = 0; i < insns.length; i++) if (mask & (1 << i)) picked.push(insns[i]);
      out.push(picked);
    }
    return out;
  }
  for (let i = 0; i < insns.length; i++) out.push(insns.filter((_, j) => j !== i));
  return out;
}

function immediates(insns: Insn[]): bigint[] {
  const found: bigint[] = [];
  for (const insn of insns) if ("value" in insn && typeof insn.value === "bigint" && !found.includes(insn.value)) found.push(insn.value);
  return found;
}

function guessed(imms: bigint[]): bigint[] {
  const found = new Set(imms.map((v) => v.toString()));
  const radix = imms.length + 5;
  if (imms.length === 0 || radix > 9) return [...found].map(BigInt);
  const prog: number[] = [];
  const run = () => {
    const stack: bigint[] = [];
    for (const gene of prog) {
      const op = gene % radix;
      if (op < imms.length) stack.push(imms[op]);
      else if (op === imms.length) {
        if (stack.length < 2) return;
        const b = stack.pop() as bigint;
        const a = stack.pop() as bigint;
        stack.push(a + b);
      } else if (op === imms.length + 1) {
        if (stack.length < 2) return;
        const b = stack.pop() as bigint;
        const a = stack.pop() as bigint;
        stack.push(a - b);
      } else if (op === imms.length + 2) {
        if (stack.length < 2) return;
        const b = stack.pop() as bigint;
        const a = stack.pop() as bigint;
        stack.push(a * b);
      } else if (op === imms.length + 3) {
        if (stack.length < 1) return;
        stack.push(-(stack.pop() as bigint));
      } else if (stack.length) found.add(stack[stack.length - 1].toString());
    }
  };
  const walk = (depth: number) => {
    run();
    if (depth === 4 || found.size > 48) return;
    for (let gene = 0; gene < radix; gene++) {
      prog.push(gene);
      walk(depth + 1);
      prog.pop();
    }
  };
  walk(0);
  return [...found].map(BigInt);
}

function pack(proposal: Proposal): Row {
  if (proposal.tag === "result") return { tag: "result", value: proposal.value.toString() };
  if (proposal.tag === "arm") return proposal;
  return {
    tag: "insns",
    insns: proposal.insns.map((insn) => ("value" in insn && typeof insn.value === "bigint" ? { ...insn, value: insn.value.toString() } : insn)) as Insn[],
  };
}

const rows = new Map<string, Row>();
let loopTried = 0;
let loopKept = 0;

function keep(kind: string, key: string, proposal: Proposal) {
  const prev = rows.get(`${kind}:${key}`);
  if (proposal.tag === "insns" && prev?.tag === "insns" && prev.insns.length <= proposal.insns.length) return;
  rows.set(`${kind}:${key}`, pack(proposal));
}

const rand = rng(0x5ea1);
const sources: string[] = [];
for (let i = 0; i < 40; i++) sources.push(program(rand, i));
sources.push(`permit foreign
extern fn readn()
fn fib(n) {
  if n < 2 { return n }
  return fib(n - 1) + fib(n - 2)
}
say fib(readn())
`);
sources.push(`permit foreign
extern fn readn()
fn primes(n) {
  let c = 0
  let i = 2
  while i < n {
    let p = 1
    let d = 2
    while p and d * d <= i {
      if i % d == 0 { p = 0 }
      if p { d = d + 1 }
    }
    if p { c = c + 1 }
    i = i + 1
  }
  return c
}
say primes(readn())
`);
sources.push(`fn sum(n) {
  let s = 0
  let i = 0
  while i < n {
    s = s + i
    i = i + 1
  }
  return s
}
say sum(10)
say sum(2000000)
`);

function fibGuess(cap: bigint): Insn[] {
  const slow = ".LqS";
  const base = ".LqB";
  const end = ".LqE";
  const out: Insn[] = [
    { op: "load", slot: 0 },
    { op: "jfi", cc: "le", value: cap, name: slow },
    { op: "load", slot: 0 },
    { op: "jfi", cc: "gt", value: 1n, name: base },
    { op: "imm", value: 0n },
    { op: "store", slot: 1, proven: true },
    { op: "imm", value: 1n },
    { op: "store", slot: 2, proven: true },
  ];
  for (let s = 6; s >= 0; s--) {
    const skip = `.LqK${s}`;
    out.push(
      { op: "load", slot: 2 },
      { op: "add", slot: 2, bare: true },
      { op: "sub", slot: 1 },
      { op: "store", slot: 3, proven: true },
      { op: "load", slot: 3 },
      { op: "mul", slot: 1 },
      { op: "store", slot: 3, proven: true },
      { op: "load", slot: 1 },
      { op: "mul", slot: 1 },
      { op: "store", slot: 1, proven: true },
      { op: "load", slot: 2 },
      { op: "mul", slot: 2 },
      { op: "add", slot: 1, bare: true },
      { op: "store", slot: 2, proven: true },
      { op: "load", slot: 3 },
      { op: "store", slot: 1, proven: true },
      { op: "load", slot: 0 },
      { op: "divi", value: 1n << BigInt(s) },
      { op: "remi", value: 2n },
      { op: "jz", name: skip },
      { op: "load", slot: 1 },
      { op: "add", slot: 2, bare: true },
      { op: "store", slot: 3, proven: true },
      { op: "load", slot: 2 },
      { op: "store", slot: 1, proven: true },
      { op: "load", slot: 3 },
      { op: "store", slot: 2, proven: true },
      { op: "label", name: skip },
    );
  }
  out.push(
    { op: "load", slot: 1 },
    { op: "jmp", name: end },
    { op: "label", name: base },
    { op: "load", slot: 0 },
    { op: "jmp", name: end },
    { op: "label", name: slow },
    { op: "trap" },
    { op: "label", name: end },
    { op: "ret" },
  );
  return out;
}

function primeGuess(reference: Insn[], lim: bigint): Insn[] {
  const slow = ".LqP";
  return [
    { op: "load", slot: 0 },
    { op: "jfi", cc: "le", value: lim, name: slow },
    { op: "pcount", slot: 0, slow },
    { op: "ret" },
    { op: "label", name: slow },
    ...reference,
  ];
}

function qbits(seed: number): boolean[] {
  const phase = Array.from({ length: 6 }, () => Math.PI / 4);
  const out: boolean[] = [];
  let a = seed >>> 0;
  const next = () => {
    a = Math.imul(a ^ (a >>> 15), 1 | a) >>> 0;
    return ((a ^ (a >>> 14)) >>> 0) / 4294967296;
  };
  for (let step = 0; step < 8; step++) {
    const bit = phase.map((th) => Math.sin(th) * Math.sin(th) >= next());
    out.push(...bit);
    const mean = phase.reduce((s, th) => s + th, 0) / phase.length;
    for (let i = 0; i < phase.length; i++) phase[i] += 0.2 * (mean - phase[i]) + (bit[i] ? -0.15 : 0.15);
  }
  return out;
}

for (let a = 0; a <= 6; a++) {
  for (let b = 0; b <= 6; b++) {
    for (const op of ["+", "-", "*"]) sources.push(`say ${a} ${op} ${b}\n`);
    for (const [op, tag] of [["<", "lt"], [">", "gt"], ["==", "eq"]] as const) {
      sources.push(`fn g${a}_${b}_${tag}(n) {\n  if ${a} ${op} ${b} { return n + 1 }\n  return n + 5\n}\nsay g${a}_${b}_${tag}(3)\n`);
    }
  }
}

for (const source of sources) {
  const seen = survey(source);
  if ("error" in seen) continue;
  for (const insns of seen.exprs) {
    if (insns.length < 2) continue;
    const key = fingerprint(insns);
    let best: Insn[] | null = null;
    for (const candidate of deletions(insns)) {
      const verdict = verifyInsns(insns, candidate);
      if (!verdict.ok) continue;
      if (!best || candidate.length < best.length) best = candidate;
    }
    for (const value of guessed(immediates(insns))) {
      const candidate: Insn[] = [{ op: "imm", value }];
      if (!verifyInsns(insns, candidate).ok) continue;
      if (!best || candidate.length < best.length) best = candidate;
    }
    if (best && best.length < insns.length) keep("expr", key, { tag: "insns", insns: best });
  }
  for (const loop of seen.loops) {
    const key = fingerprint(loop);
    const step = loop.find((insn) => insn.op === "stepsum");
    const gate = loop.find((insn) => insn.op === "jfi");
    const leave = loop.find((insn) => insn.op === "jmp");
    const load = loop[0];
    if (!step || step.op !== "stepsum" || !gate || gate.op !== "jfi" || !leave || leave.op !== "jmp" || load?.op !== "load") continue;
    const zero = `${step.head}_z`;
    const candidates: Insn[][] = [];
    for (const div of [1n, 2n, 3n, 4n]) {
      for (const bump of ["subi", "addi"] as const) {
        candidates.push([
          load,
          gate,
          { op: "load", slot: load.slot },
          { op: "jfi", cc: "gt", value: 0n, name: zero },
          { op: bump, value: 1n },
          { op: "store", slot: step.ind },
          { op: "load", slot: load.slot },
          { op: "mul", slot: step.ind },
          { op: "divi", value: div },
          { op: "store", slot: step.acc, proven: true },
          { op: "jmp", name: leave.name },
          { op: "label", name: zero },
          { op: "imm", value: 0n },
          { op: "store", slot: step.acc, proven: true },
          { op: "jmp", name: leave.name },
        ]);
      }
    }
    candidates.push([
      load,
      gate,
      { op: "subi", value: 1n },
      { op: "store", slot: step.ind },
      { op: "load", slot: load.slot },
      { op: "mul", slot: step.ind },
      { op: "divi", value: 2n },
      { op: "store", slot: step.acc, proven: true },
      { op: "jmp", name: leave.name },
    ]);
    for (const candidate of candidates) {
      loopTried++;
      if (!proveSum(loop, candidate)) continue;
      loopKept++;
      keep("expr", key, { tag: "insns", insns: candidate });
    }
  }
  for (const skip of seen.skips) {
    const key = `q:${fingerprint(skip)}`;
    const bits = qbits(skip.length);
    const recursive = skip.some((insn) => insn.op === "call");
    const fibs = recursive ? [fibGuess(78n)] : [];
    if (recursive && bits[0]) fibs.push(fibGuess(77n));
    if (recursive && bits[1]) fibs.push(fibGuess(80n));
    const primes = recursive ? [] : [primeGuess(skip, 1048576n)];
    if (!recursive && bits[2]) primes.push(primeGuess(skip, 1024n));
    if (!recursive && bits[3]) primes.push(primeGuess(skip.slice(0, Math.max(0, skip.length - 1)), 1048576n));
    for (const candidate of fibs) {
      loopTried++;
      if (!proveFib(skip, candidate)) continue;
      loopKept++;
      keep("expr", key, { tag: "insns", insns: candidate });
    }
    for (const candidate of primes) {
      loopTried++;
      if (!provePrimes(skip, candidate)) continue;
      loopKept++;
      keep("expr", key, { tag: "insns", insns: candidate });
    }
  }
  for (const cond of seen.arms) {
    for (const take of [0, 1] as const) {
      if (!checkArm(cond, seen.fns, take)) continue;
      keep("arm", fingerprint(cond), { tag: "arm", take });
    }
  }
}

for (const source of sources) {
  const seen = survey(source);
  if ("error" in seen) continue;
  for (const expr of seen.results) {
    const key = fingerprint(expr);
    const pool = new Set<string>();
    const walk = (node: unknown) => {
      if (!node || typeof node !== "object") return;
      const rec = node as { k?: string; v?: bigint; x?: unknown; l?: unknown; r?: unknown; args?: unknown[] };
      if (rec.k === "num" && typeof rec.v === "bigint") pool.add(rec.v.toString());
      walk(rec.x);
      walk(rec.l);
      walk(rec.r);
      rec.args?.forEach(walk);
    };
    walk(expr);
    const proven = provenConstant(expr, seen.fns);
    if (proven !== null && checkResult(expr, seen.fns, proven)) keep("result", key, { tag: "result", value: proven });
    for (const value of guessed([...pool].map(BigInt))) {
      if (!checkResult(expr, seen.fns, value)) continue;
      keep("result", key, { tag: "result", value });
      break;
    }
  }
}

const file = join(dirname(fileURLToPath(import.meta.url)), "magic-box.seal.json");
writeFileSync(file, JSON.stringify({ r: [...rows.entries()] }));
console.log(`sealed ${rows.size} rows -> ${file}`);
console.log(`loop proposals tried ${loopTried}, kept ${loopKept}`);
