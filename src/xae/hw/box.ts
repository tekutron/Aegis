// The auditable half of the hardware boundary. A predictor may fill a scratch
// proposal. This file checks it, or throws it away. It never asks how the
// proposal was chosen.

export type Cmp = "lt" | "le" | "gt" | "ge" | "eq" | "ne";

export type Insn =
  | { op: "imm"; value: bigint }
  | { op: "load"; slot: number }
  | { op: "store"; slot: number; proven?: boolean; ref?: boolean; dyn?: boolean }
  | { op: "add"; slot: number; bare?: boolean }
  | { op: "sub"; slot: number }
  | { op: "mul"; slot: number }
  | { op: "addi"; value: bigint; bare?: boolean }
  | { op: "subi"; value: bigint }
  | { op: "muli"; value: bigint }
  | { op: "divi"; value: bigint }
  | { op: "remi"; value: bigint }
  | { op: "div"; slot: number }
  | { op: "rem"; slot: number }
  | { op: "neg" }
  | { op: "argslot"; i: number; slot: number; raw?: boolean }
  | { op: "cmp"; cc: Cmp; slot: number }
  | { op: "cmpi"; cc: Cmp; value: bigint }
  | { op: "arg"; i: number; raw?: boolean }
  | { op: "call"; name: string; n: number; foreign?: boolean; direct?: boolean }
  | { op: "say"; proven?: boolean; ref?: boolean; dyn?: boolean }
  | { op: "ret"; proven?: boolean; ref?: boolean; dyn?: boolean }
  | { op: "lit"; id: number }
  | { op: "sym"; id: number }
  | { op: "nul" }
  | { op: "not" }
  | { op: "shield" }
  | { op: "label"; name: string }
  | { op: "jmp"; name: string }
  | { op: "jz"; name: string }
  | { op: "jf"; cc: Cmp; slot: number; name: string }
  | { op: "jfi"; cc: Cmp; value: bigint; name: string }
  | { op: "inrange"; slot: number }
  | { op: "trap" }
  | { op: "stepsum"; acc: number; ind: number; bound: number; head: string }
  | { op: "pcount"; slot: number; slow: string };

export type Proposal =
  | { tag: "insns"; insns: Insn[] }
  | { tag: "result"; value: bigint }
  | { tag: "arm"; take: 0 | 1 };

export type Verdict = { ok: true } | { ok: false; reason: string };

export type SealPath = "committed" | "rolled-back" | "deterministic";

const SLOTS = 64;
const SAFE = 9007199254740991n;

type Sym = { terms: Map<string, bigint>; c: bigint };

type Sim = { rax: Sym; effects: string[] };

function sym(c: bigint, terms?: Iterable<[string, bigint]>): Sym {
  const t = new Map<string, bigint>();
  if (terms) for (const [k, v] of terms) if (v !== 0n) t.set(k, v);
  return { terms: t, c };
}

function canon(s: Sym): string {
  const keys = [...s.terms.keys()].sort();
  return keys.map((k) => `${k}*${s.terms.get(k)}`).join("+") + `#${s.c}`;
}

function addSym(a: Sym, b: Sym): Sym {
  const t = new Map(a.terms);
  for (const [k, v] of b.terms) {
    const n = (t.get(k) ?? 0n) + v;
    if (n === 0n) t.delete(k);
    else t.set(k, n);
  }
  return { terms: t, c: a.c + b.c };
}

function scale(a: Sym, k: bigint): Sym {
  if (k === 0n) return sym(0n);
  const t = new Map<string, bigint>();
  for (const [name, v] of a.terms) t.set(name, v * k);
  return { terms: t, c: a.c * k };
}

function mulSym(a: Sym, b: Sym): Sym | null {
  if (a.terms.size === 0) return scale(b, a.c);
  if (b.terms.size === 0) return scale(a, b.c);
  return null;
}

function negSym(a: Sym): Sym {
  return scale(a, -1n);
}

function divSym(a: Sym, b: Sym, rem: boolean): Sym | null {
  if (b.terms.size !== 0 || b.c === 0n || a.terms.size !== 0) return null;
  return sym(rem ? a.c % b.c : a.c / b.c);
}

function cmpConst(cc: Cmp, left: bigint, right: bigint): boolean {
  if (cc === "lt") return left < right;
  if (cc === "le") return left <= right;
  if (cc === "gt") return left > right;
  if (cc === "ge") return left >= right;
  if (cc === "eq") return left === right;
  return left !== right;
}

function cmpSym(cc: Cmp, left: Sym, right: Sym): Sym {
  if (left.terms.size === 0 && right.terms.size === 0) return sym(cmpConst(cc, left.c, right.c) ? 1n : 0n);
  return sym(0n, [[`${cc}:${canon(left)}:${canon(right)}`, 1n]]);
}

function simulate(insns: Insn[]): Sim | null {
  const slots: Sym[] = [];
  for (let i = 0; i < SLOTS; i++) slots.push(sym(0n, [[`s${i}`, 1n]]));
  let rax = sym(0n, [["in", 1n]]);
  const args: (Sym | null)[] = [];
  const effects: string[] = [];
  let calls = 0;
  for (const insn of insns) {
    if (insn.op === "label" || insn.op === "jmp" || insn.op === "jz" || insn.op === "jf" || insn.op === "jfi" || insn.op === "lit" || insn.op === "sym" || insn.op === "nul" || insn.op === "not" || insn.op === "trap" || insn.op === "stepsum" || insn.op === "pcount") return null;
    if (insn.op === "inrange") {
      if (insn.slot < 0 || insn.slot >= SLOTS) return null;
      effects.push(`inrange ${insn.slot}`);
      continue;
    }
    if (insn.op === "imm") rax = sym(insn.value);
    else if (insn.op === "load") {
      if (insn.slot < 0 || insn.slot >= SLOTS) return null;
      rax = slots[insn.slot];
    }     else if (insn.op === "store") {
      if (insn.slot < 0 || insn.slot >= SLOTS) return null;
      effects.push(`store ${insn.slot} ${canon(rax)}`);
      slots[insn.slot] = rax;
    } else if (insn.op === "addi") rax = addSym(rax, sym(insn.value));
    else if (insn.op === "subi") rax = addSym(rax, sym(-insn.value));
    else if (insn.op === "muli" || insn.op === "divi" || insn.op === "remi") {
      const other = sym(insn.value);
      const m = insn.op === "muli" ? mulSym(rax, other) : divSym(rax, other, insn.op === "remi");
      if (!m) return null;
      rax = m;
    } else if (insn.op === "add" || insn.op === "sub" || insn.op === "mul" || insn.op === "div" || insn.op === "rem" || insn.op === "cmp") {
      if (insn.slot < 0 || insn.slot >= SLOTS) return null;
      const other = slots[insn.slot];
      if (insn.op === "add") rax = addSym(rax, other);
      else if (insn.op === "sub") rax = addSym(rax, negSym(other));
      else if (insn.op === "mul" || insn.op === "div" || insn.op === "rem") {
        const m = insn.op === "mul" ? mulSym(rax, other) : divSym(rax, other, insn.op === "rem");
        if (!m) return null;
        rax = m;
      } else rax = cmpSym(insn.cc, rax, other);
    } else if (insn.op === "neg") rax = negSym(rax);
    else if (insn.op === "cmpi") rax = cmpSym(insn.cc, rax, sym(insn.value));
    else if (insn.op === "arg") args[insn.i] = rax;
    else if (insn.op === "argslot") {
      if (insn.slot < 0 || insn.slot >= SLOTS) return null;
      args[insn.i] = slots[insn.slot];
    }
    else if (insn.op === "call") {
      const bits = [`call ${insn.foreign ? "c:" : ""}${insn.name}`];
      for (let i = 0; i < insn.n; i++) {
        if (!args[i]) return null;
        bits.push(canon(args[i] as Sym));
      }
      effects.push(bits.join(" "));
      rax = sym(0n, [[`c${calls}`, 1n]]);
      calls += 1;
    } else if (insn.op === "shield") {
      if (rax.terms.size === 0) {
        if (rax.c < -SAFE || rax.c > SAFE) return null;
      } else effects.push("shield");
    } else if (insn.op === "say") effects.push(`say ${canon(rax)}`);
    else if (insn.op === "ret") {
      effects.push(`ret ${canon(rax)}`);
      return { rax, effects };
    }
  }
  return { rax, effects };
}

function sameInsn(a: Insn, b: Insn): boolean {
  return JSON.stringify(a, replacer) === JSON.stringify(b, replacer);
}

function replacer(_key: string, value: unknown): unknown {
  return typeof value === "bigint" ? `${value}n` : value;
}

/** Accept a replacement instruction sequence only when it denotes the same
 *  result, the same stores, and the same calls and prints as the reference
 *  sequence. A call to a C function is not the same effect as a call to an
 *  Xae function. A sequence with branches is accepted only when it is identical
 *  to the reference, because this checker does not prove across jumps.
 *  A different checker may accept a proposal this one rejects, and only when
 *  that checker has proved the same result for every input. */
export function verifyInsns(reference: Insn[], proposed: Insn[]): Verdict {
  if (reference.length === proposed.length && reference.every((insn, i) => sameInsn(insn, proposed[i]))) return { ok: true };
  const left = simulate(reference);
  const right = simulate(proposed);
  if (!left || !right) return { ok: false, reason: "not proven" };
  if (canon(left.rax) !== canon(right.rax)) return { ok: false, reason: "result differs" };
  if (left.effects.join("|") !== right.effects.join("|")) return { ok: false, reason: "effects differ" };
  return { ok: true };
}

const FNV_OFFSET = 0x811c9dc5;
const FNV_PRIME = 0x01000193;

function mix(hash: number, n: number): number {
  return Math.imul(hash ^ n, FNV_PRIME);
}

function mixStr(hash: number, text: string): number {
  for (let i = 0; i < text.length; i++) hash = mix(hash, text.charCodeAt(i));
  return hash;
}

function hashInsns(insns: Insn[]): number {
  let hash = FNV_OFFSET;
  for (const insn of insns) {
    hash = mixStr(hash, insn.op);
    hash = mix(hash, 255);
    if ("slot" in insn) hash = mix(hash, insn.slot + 1);
    if ("value" in insn) {
      let value = insn.value;
      hash = mix(hash, value < 0n ? 1 : 2);
      if (value < 0n) value = -value;
      while (value > 0n) {
        hash = mix(hash, Number(value & 0xffn));
        value >>= 8n;
      }
    }
    if ("cc" in insn) hash = mixStr(hash, insn.cc);
    if ("i" in insn) hash = mix(hash, insn.i + 1);
    if ("n" in insn) hash = mix(hash, insn.n + 1);
    if ("name" in insn) hash = mixStr(hash, insn.name);
    if ("id" in insn) hash = mix(hash, insn.id + 1);
    if ("foreign" in insn && insn.foreign) hash = mix(hash, 7);
    if ("raw" in insn && insn.raw) hash = mix(hash, 11);
    if ("ref" in insn && insn.ref) hash = mix(hash, 13);
    if ("acc" in insn) hash = mix(hash, insn.acc + 1);
    if ("ind" in insn) hash = mix(hash, insn.ind + 1);
    if ("bound" in insn) hash = mix(hash, insn.bound + 1);
    if ("head" in insn) hash = mixStr(hash, insn.head);
    if ("slow" in insn) hash = mixStr(hash, insn.slow);
    if ("bare" in insn && insn.bare) hash = mix(hash, 17);
    if ("direct" in insn && insn.direct) hash = mix(hash, 23);
    if ("proven" in insn && insn.proven) hash = mix(hash, 19);
  }
  return hash >>> 0;
}

export function fingerprint(data: unknown): string {
  const hash = Array.isArray(data) && (data.length === 0 || (typeof data[0] === "object" && data[0] && "op" in data[0]))
    ? hashInsns(data as Insn[])
    : mixStr(FNV_OFFSET, JSON.stringify(data, replacer)) >>> 0;
  return hash.toString(16);
}

/** Run a proposal only after it passes `verify`. Otherwise the scratch value
 *  is dropped and `deterministic` is what the caller receives. */
export function seal<T, P>(opts: {
  predict: () => P | null;
  verify: (proposal: P) => Verdict;
  deterministic: () => T;
  realize: (proposal: P) => T | null;
}): { value: T; path: SealPath; reason?: string } {
  const scratch = opts.predict();
  if (scratch == null) return { value: opts.deterministic(), path: "deterministic" };
  const verdict = opts.verify(scratch);
  if (!verdict.ok) return { value: opts.deterministic(), path: "rolled-back", reason: verdict.reason };
  const committed = opts.realize(scratch);
  if (committed == null) return { value: opts.deterministic(), path: "rolled-back", reason: "unusable proposal" };
  return { value: committed, path: "committed" };
}
