import type { Insn } from "./box.ts";
import { readFileSync } from "node:fs";

export type MetalFn = { name: string; params: number; insns: Insn[] };

const SAFE = "9007199254740991LL";

const HOST_OPS = new Set(["call", "say", "lit", "nul", "sym", "not", "pcount", "stepsum", "arg", "argslot"]);

function needsCpu(insns: Insn[]): boolean {
  return insns.some((insn) => HOST_OPS.has(insn.op));
}

function kernelName(name: string): string {
  return name === "main" ? "xae_main" : `xae_${name}`;
}

/** Integer Xae functions become MSL kernels. A function that calls, prints, or
 *  builds a heap value is marked for the CPU interpreter instead. */
export function assembleMetal(fns: MetalFn[]): string {
  const body = fns.map(emitFn).join("\n");
  return ["#include <metal_stdlib>", "using namespace metal;", "", body].join("\n");
}

function emitFn(fn: MetalFn): string {
  const name = kernelName(fn.name);
  if (needsCpu(fn.insns)) {
    return [
      `// ${name} calls the host or builds a heap value, so runKernel executes it on the CPU.`,
      `kernel void ${name}(device long *out [[buffer(0)]], uint tid [[thread_position_in_grid]]) {`,
      "  if (tid == 0) *out = 0;",
      "}",
      "",
    ].join("\n");
  }
  const labels = new Map<string, number>();
  fn.insns.forEach((insn, index) => {
    if (insn.op === "label") labels.set(insn.name, index);
  });
  const lines = [
    `kernel void ${name}(device const long *args [[buffer(0)]], device long *out [[buffer(1)]], uint tid [[thread_position_in_grid]]) {`,
    "  if (tid != 0) return;",
    "  long slot[64];",
    "  long rax = 0;",
    `  for (int i = 0; i < ${fn.params}; i++) slot[i] = args[i];`,
    "  int ip = 0;",
    `  while (ip >= 0 && ip < ${fn.insns.length}) {`,
    "    int here = ip;",
    "    ip = ip + 1;",
  ];
  fn.insns.forEach((insn, index) => {
    const step = emitInsn(insn, index, labels);
    if (step) lines.push(`    if (here == ${index}) { ${step} }`);
  });
  lines.push("  }", "  *out = rax;", "}", "");
  return lines.join("\n");
}

function emitInsn(insn: Insn, _index: number, labels: Map<string, number>): string {
  const jump = (name: string) => {
    const at = labels.get(name);
    return at === undefined ? "ip = -1;" : `ip = ${at};`;
  };
  if (insn.op === "imm") return `rax = ${lit(insn.value)};`;
  if (insn.op === "load") return `rax = slot[${insn.slot}];`;
  if (insn.op === "store") return `slot[${insn.slot}] = rax;`;
  if (insn.op === "add") return `rax = rax + slot[${insn.slot}];`;
  if (insn.op === "sub") return `rax = rax - slot[${insn.slot}];`;
  if (insn.op === "mul") return `rax = rax * slot[${insn.slot}];`;
  if (insn.op === "addi") return `rax = rax + ${lit(insn.value)};`;
  if (insn.op === "subi") return `rax = rax - ${lit(insn.value)};`;
  if (insn.op === "muli") return `rax = rax * ${lit(insn.value)};`;
  if (insn.op === "div" || insn.op === "rem") {
    const op = insn.op === "div" ? "/" : "%";
    return `if (slot[${insn.slot}] == 0) { *out = 0; return; } rax = rax ${op} slot[${insn.slot}];`;
  }
  if (insn.op === "divi" || insn.op === "remi") {
    if (insn.value === 0n) return "*out = 0; return;";
    const op = insn.op === "divi" ? "/" : "%";
    return `rax = rax ${op} ${lit(insn.value)};`;
  }
  if (insn.op === "neg") return "rax = -rax;";
  if (insn.op === "cmp") return `rax = (rax ${cmp(insn.cc)} slot[${insn.slot}]) ? 1 : 0;`;
  if (insn.op === "cmpi") return `rax = (rax ${cmp(insn.cc)} ${lit(insn.value)}) ? 1 : 0;`;
  if (insn.op === "jmp") return jump(insn.name);
  if (insn.op === "jz") return `if (rax == 0) { ${jump(insn.name)} }`;
  if (insn.op === "jf" || insn.op === "jfi") {
    const right = insn.op === "jf" ? `slot[${insn.slot}]` : lit(insn.value);
    return `if (!(rax ${cmp(insn.cc)} ${right})) { ${jump(insn.name)} }`;
  }
  if (insn.op === "label") return "";
  if (insn.op === "ret") return "*out = rax; return;";
  if (insn.op === "trap") return "*out = 0; return;";
  if (insn.op === "shield" || insn.op === "inrange") return `if (rax > ${SAFE} || rax < -${SAFE}) { *out = 0; return; }`;
  return "*out = 0; return;";
}

function lit(value: bigint): string {
  return value > 2147483647n || value < -2147483648n ? `${value}LL` : `${value}`;
}

function cmp(cc: string): string {
  if (cc === "lt") return "<";
  if (cc === "le") return "<=";
  if (cc === "gt") return ">";
  if (cc === "ge") return ">=";
  if (cc === "eq") return "==";
  return "!=";
}

const INFERENCE = ["gemm_f32", "gemv_f32", "gemm_f16", "gemv_f16", "gemv_q8", "gemv_q4", "rmsnorm", "softmax", "rope", "silu", "gelu", "kv_attend"];

/** Structural check used where the Metal compiler is not installed. */
export function checkMsl(source: string): string | null {
  let brace = 0;
  let paren = 0;
  let bracket = 0;
  let line = 1;
  for (let i = 0; i < source.length; i++) {
    const ch = source[i];
    const next = source[i + 1];
    if (ch === "/" && next === "/") {
      while (i < source.length && source[i] !== "\n") i++;
      line++;
      continue;
    }
    if (ch === "/" && next === "*") {
      i += 2;
      while (i + 1 < source.length && !(source[i] === "*" && source[i + 1] === "/")) {
        if (source[i] === "\n") line++;
        i++;
      }
      i++;
      continue;
    }
    if (ch === '"') {
      i++;
      while (i < source.length && source[i] !== '"') {
        if (source[i] === "\\") i++;
        i++;
      }
      continue;
    }
    if (ch === "\n") line++;
    else if (ch === "{") brace++;
    else if (ch === "}") {
      brace--;
      if (brace < 0) return `extra } at line ${line}`;
    } else if (ch === "(") paren++;
    else if (ch === ")") {
      paren--;
      if (paren < 0) return `extra ) at line ${line}`;
    } else if (ch === "[") bracket++;
    else if (ch === "]") {
      bracket--;
      if (bracket < 0) return `extra ] at line ${line}`;
    }
  }
  if (brace !== 0 || paren !== 0 || bracket !== 0) return "unbalanced brackets";
  for (const name of INFERENCE) {
    if (!source.includes(`kernel void ${name}`)) return `missing kernel ${name}`;
  }
  return null;
}

export function inferenceLibrary(path = "src/xae/hw/infer.metal"): string {
  return readFileSync(path, "utf8");
}
