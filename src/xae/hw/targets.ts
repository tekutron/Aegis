import type { Insn } from "./box.ts";

type FnEmit = { name: string; params: number; locals: number; scratch: number; insns: Insn[]; refs?: number[] };
type Image = { fns: FnEmit[]; main: FnEmit; host: boolean; strs: string[]; names: string[] };

const AARG = ["x0", "x1", "x2", "x3", "x4", "x5"];
const CC: Record<string, string> = { lt: "lt", le: "le", gt: "gt", ge: "ge", eq: "eq", ne: "ne" };

function textPoints(value: string): number {
  let n = 0;
  for (const _ch of value) n++;
  return n;
}

function gasText(value: string): string {
  let out = "";
  for (const byte of new TextEncoder().encode(value)) {
    if (byte === 0x5c || byte === 0x22) out += "\\" + String.fromCharCode(byte);
    else if (byte >= 32 && byte < 127) out += String.fromCharCode(byte);
    else out += "\\" + byte.toString(8).padStart(3, "0");
  }
  return out;
}

function bytes(fn: FnEmit): number {
  const raw = (fn.locals + fn.scratch + 6) * 8;
  return Math.max(16, (raw + 15) & ~15);
}

function amem(slot: number): string {
  return `[x29, #-${(slot + 1) * 8}]`;
}

function armLocal(name: string, macho: boolean): string {
  return macho && name.startsWith(".") ? name.slice(1) : name;
}

function armSym(name: string, macho: boolean): string {
  return macho ? `_${name}` : name;
}

function armPage(reg: string, name: string, macho: boolean): string[] {
  const label = armLocal(name, macho);
  return macho
    ? [`adrp ${reg}, ${label}@PAGE`, `add ${reg}, ${reg}, ${label}@PAGEOFF`]
    : [`adrp ${reg}, ${label}`, `add ${reg}, ${reg}, :lo12:${label}`];
}

function ashield(macho: boolean): string[] {
  const trap = armSym("xae_overflow", macho);
  return [
    ...armPage("x10", ".Lxae_hi", macho),
    "ldr x10, [x10]",
    "cmp x0, x10",
    `b.gt ${trap}`,
    ...armPage("x10", ".Lxae_lo", macho),
    "ldr x10, [x10]",
    "cmp x0, x10",
    `b.lt ${trap}`,
  ];
}

function aprint(fn: FnEmit, macho = false): string {
  const lines: string[] = [];
  const name = fn.name === "main" ? "main" : `xae_${fn.name}`;
  const sym = (item: string) => armSym(item, macho);
  const loc = (item: string) => armLocal(item, macho);
  const page = (reg: string, item: string) => armPage(reg, item, macho);
  const trap = sym("xae_overflow");
  if (macho) lines.push(".p2align 2");
  lines.push(`.globl ${sym(name)}`, `${sym(name)}:`);
  lines.push("stp x29, x30, [sp, #-16]!", "mov x29, sp", `sub sp, sp, #${bytes(fn)}`);
  for (let i = 0; i < fn.params; i++) {
    if (fn.refs?.includes(i)) lines.push(`str ${AARG[i]}, ${amem(i)}`);
    else lines.push(`mov x0, ${AARG[i]}`, ...ashield(macho), `str x0, ${amem(i)}`);
  }
  const temp = (i: number) => amem(fn.locals + fn.scratch + i);
  for (const insn of fn.insns) {
    if (insn.op === "imm") lines.push(`ldr x0, =${insn.value}`);
    else if (insn.op === "load") lines.push(`ldr x0, ${amem(insn.slot)}`);
    else if (insn.op === "shield") lines.push(...ashield(macho));
    else if (insn.op === "lit") lines.push(...page("x0", `.Lxae_s${insn.id}`), "ldr x10, =18014398509481984", "orr x0, x0, x10");
    else if (insn.op === "nul") lines.push(...page("x0", ".Lxae_null"), "ldr x10, =18014398509481984", "orr x0, x0, x10");
    else if (insn.op === "not") lines.push("mov x8, x0", ...page("x9", ".Lxae_null"), "ldr x10, =18014398509481984", "orr x9, x9, x10", "cmp x8, #0", "cset x0, eq", "cmp x8, x9", "cset x9, eq", "orr x0, x0, x9");
    else if (insn.op === "sym") lines.push(...page("x0", `.Lxae_n${insn.id}`));
    else if (insn.op === "store") {
      if (insn.dyn) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...ashield(macho), "1:");
      else if (!insn.proven && !insn.ref) lines.push(...ashield(macho));
      lines.push(`str x0, ${amem(insn.slot)}`);
    }
    else if (insn.op === "add") lines.push(`ldr x11, ${amem(insn.slot)}`, ...(insn.bare ? ["add x0, x0, x11"] : ["adds x0, x0, x11", `b.vs ${trap}`]));
    else if (insn.op === "sub") lines.push(`ldr x11, ${amem(insn.slot)}`, "subs x0, x0, x11", `b.vs ${trap}`);
    else if (insn.op === "mul") lines.push(`ldr x11, ${amem(insn.slot)}`, "mul x0, x0, x11");
    else if (insn.op === "addi") lines.push(`ldr x11, =${insn.value}`, ...(insn.bare ? ["add x0, x0, x11"] : ["adds x0, x0, x11", `b.vs ${trap}`]));
    else if (insn.op === "subi") lines.push(`ldr x11, =${insn.value}`, "subs x0, x0, x11", `b.vs ${trap}`);
    else if (insn.op === "muli") lines.push(`ldr x11, =${insn.value}`, "mul x0, x0, x11");
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`ldr x11, ${amem(insn.slot)}`, `cbz x11, ${trap}`, "sdiv x12, x0, x11");
      if (insn.op === "rem") lines.push("msub x0, x12, x11, x0");
      else lines.push("mov x0, x12");
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push(`b ${trap}`);
      else {
        lines.push(`ldr x11, =${insn.value}`, "sdiv x12, x0, x11");
        if (insn.op === "remi") lines.push("msub x0, x12, x11, x0");
        else lines.push("mov x0, x12");
      }
    } else if (insn.op === "neg") lines.push("negs x0, x0", `b.vs ${trap}`);
    else if (insn.op === "cmp") lines.push(`ldr x11, ${amem(insn.slot)}`, "cmp x0, x11", `cset x0, ${CC[insn.cc]}`);
    else if (insn.op === "cmpi") lines.push(`ldr x11, =${insn.value}`, "cmp x0, x11", `cset x0, ${CC[insn.cc]}`);
    else if (insn.op === "arg") lines.push(...(insn.raw ? [] : ashield(macho)), `str x0, ${temp(insn.i)}`);
    else if (insn.op === "argslot") lines.push(`ldr x0, ${amem(insn.slot)}`, ...(insn.raw ? [] : ashield(macho)), `str x0, ${temp(insn.i)}`);
    else if (insn.op === "call") {
      if (!insn.direct) for (let i = 0; i < insn.n; i++) lines.push(`ldr ${AARG[i]}, ${temp(i)}`);
      lines.push(`bl ${sym(insn.foreign ? insn.name : `xae_${insn.name}`)}`);
    }     else if (insn.op === "say") {
      if (insn.ref || insn.dyn) lines.push(`bl ${sym("xaert_say")}`);
      else {
        if (!insn.proven) lines.push(...ashield(macho));
        if (macho) lines.push("sub sp, sp, #16", "str x0, [sp]", ...page("x0", ".Lxae_fmt"), `bl ${sym("printf")}`, "add sp, sp, #16");
        else lines.push("mov x1, x0", ...page("x0", ".Lxae_fmt"), "bl printf");
      }
    } else if (insn.op === "ret") {
      if (insn.dyn) lines.push("asr x10, x0, #54", "cmp x10, #1", "b.eq 1f", ...ashield(macho), "1:");
      else if (!insn.proven && !insn.ref) lines.push(...ashield(macho));
      lines.push("mov sp, x29", "ldp x29, x30, [sp], #16", "ret");
    }
    else if (insn.op === "label") lines.push(`${loc(insn.name)}:`);
    else if (insn.op === "jmp") lines.push(`b ${loc(insn.name)}`);
    else if (insn.op === "jz") lines.push(`cbz x0, ${loc(insn.name)}`, ...page("x9", ".Lxae_null"), "ldr x10, =18014398509481984", "orr x9, x9, x10", "cmp x0, x9", `b.eq ${loc(insn.name)}`);
    else if (insn.op === "trap") lines.push(`b ${trap}`);
    else if (insn.op === "pcount") {
      const mem = amem(insn.slot);
      const id = insn.slow.replace(/\W/g, "");
      lines.push(
        `ldr x0, ${mem}`,
        "cmp x0, #1",
        `b.gt ${loc(`.Lpa${id}`)}`,
        "mov x0, #0",
        `b ${loc(`.Lpe${id}`)}`,
        `${loc(`.Lpa${id}`)}:`,
        "stp x19, x20, [sp, #-16]!",
        `ldr x0, ${mem}`,
        "mov x20, x0",
        `bl ${sym("malloc")}`,
        `cbz x0, ${loc(`.Lpf${id}`)}`,
        "mov x19, x0",
        "mov x1, #0",
        `${loc(`.Lpz${id}`)}:`,
        "cmp x1, x20",
        `b.ge ${loc(`.Lps${id}`)}`,
        "strb wzr, [x19, x1]",
        "add x1, x1, #1",
        `b ${loc(`.Lpz${id}`)}`,
        `${loc(`.Lps${id}`)}:`,
        "mov x2, #2",
        `${loc(`.Lpp${id}`)}:`,
        "mul x3, x2, x2",
        "cmp x3, x20",
        `b.ge ${loc(`.Lpn${id}`)}`,
        "ldrb w4, [x19, x2]",
        `cbnz w4, ${loc(`.Lpi${id}`)}`,
        "mov x1, x3",
        `${loc(`.Lpm${id}`)}:`,
        "cmp x1, x20",
        `b.ge ${loc(`.Lpi${id}`)}`,
        "mov w4, #1",
        "strb w4, [x19, x1]",
        "add x1, x1, x2",
        `b ${loc(`.Lpm${id}`)}`,
        `${loc(`.Lpi${id}`)}:`,
        "add x2, x2, #1",
        `b ${loc(`.Lpp${id}`)}`,
        `${loc(`.Lpn${id}`)}:`,
        "mov x0, #0",
        "mov x2, #2",
        `${loc(`.Lpk${id}`)}:`,
        "cmp x2, x20",
        `b.ge ${loc(`.Lpq${id}`)}`,
        "ldrb w4, [x19, x2]",
        `cbnz w4, ${loc(`.Lpj${id}`)}`,
        "add x0, x0, #1",
        `${loc(`.Lpj${id}`)}:`,
        "add x2, x2, #1",
        `b ${loc(`.Lpk${id}`)}`,
        `${loc(`.Lpq${id}`)}:`,
        "mov x20, x0",
        "mov x0, x19",
        `bl ${sym("free")}`,
        "mov x0, x20",
        "ldp x19, x20, [sp], #16",
        `b ${loc(`.Lpe${id}`)}`,
        `${loc(`.Lpf${id}`)}:`,
        "ldp x19, x20, [sp], #16",
        `b ${loc(insn.slow)}`,
        `${loc(`.Lpe${id}`)}:`,
      );
    }
    else if (insn.op === "stepsum") {
      lines.push(`${loc(insn.head)}:`, `ldr x11, ${amem(insn.ind)}`, `ldr x12, ${amem(insn.acc)}`, "add x12, x12, x11", `str x12, ${amem(insn.acc)}`, "add x11, x11, #1", `str x11, ${amem(insn.ind)}`, `ldr x13, ${amem(insn.bound)}`, "cmp x11, x13", `b.lt ${loc(insn.head)}`);
    }
    else if (insn.op === "jf" || insn.op === "jfi") {
      const cond = insn.cc === "lt" ? "ge" : insn.cc === "le" ? "gt" : insn.cc === "gt" ? "le" : insn.cc === "ge" ? "lt" : insn.cc === "eq" ? "ne" : "eq";
      if (insn.op === "jf") lines.push(`ldr x11, ${amem(insn.slot)}`, "cmp x0, x11", `b.${cond} ${loc(insn.name)}`);
      else lines.push(`ldr x11, =${insn.value}`, "cmp x0, x11", `b.${cond} ${loc(insn.name)}`);
    } else if (insn.op === "inrange") lines.push(`ldr x0, ${amem(insn.slot)}`, ...ashield(macho), `str x0, ${amem(insn.slot)}`);
  }
  return lines.map((line) => (line.endsWith(":") || line.startsWith(".") ? line : `  ${line}`)).join("\n");
}

export function assembleArm64(image: Image): string {
  return [
    ".section .rodata",
    ".Lxae_fmt:",
    '  .asciz "%ld\\n"',
    ".Lxae_hi:",
    "  .quad 9007199254740991",
    ".Lxae_lo:",
    "  .quad -9007199254740991",
    ".balign 8",
    ".Lxae_null:",
    "  .quad 5",
    "  .quad 0",
    ...image.strs.flatMap((text, i) => [".balign 8", `.Lxae_s${i}:`, "  .quad 1", `  .quad ${textPoints(text)}`, `  .asciz "${gasText(text)}"`]),
    ...image.names.flatMap((text, i) => [`.Lxae_n${i}:`, `  .asciz "${gasText(text)}"`]),
    ".text",
    ...image.fns.map((fn) => aprint(fn)),
    ...(image.host ? [aprint(image.main)] : []),
    ".globl xae_overflow",
    "xae_overflow:",
    "  mov w0, #1",
    "  bl exit",
    "",
  ].join("\n");
}

// Apple arm64. x18 is left untouched: the platform reserves it.
// printf is variadic, so the number is stored at [sp], not passed in x1.
// Every global symbol has the Mach-O underscore prefix. libSystem supplies _printf, _exit, _malloc, and _free.
export function assembleMachO(image: Image): string {
  const data = (label: string, body: string[]) => [".p2align 3", `${armLocal(label, true)}:`, ...body];
  return [
    ".section __TEXT,__text,regular,pure_instructions",
    ...image.fns.map((fn) => aprint(fn, true)),
    ...(image.host ? [aprint(image.main, true)] : []),
    ".globl _xae_overflow",
    ".p2align 2",
    "_xae_overflow:",
    "  mov w0, #1",
    "  bl _exit",
    ".section __TEXT,__const",
    ...data(".Lxae_fmt", ['  .asciz "%ld\\n"']),
    ...data(".Lxae_hi", ["  .quad 9007199254740991"]),
    ...data(".Lxae_lo", ["  .quad -9007199254740991"]),
    ...data(".Lxae_null", ["  .quad 5", "  .quad 0"]),
    ...image.strs.flatMap((text, i) => data(`.Lxae_s${i}`, ["  .quad 1", `  .quad ${textPoints(text)}`, `  .asciz "${gasText(text)}"`])),
    ...image.names.flatMap((text, i) => data(`.Lxae_n${i}`, [`  .asciz "${gasText(text)}"`])),
    "",
  ].join("\n");
}

function pshield(reg: string): string[] {
  return [
    `setp.gt.s64 %p0, ${reg}, 9007199254740991;`,
    "@%p0 trap;",
    `setp.lt.s64 %p0, ${reg}, -9007199254740991;`,
    "@%p0 trap;",
  ];
}

function pprint(fn: FnEmit): string {
  const name = fn.name === "main" ? "xae_main" : `xae_${fn.name}`;
  const params = Array.from({ length: fn.params }, (_, i) => `.reg .b64 %p${i}`).join(", ");
  const lines = [
    `.visible .func (.reg .b64 %ret) ${name}(${params})`,
    "{",
    "  .reg .b64 %a;",
    `  .reg .b64 %s<${Math.max(8, fn.locals + fn.scratch + 8)}>;`,
    "  .reg .pred %p0;",
    "  .reg .pred %p1;",
  ];
  for (let i = 0; i < fn.params; i++) lines.push(`  mov.b64 %s${i}, %p${i};`);
  const slot = (n: number) => `%s${n}`;
  for (const insn of fn.insns) {
    if (insn.op === "imm") lines.push(`  mov.b64 %a, ${insn.value};`);
    else if (insn.op === "load") lines.push(`  mov.b64 %a, ${slot(insn.slot)};`);
    else if (insn.op === "shield") lines.push(...pshield("%a").map((l) => `  ${l}`));
    else if (insn.op === "lit" || insn.op === "sym") lines.push(`  mov.b64 %a, ${insn.id};`);
    else if (insn.op === "nul") lines.push("  mov.b64 %a, 18014398509481984;");
    else if (insn.op === "not") lines.push("  setp.eq.s64 %p0, %a, 0;", "  setp.eq.s64 %p1, %a, 18014398509481984;", "  or.pred %p0, %p0, %p1;", "  selp.b64 %a, 1, 0, %p0;");
    else if (insn.op === "store") {
      if (!insn.proven && !insn.ref) lines.push(...pshield("%a").map((l) => `  ${l}`));
      lines.push(`  mov.b64 ${slot(insn.slot)}, %a;`);
    }
    else if (insn.op === "add") lines.push(`  add.s64 %a, %a, ${slot(insn.slot)};`);
    else if (insn.op === "sub") lines.push(`  sub.s64 %a, %a, ${slot(insn.slot)};`);
    else if (insn.op === "mul") lines.push(`  mul.lo.s64 %a, %a, ${slot(insn.slot)};`);
    else if (insn.op === "addi") lines.push(`  add.s64 %a, %a, ${insn.value};`);
    else if (insn.op === "subi") lines.push(`  sub.s64 %a, %a, ${insn.value};`);
    else if (insn.op === "muli") lines.push(`  mul.lo.s64 %a, %a, ${insn.value};`);
    else if (insn.op === "div" || insn.op === "rem") {
      lines.push(`  setp.eq.s64 %p0, ${slot(insn.slot)}, 0;`, "  @%p0 trap;");
      lines.push(insn.op === "div" ? `  div.s64 %a, %a, ${slot(insn.slot)};` : `  rem.s64 %a, %a, ${slot(insn.slot)};`);
    } else if (insn.op === "divi" || insn.op === "remi") {
      if (insn.value === 0n) lines.push("  trap;");
      else lines.push(insn.op === "divi" ? `  div.s64 %a, %a, ${insn.value};` : `  rem.s64 %a, %a, ${insn.value};`);
    }
    else if (insn.op === "neg") lines.push("  neg.s64 %a, %a;");
    else if (insn.op === "cmp") lines.push(`  setp.${insn.cc === "lt" ? "lt" : insn.cc === "le" ? "le" : insn.cc === "gt" ? "gt" : insn.cc === "ge" ? "ge" : insn.cc === "eq" ? "eq" : "ne"}.s64 %p0, %a, ${slot(insn.slot)};`, "  selp.b64 %a, 1, 0, %p0;");
    else if (insn.op === "cmpi") lines.push(`  setp.${insn.cc === "eq" ? "eq" : insn.cc === "ne" ? "ne" : insn.cc === "lt" ? "lt" : insn.cc === "le" ? "le" : insn.cc === "gt" ? "gt" : "ge"}.s64 %p0, %a, ${insn.value};`, "  selp.b64 %a, 1, 0, %p0;");
    else if (insn.op === "arg") lines.push(`  mov.b64 %s${fn.locals + fn.scratch + insn.i}, %a;`);
    else if (insn.op === "argslot") lines.push(`  mov.b64 %s${fn.locals + fn.scratch + insn.i}, ${slot(insn.slot)};`);
    else if (insn.op === "call") {
      if (insn.direct) lines.push(`  mov.b64 %s${fn.locals + fn.scratch}, %a;`);
      const args = insn.direct
        ? `%s${fn.locals + fn.scratch}`
        : Array.from({ length: insn.n }, (_, i) => `%s${fn.locals + fn.scratch + i}`).join(", ");
      lines.push(`  call (%a), ${insn.foreign ? insn.name : `xae_${insn.name}`}, (${args});`);
    }
    else if (insn.op === "say") lines.push("  // say has no device printf on this target");
    else if (insn.op === "ret") {
      if (!insn.proven) lines.push(...pshield("%a").map((l) => `  ${l}`));
      lines.push("  mov.b64 %ret, %a;", "  ret;");
    }
    else if (insn.op === "label") lines.push(`${insn.name}:`);
    else if (insn.op === "jmp") lines.push(`  bra ${insn.name};`);
    else if (insn.op === "jz") lines.push("  setp.eq.s64 %p0, %a, 0;", `  @%p0 bra ${insn.name};`, "  setp.eq.s64 %p0, %a, 18014398509481984;", `  @%p0 bra ${insn.name};`);
    else if (insn.op === "trap") lines.push("  trap;");
    else if (insn.op === "pcount") lines.push(`  bra ${insn.slow};`);
    else if (insn.op === "stepsum") {
      lines.push(
        `${insn.head}:`,
        `  add.s64 ${slot(insn.acc)}, ${slot(insn.acc)}, ${slot(insn.ind)};`,
        `  add.s64 ${slot(insn.ind)}, ${slot(insn.ind)}, 1;`,
        `  setp.lt.s64 %p0, ${slot(insn.ind)}, ${slot(insn.bound)};`,
        `  @%p0 bra ${insn.head};`,
      );
    }
    else if (insn.op === "jf" || insn.op === "jfi") {
      const cond = insn.cc === "lt" ? "ge" : insn.cc === "le" ? "gt" : insn.cc === "gt" ? "le" : insn.cc === "ge" ? "lt" : insn.cc === "eq" ? "ne" : "eq";
      const right = insn.op === "jf" ? slot(insn.slot) : `${insn.value}`;
      lines.push(`  setp.${cond}.s64 %p0, %a, ${right};`, `  @%p0 bra ${insn.name};`);
    } else if (insn.op === "inrange") {
      lines.push(`  mov.b64 %a, ${slot(insn.slot)};`, ...pshield("%a").map((l) => `  ${l}`), `  mov.b64 ${slot(insn.slot)}, %a;`);
    }
  }
  lines.push("}");
  return lines.join("\n");
}

export function assemblePtx(image: Image): string {
  return [".version 8.5", ".target sm_75", ".address_size 64", ...image.fns.map(pprint), ...(image.host ? [pprint(image.main)] : []), ""].join("\n");
}
