import type { Expr, Stmt } from "./ast.ts";
import { AegisError } from "./errors.ts";
import { absorbPermit, freshLimits, type Limits } from "./limits.ts";
import { parse } from "./parser.ts";

let caps = freshLimits();

function prelude(limits: Limits): string {
  return `#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int aegis_steps;
static int aegis_lines;
static int aegis_depth;

static double aegis_fail(const char *message) {
  fprintf(stderr, "%s\\n", message);
  exit(1);
}

static void aegis_tick(void) {
  if (++aegis_steps > ${limits.steps}) aegis_fail("shield stopped the program — too many steps");
}

static void aegis_say(double value) {
  if (++aegis_lines > ${limits.lines}) aegis_fail("shield stopped the program — too much output");
  printf("%.0f\\n", value);
}

static double aegis_add(double a, double b) {
  double s = a + b;
  if (a == trunc(a) && b == trunc(b) && (s > 9007199254740991.0 || s < -9007199254740991.0)) {
    aegis_fail("integer overflow");
  }
  return s;
}

static double aegis_sub(double a, double b) { return aegis_add(a, -b); }

static double aegis_mul(double a, double b) {
  double s = a * b;
  if (a == trunc(a) && b == trunc(b) && (s > 9007199254740991.0 || s < -9007199254740991.0)) {
    aegis_fail("integer overflow");
  }
  return s;
}

static double aegis_div(double a, double b) {
  if (b == 0) aegis_fail("division by zero");
  return a / b;
}

static double aegis_mod(double a, double b) {
  if (b == 0) aegis_fail("modulo by zero");
  return fmod(a, b);
}

static void aegis_range(double start, double end, double step) {
  double count = 0;
  if (start != trunc(start) || end != trunc(end) || step != trunc(step)) aegis_fail("range() expects an integer");
  if (step == 0) aegis_fail("range() step cannot be 0");
  if (step > 0 && end > start) count = ceil((end - start) / step);
  else if (step < 0 && start > end) count = ceil((start - end) / -step);
  if (count > ${limits.range}) aegis_fail("range() is too large");
}
`;
}

function cString(value: string): string {
  const bytes = new TextEncoder().encode(value);
  let out = '"';
  for (const b of bytes) {
    if (b === 0x5c || b === 0x22) out += "\\" + String.fromCharCode(b);
    else if (b === 0x0a) out += "\\n";
    else if (b === 0x0d) out += "\\r";
    else if (b === 0x09) out += "\\t";
    else if (b >= 32 && b < 127 && b !== 0x3f) out += String.fromCharCode(b);
    else out += "\\" + b.toString(8).padStart(3, "0");
  }
  return out + '"';
}

export function emitC(source: string): string {
  const stmts = parse(source);
  caps = freshLimits();
  const seen = new Set<string>();
  for (const stmt of stmts) if (stmt.type === "permit") absorbPermit(caps, seen, stmt);
  const out: string[] = [prelude(caps)];
  const fns = stmts.filter((stmt) => stmt.type === "fn");
  const rest = stmts.filter((stmt) => stmt.type !== "fn" && stmt.type !== "permit");
  for (const stmt of stmts) {
    if (stmt.type !== "fn" && stmt.type !== "permit" && stmt.type !== "let" && stmt.type !== "say" && stmt.type !== "expr") {
      throw new AegisError("this port only lifts functions, lets, and say", stmt.line, stmt.col);
    }
  }
  for (const fn of fns) {
    if (fn.type !== "fn") continue;
    const args = fn.params.map((name) => `double ${cName(name)}`).join(", ");
    out.push(`static double ${cName(fn.name)}(${args}) {`);
    out.push(`  if (++aegis_depth > ${caps.depth}) aegis_fail("shield stopped the program — call stack too deep");`);
    out.push(emitStmts(fn.body, 1));
    out.push("  aegis_depth--;");
    out.push("  return 0;");
    out.push("}");
  }
  out.push("int main(void) {");
  out.push(emitStmts(rest, 1));
  out.push("  return 0;");
  out.push("}");
  return out.join("\n");
}

function emitStmts(stmts: Stmt[], indent: number): string {
  return stmts.map((stmt) => emitStmt(stmt, indent)).join("\n");
}

function emitStmt(stmt: Stmt, indent: number): string {
  const pad = "  ".repeat(indent);
  switch (stmt.type) {
    case "let":
      return `${pad}double ${cName(stmt.name)} = ${emitExpr(stmt.expr)};`;
    case "assign":
      return `${pad}${cName(stmt.name)} = ${emitExpr(stmt.expr)};`;
    case "say":
      return `${pad}aegis_say(${emitExpr(stmt.expr)});`;
    case "return":
      return `${pad}{ aegis_depth--; return ${stmt.expr ? emitExpr(stmt.expr) : "0"}; }`;
    case "guard": {
      const message = stmt.message?.type === "string" ? stmt.message.value : "guard failed";
      return `${pad}if (!(${emitExpr(stmt.expr)})) aegis_fail(${cString(message)});`;
    }
    case "if": {
      const otherwise = stmt.else ? ` else {\n${emitStmts(stmt.else, indent + 1)}\n${pad}}` : "";
      return `${pad}if (${emitExpr(stmt.cond)}) {\n${emitStmts(stmt.then, indent + 1)}\n${pad}}${otherwise}`;
    }
    case "while":
      return `${pad}while (${emitExpr(stmt.cond)}) {\n${pad}  aegis_tick();\n${emitStmts(stmt.body, indent + 1)}\n${pad}}`;
    case "for":
      return emitFor(stmt, indent);
    case "block":
      return `${pad}{\n${emitStmts(stmt.body, indent + 1)}\n${pad}}`;
    case "expr":
      return `${pad}${emitExpr(stmt.expr)};`;
    default:
      throw new AegisError("this statement has no C port yet", stmt.line, stmt.col);
  }
}

function emitFor(stmt: Extract<Stmt, { type: "for" }>, indent: number): string {
  const pad = "  ".repeat(indent);
  if (stmt.expr.type !== "call" || stmt.expr.callee.type !== "ident" || stmt.expr.callee.name !== "range") {
    throw new AegisError("this port only lifts for-in range", stmt.line, stmt.col);
  }
  const args = stmt.expr.args;
  const start = args.length === 1 ? "0" : emitExpr(args[0]);
  const end = emitExpr(args.length === 1 ? args[0] : args[1]);
  const step = args.length === 3 ? emitExpr(args[2]) : "1";
  const i = cName(stmt.name);
  return `${pad}{
${pad}  double ${i}_start = ${start}, ${i}_end = ${end}, ${i}_step = ${step};
${pad}  aegis_range(${i}_start, ${i}_end, ${i}_step);
${pad}  if (${i}_step > 0) {
${pad}    for (double ${i} = ${i}_start; ${i} < ${i}_end; ${i} = aegis_add(${i}, ${i}_step)) {
${pad}      aegis_tick();
${emitStmts(stmt.body, indent + 3)}
${pad}    }
${pad}  } else {
${pad}    for (double ${i} = ${i}_start; ${i} > ${i}_end; ${i} = aegis_add(${i}, ${i}_step)) {
${pad}      aegis_tick();
${emitStmts(stmt.body, indent + 3)}
${pad}    }
${pad}  }
${pad}}`;
}

function emitExpr(expr: Expr): string {
  switch (expr.type) {
    case "number":
      return Number.isInteger(expr.value) ? `${expr.value}.0` : String(expr.value);
    case "bool":
      return expr.value ? "1" : "0";
    case "null":
      return "0";
    case "ident":
      return cName(expr.name);
    case "unary":
      return expr.op === "-" ? `(-${emitExpr(expr.expr)})` : `(!${emitExpr(expr.expr)})`;
    case "binary":
      return emitBinary(expr);
    case "call":
      if (expr.callee.type !== "ident") {
        throw new AegisError("this port only calls named functions", expr.line, expr.col);
      }
      return `${cName(expr.callee.name)}(${expr.args.map(emitExpr).join(", ")})`;
    default:
      throw new AegisError("this expression has no C port yet", expr.line, expr.col);
  }
}

function emitBinary(expr: Extract<Expr, { type: "binary" }>): string {
  const left = emitExpr(expr.left);
  const right = emitExpr(expr.right);
  if (expr.op === "+") return `aegis_add(${left}, ${right})`;
  if (expr.op === "-") return `aegis_sub(${left}, ${right})`;
  if (expr.op === "*") return `aegis_mul(${left}, ${right})`;
  if (expr.op === "/") return `aegis_div(${left}, ${right})`;
  if (expr.op === "%") return `aegis_mod(${left}, ${right})`;
  if (expr.op === "and") return `(${left} ? ${right} : ${left})`;
  if (expr.op === "or") return `(${left} ? ${left} : ${right})`;
  const op = expr.op === "==" ? "==" : expr.op === "!=" ? "!=" : expr.op;
  if (op === "is") throw new AegisError("this port does not lift 'is' yet", expr.line, expr.col);
  return `(${left} ${op} ${right})`;
}

function cName(name: string): string {
  return `a_${name}`;
}
