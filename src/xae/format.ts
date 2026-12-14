import type { BinOp, Expr, Stmt } from "./ast.ts";
import { parse } from "./parser.ts";

export type Form = "compact" | "human";

const PREC: Record<BinOp, number> = {
  or: 1,
  and: 2,
  is: 3,
  "==": 3,
  "!=": 3,
  "<": 3,
  "<=": 3,
  ">": 3,
  ">=": 3,
  "+": 4,
  "-": 4,
  "*": 5,
  "/": 5,
  "%": 5,
};

/** Pretty-print a program. `compact` is the canonical AI form. `human` puts `fn`, `let`, and `return` back. */
export function format(source: string, form: Form = "compact"): string {
  return printStmts(parse(source), form, 0).replace(/\n{3,}/g, "\n\n").trimEnd() + "\n";
}

function printStmts(stmts: Stmt[], form: Form, indent: number): string {
  return stmts.map((stmt) => printStmt(stmt, form, indent, false)).join("\n");
}

function printStmt(stmt: Stmt, form: Form, indent: number, last: boolean): string {
  const pad = "  ".repeat(indent);
  if (stmt.type === "fn") {
    const head = form === "human" ? `fn ${stmt.name}` : stmt.name;
    const body = stmt.body.map((item, index) => printStmt(item, form, indent + 1, index === stmt.body.length - 1)).join("\n");
    return `${pad}${head}(${stmt.params.join(", ")}) {\n${body}\n${pad}}`;
  }
  if (stmt.type === "let") {
    const name = form === "human" ? `let ${stmt.name}` : stmt.name;
    return `${pad}${name} = ${printExpr(stmt.expr, 0)}`;
  }
  if (stmt.type === "assign") return `${pad}${stmt.name} = ${printExpr(stmt.expr, 0)}`;
  if (stmt.type === "indexAssign") return `${pad}${printExpr(stmt.target, 6)}[${printExpr(stmt.index, 0)}] = ${printExpr(stmt.expr, 0)}`;
  if (stmt.type === "fieldAssign") return `${pad}${printExpr(stmt.target, 6)}.${stmt.name} = ${printExpr(stmt.expr, 0)}`;
  if (stmt.type === "say") return `${pad}say ${printExpr(stmt.expr, 0)}`;
  if (stmt.type === "return") {
    if (!stmt.expr) return `${pad}return`;
    if (form === "compact" && last) return `${pad}${printExpr(stmt.expr, 0)}`;
    return `${pad}return ${printExpr(stmt.expr, 0)}`;
  }
  if (stmt.type === "guard") {
    const message = stmt.message ? ` : ${printExpr(stmt.message, 0)}` : "";
    return `${pad}guard ${printExpr(stmt.expr, 0)}${message}`;
  }
  if (stmt.type === "expr") return `${pad}${printExpr(stmt.expr, 0)}`;
  if (stmt.type === "if") {
    const then = stmt.then.map((item) => printStmt(item, form, indent + 1, false)).join("\n");
    let text = `${pad}if ${printExpr(stmt.cond, 0)} {\n${then}\n${pad}}`;
    if (stmt.else) {
      if (stmt.else.length === 1 && stmt.else[0].type === "if") text += ` else ${printStmt(stmt.else[0], form, indent, false).trimStart()}`;
      else {
        const other = stmt.else.map((item) => printStmt(item, form, indent + 1, false)).join("\n");
        text += ` else {\n${other}\n${pad}}`;
      }
    }
    return text;
  }
  if (stmt.type === "while") {
    const body = stmt.body.map((item) => printStmt(item, form, indent + 1, false)).join("\n");
    return `${pad}while ${printExpr(stmt.cond, 0)} {\n${body}\n${pad}}`;
  }
  if (stmt.type === "for") {
    const body = stmt.body.map((item) => printStmt(item, form, indent + 1, false)).join("\n");
    return `${pad}for ${stmt.name} in ${printExpr(stmt.expr, 0)} {\n${body}\n${pad}}`;
  }
  if (stmt.type === "extern") return `${pad}extern fn ${stmt.name}(${stmt.params.join(", ")})`;
  if (stmt.type === "permit") return `${pad}permit ${stmt.name}${stmt.amount === null ? "" : ` ${stmt.amount}`}`;
  const body = stmt.body.map((item) => printStmt(item, form, indent + 1, false)).join("\n");
  return `${pad}{\n${body}\n${pad}}`;
}

function printExpr(expr: Expr, parent: number): string {
  if (expr.type === "number") return Number.isInteger(expr.value) ? String(expr.value) : String(expr.value);
  if (expr.type === "string") return quote(expr.value);
  if (expr.type === "bool") return expr.value ? "true" : "false";
  if (expr.type === "null") return "null";
  if (expr.type === "ident") return expr.name;
  if (expr.type === "list") return `[${expr.items.map((item) => printExpr(item, 0)).join(", ")}]`;
  if (expr.type === "vec") return `vec [${expr.items.map((item) => printExpr(item, 0)).join(", ")}]`;
  if (expr.type === "seal") return `seal {${expr.fields.map((field) => `${field.name}: ${printExpr(field.expr, 0)}`).join(", ")}}`;
  if (expr.type === "unary") {
    const text = `${expr.op === "not" ? "not " : "-"}${printExpr(expr.expr, 6)}`;
    return parent > 5 ? `(${text})` : text;
  }
  if (expr.type === "binary") {
    const prec = PREC[expr.op];
    const text = `${printExpr(expr.left, prec)} ${expr.op} ${printExpr(expr.right, prec + 1)}`;
    return prec < parent ? `(${text})` : text;
  }
  if (expr.type === "call") return `${printExpr(expr.callee, 6)}(${expr.args.map((arg) => printExpr(arg, 0)).join(", ")})`;
  if (expr.type === "index") return `${printExpr(expr.target, 6)}[${printExpr(expr.index, 0)}]`;
  if (expr.type === "member") return `${printExpr(expr.target, 6)}.${expr.name}`;
  const head = expr.params.length ? `(${expr.params.join(", ")})` : "()";
  const body = expr.body.map((item, index) => printStmt(item, "human", 1, index === expr.body.length - 1)).join("\n");
  return `fn ${head} {\n${body}\n}`;
}

function quote(value: string): string {
  return `"${value.replace(/\\/g, "\\\\").replace(/"/g, '\\"').replace(/\n/g, "\\n").replace(/\t/g, "\\t")}"`;
}
