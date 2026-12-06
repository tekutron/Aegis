import type { Expr, Stmt } from "./ast.ts";

const MAX_STEPS = 8_000_000;

function bodyHasFn(stmts: Stmt[]): boolean {
  for (const stmt of stmts) {
    if (stmt.type === "fn" || stmt.type === "permit") {
      if (stmt.type === "fn") return true;
      continue;
    }
    if (stmt.type === "let" || stmt.type === "assign" || stmt.type === "say" || stmt.type === "expr") {
      if (exprHasFn(stmt.expr)) return true;
    }
    if (stmt.type === "return" && stmt.expr && exprHasFn(stmt.expr)) return true;
    if (stmt.type === "guard") {
      if (exprHasFn(stmt.expr) || (stmt.message && exprHasFn(stmt.message))) return true;
    }
    if (stmt.type === "indexAssign") {
      if (exprHasFn(stmt.target) || exprHasFn(stmt.index) || exprHasFn(stmt.expr)) return true;
    }
    if (stmt.type === "fieldAssign") {
      if (exprHasFn(stmt.target) || exprHasFn(stmt.expr)) return true;
    }
    if (stmt.type === "if") {
      if (exprHasFn(stmt.cond) || bodyHasFn(stmt.then) || (stmt.else && bodyHasFn(stmt.else))) return true;
    }
    if (stmt.type === "while" && (exprHasFn(stmt.cond) || bodyHasFn(stmt.body))) return true;
    if (stmt.type === "for" && (exprHasFn(stmt.expr) || bodyHasFn(stmt.body))) return true;
    if (stmt.type === "block" && bodyHasFn(stmt.body)) return true;
  }
  return false;
}

function exprHasFn(expr: Expr): boolean {
  switch (expr.type) {
    case "fn":
      return true;
    case "unary":
      return exprHasFn(expr.expr);
    case "binary":
      return exprHasFn(expr.left) || exprHasFn(expr.right);
    case "call":
      return exprHasFn(expr.callee) || expr.args.some(exprHasFn);
    case "index":
      return exprHasFn(expr.target) || exprHasFn(expr.index);
    case "member":
      return exprHasFn(expr.target);
    case "list":
    case "vec":
      return expr.items.some(exprHasFn);
    case "seal":
      return expr.fields.some((field) => exprHasFn(field.expr));
    default:
      return false;
  }
}

type Bind = { js: string; fn: boolean };

export function emitJs(stmts: Stmt[]): string {
  return new Emitter().program(stmts);
}

class Emitter {
  private scopes: Map<string, Bind>[] = [new Map()];
  private out: string[] = [];
  private tmp = 0;

  program(stmts: Stmt[]): string {
    this.line("function __main() {");
    this.line("const $add = rt.add, $sub = rt.sub, $mul = rt.mul, $div = rt.div, $mod = rt.mod;");
    this.line("const $eq = rt.eq, $ne = rt.ne, $lt = rt.lt, $le = rt.le, $gt = rt.gt, $ge = rt.ge;");
    this.line("const $truthy = rt.truthy, $neg = rt.neg, $type = rt.typeOf;");
    this.line("let $fuel = 8000000;");
    this.block(stmts);
    this.line("rt.steps = 8000000 - $fuel;");
    this.line("}");
    return this.out.join("\n");
  }

  private line(text: string) {
    this.out.push(text);
  }

  private block(stmts: Stmt[]) {
    this.scopes.push(new Map());
    this.stmts(stmts);
    this.scopes.pop();
  }

  private stmts(stmts: Stmt[]) {
    for (const stmt of stmts) {
      if (stmt.type === "let") this.line(`let ${this.define(stmt.name, false)};`);
      if (stmt.type === "fn") this.line(`let ${this.define(stmt.name, true)};`);
    }
    for (const stmt of stmts) this.stmt(stmt);
  }

  private stmt(stmt: Stmt) {
    switch (stmt.type) {
      case "permit":
        return;
      case "let": {
        const js = this.lookup(stmt.name);
        this.line(`${js} = ${this.expr(stmt.expr)};`);
        return;
      }
      case "fn": {
        const js = this.lookup(stmt.name);
        this.line(`${js} = ${this.fnExpr(stmt.params, stmt.body, stmt.name)};`);
        return;
      }
      case "assign": {
        const js = this.lookup(stmt.name);
        if (js) this.line(`${js} = ${this.expr(stmt.expr)};`);
        else this.line(`rt.set(${JSON.stringify(stmt.name)}, ${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`);
        return;
      }
      case "indexAssign":
        this.line(
          `rt.setIndex(${this.expr(stmt.target)}, ${this.expr(stmt.index)}, ${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`,
        );
        return;
      case "fieldAssign":
        this.line(
          `rt.setField(${this.expr(stmt.target)}, ${JSON.stringify(stmt.name)}, ${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`,
        );
        return;
      case "expr":
        this.line(`${this.expr(stmt.expr)};`);
        return;
      case "say":
        this.line(`rt.say(${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`);
        return;
      case "return":
        this.line(stmt.expr ? `return ${this.expr(stmt.expr)};` : "return null;");
        return;
      case "guard": {
        const message = stmt.message ? `rt.show(${this.expr(stmt.message)})` : JSON.stringify("guard failed");
        this.line(`if (!$truthy(${this.expr(stmt.expr)})) rt.fail(${message}, ${stmt.line}, ${stmt.col});`);
        return;
      }
      case "if":
        this.line(`if ($truthy(${this.expr(stmt.cond)})) {`);
        this.block(stmt.then);
        if (stmt.else) {
          this.line("} else {");
          this.block(stmt.else);
        }
        this.line("}");
        return;
      case "while":
        if (
          stmt.cond.type === "binary" &&
          (stmt.cond.op === "<" || stmt.cond.op === "<=" || stmt.cond.op === ">" || stmt.cond.op === ">=")
        ) {
          this.line(`while (${this.binary(stmt.cond)}) {`);
        } else {
          this.line("while (true) {");
          this.line(`if (!$truthy(${this.expr(stmt.cond)})) break;`);
        }
        this.fuel(stmt.line, stmt.col);
        this.block(stmt.body);
        this.line("}");
        return;
      case "for":
        this.forStmt(stmt);
        return;
      case "block":
        this.line("{");
        this.block(stmt.body);
        this.line("}");
        return;
      default:
        return;
    }
  }

  private forStmt(stmt: Extract<Stmt, { type: "for" }>) {
    const id = this.tmp++;
    const range = this.rangeArgs(stmt.expr);
    if (range) {
      const start = range.length === 1 ? "0" : this.expr(range[0]);
      const end = this.expr(range.length === 1 ? range[0] : range[1]);
      const step = range.length === 3 ? this.expr(range[2]) : "1";
      this.line("{");
      this.line(`const r${id} = rt.bounds(${start}, ${end}, ${step}, ${stmt.line}, ${stmt.col});`);
      this.line(`const up${id} = r${id}.step > 0;`);
      if (bodyHasFn(stmt.body)) {
        this.line(`let c${id} = r${id}.start;`);
        this.line(`while (up${id} ? c${id} < r${id}.end : c${id} > r${id}.end) {`);
        this.scopes.push(new Map());
        const js = this.define(stmt.name, false);
        this.line(`let ${js} = c${id};`);
        this.fuel(stmt.line, stmt.col);
        this.stmts(stmt.body);
        this.scopes.pop();
        this.line(`c${id} = $add(c${id}, r${id}.step);`);
        this.line("}");
      } else {
        this.scopes.push(new Map());
        const js = this.define(stmt.name, false);
        this.line(`let ${js} = r${id}.start;`);
        const saved = this.out;
        this.out = [];
        this.fuel(stmt.line, stmt.col);
        this.stmts(stmt.body);
        this.line(`${js} = $add(${js}, r${id}.step);`);
        const body = this.out.join("\n");
        this.out = saved;
        this.line(`if (r${id}.step > 0) { while (${js} < r${id}.end) {\n${body}\n} }`);
        this.line(`else { while (${js} > r${id}.end) {\n${body}\n} }`);
        this.scopes.pop();
      }
      this.line("}");
      return;
    }
    this.line("{");
    this.line(`const a${id} = rt.iter(${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`);
    this.line(`for (let i${id} = 0; i${id} < a${id}.length; i${id}++) {`);
    this.scopes.push(new Map());
    const js = this.define(stmt.name, false);
    this.line(`let ${js} = a${id}[i${id}];`);
    this.fuel(stmt.line, stmt.col);
    this.stmts(stmt.body);
    this.scopes.pop();
    this.line("}");
    this.line("}");
  }

  private rangeArgs(expr: Expr): Expr[] | null {
    if (expr.type !== "call" || expr.callee.type !== "ident" || expr.callee.name !== "range") return null;
    if (this.lookup("range")) return null;
    if (expr.args.length < 1 || expr.args.length > 3) return null;
    return expr.args;
  }

  private fuel(line: number, col: number) {
    this.line(
      `if (--$fuel < 0) { rt.steps = ${MAX_STEPS} - $fuel; rt.fail("shield stopped the program — too many steps", ${line}, ${col}); }`,
    );
  }

  private fnExpr(params: string[], body: Stmt[], name: string | null): string {
    this.scopes.push(new Map());
    const args = params.map((param) => this.define(param, false));
    const saved = this.out;
    this.out = [];
    this.stmts(body);
    this.line("return null;");
    const bodySrc = this.out.join("\n");
    this.out = saved;
    this.scopes.pop();
    const label = name ? JSON.stringify(name) : "null";
    return `rt.fn(function(${args.join(", ")}) {\n${bodySrc}\n}, ${params.length}, ${label})`;
  }

  private expr(expr: Expr): string {
    switch (expr.type) {
      case "number":
        return Object.is(expr.value, -0) ? "-0" : String(expr.value);
      case "string":
        return JSON.stringify(expr.value);
      case "bool":
        return expr.value ? "true" : "false";
      case "null":
        return "null";
      case "ident":
        return this.lookup(expr.name) ?? `rt.get(${JSON.stringify(expr.name)}, ${expr.line}, ${expr.col})`;
      case "list":
        return `[${expr.items.map((item) => this.expr(item)).join(", ")}]`;
      case "vec":
        return `rt.vec([${expr.items.map((item) => this.expr(item)).join(", ")}], ${expr.line}, ${expr.col})`;
      case "seal": {
        const fields = expr.fields
          .map((field) => `[${JSON.stringify(field.name)}, ${this.expr(field.expr)}]`)
          .join(", ");
        return `rt.seal([${fields}])`;
      }
      case "unary":
        return expr.op === "not" ? `(!$truthy(${this.expr(expr.expr)}))` : `$neg(${this.expr(expr.expr)})`;
      case "binary":
        return this.binary(expr);
      case "call":
        return this.call(expr);
      case "index":
        return `rt.index(${this.expr(expr.target)}, ${this.expr(expr.index)}, ${expr.line}, ${expr.col})`;
      case "member":
        return `rt.field(${this.expr(expr.target)}, ${JSON.stringify(expr.name)}, ${expr.line}, ${expr.col})`;
      case "fn":
        return this.fnExpr(expr.params, expr.body, null);
      default:
        return "null";
    }
  }

  private binary(expr: Extract<Expr, { type: "binary" }>): string {
    if (expr.op === "and" || expr.op === "or") {
      const id = this.tmp++;
      const left = this.expr(expr.left);
      const right = this.expr(expr.right);
      const takeRight = expr.op === "and" ? `$truthy($L${id})` : `!$truthy($L${id})`;
      return `(($L${id}) => (${takeRight} ? ${right} : $L${id}))(${left})`;
    }
    if (expr.op === "is" && expr.right.type === "ident") {
      return `($type(${this.expr(expr.left)}) === ${JSON.stringify(expr.right.name)})`;
    }
    const op: Record<string, string> = {
      "+": "$add",
      "-": "$sub",
      "*": "$mul",
      "/": "$div",
      "%": "$mod",
      "==": "$eq",
      "!=": "$ne",
      "<": "$lt",
      "<=": "$le",
      ">": "$gt",
      ">=": "$ge",
    };
    return `${op[expr.op] ?? "$eq"}(${this.expr(expr.left)}, ${this.expr(expr.right)})`;
  }

  private call(expr: Extract<Expr, { type: "call" }>): string {
    const args = expr.args.map((arg) => this.expr(arg)).join(", ");
    if (expr.callee.type === "ident") {
      const bind = this.bind(expr.callee.name);
      if (bind?.fn) return `${bind.js}(${args})`;
      if (!bind) {
        return `rt.callBuiltin(${JSON.stringify(expr.callee.name)}, ${expr.line}, ${expr.col}${args ? `, ${args}` : ""})`;
      }
    }
    const list = expr.args.map((arg) => this.expr(arg)).join(", ");
    return `rt.call(${this.expr(expr.callee)}, [${list}], ${expr.line}, ${expr.col})`;
  }

  private define(name: string, fn: boolean): string {
    const js = `v_${name}`;
    this.scopes[this.scopes.length - 1].set(name, { js, fn });
    return js;
  }

  private bind(name: string): Bind | null {
    for (let i = this.scopes.length - 1; i >= 0; i--) {
      const found = this.scopes[i].get(name);
      if (found) return found;
    }
    return null;
  }

  private lookup(name: string): string | null {
    return this.bind(name)?.js ?? null;
  }
}
