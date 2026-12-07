import type { Expr, Stmt } from "./ast.ts";
import { DEFAULT_LIMITS, type Limits } from "./limits.ts";

function jsString(value: string): string {
  return JSON.stringify(value).replace(/\u2028/g, "\\u2028").replace(/\u2029/g, "\\u2029");
}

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

function laneExpr(expr: Expr, indexes: Set<string>, vecs: Set<string>): boolean {
  switch (expr.type) {
    case "number":
    case "ident":
      return true;
    case "unary":
      return expr.op === "-" && laneExpr(expr.expr, indexes, vecs);
    case "binary":
      return (
        (expr.op === "+" || expr.op === "-" || expr.op === "*") &&
        laneExpr(expr.left, indexes, vecs) &&
        laneExpr(expr.right, indexes, vecs)
      );
    case "index":
      if (expr.target.type === "ident" && expr.index.type === "ident" && indexes.has(expr.index.name)) {
        vecs.add(expr.target.name);
        return true;
      }
      return false;
    default:
      return false;
  }
}

function laneVecs(stmts: Stmt[], indexes: Set<string>, vecs: Set<string>): boolean {
  for (const stmt of stmts) {
    if (stmt.type === "block") {
      if (!laneVecs(stmt.body, indexes, vecs)) return false;
      continue;
    }
    if (stmt.type === "assign" && laneExpr(stmt.expr, indexes, vecs)) continue;
    return false;
  }
  return vecs.size > 0;
}

const SAFE = "9007199254740991";

function literal(expr: Expr): number | null {
  return expr.type === "number" && Number.isSafeInteger(expr.value) ? expr.value : null;
}

function loopPlain(body: Stmt[], index: string): { name: string; units: number; lit: number }[] | null {
  const accs = new Map<string, { units: number; lit: number }>();
  const walk = (stmts: Stmt[]): boolean => {
    for (const stmt of stmts) {
      if (stmt.type === "block") {
        if (!walk(stmt.body)) return false;
        continue;
      }
      if (stmt.type !== "assign" || stmt.name === index) return false;
      const expr = stmt.expr;
      if (expr.type !== "binary" || (expr.op !== "+" && expr.op !== "-")) return false;
      let other: Expr;
      if (expr.left.type === "ident" && expr.left.name === stmt.name) other = expr.right;
      else if (expr.op === "+" && expr.right.type === "ident" && expr.right.name === stmt.name) other = expr.left;
      else return false;
      const row = accs.get(stmt.name) ?? { units: 0, lit: 0 };
      if (other.type === "ident" && other.name === index) row.units += 1;
      else if (other.type === "number" && Number.isSafeInteger(other.value)) row.lit += Math.abs(other.value);
      else return false;
      accs.set(stmt.name, row);
    }
    return true;
  };
  if (!walk(body)) return null;
  return [...accs].map(([name, row]) => ({ name, units: row.units, lit: row.lit }));
}

type Bind = { js: string; fn: boolean };

export function emitJs(stmts: Stmt[], limits: Limits = DEFAULT_LIMITS): string {
  return new Emitter(limits).program(stmts);
}

class Emitter {
  private scopes: Map<string, Bind>[] = [new Map()];
  private nums: Map<string, number | null>[] = [new Map()];
  private out: string[] = [];
  private tmp = 0;
  private raw = false;
  private laneIndex: string | null = null;
  private readonly limits: Limits;

  constructor(limits: Limits) {
    this.limits = limits;
  }

  program(stmts: Stmt[]): string {
    this.line("function __main() {");
    this.line("const $add = rt.add, $sub = rt.sub, $mul = rt.mul, $div = rt.div, $mod = rt.mod;");
    this.line("const $eq = rt.eq, $ne = rt.ne, $lt = rt.lt, $le = rt.le, $gt = rt.gt, $ge = rt.ge;");
    this.line("const $truthy = rt.truthy, $neg = rt.neg, $type = rt.typeOf;");
    this.line(`let $fuel = ${this.limits.steps};`);
    this.block(stmts);
    this.line(`rt.steps = ${this.limits.steps} - $fuel;`);
    this.line("}");
    return this.out.join("\n");
  }

  private line(text: string) {
    this.out.push(text);
  }

  private block(stmts: Stmt[]) {
    this.pushScope();
    this.stmts(stmts);
    this.popScope();
  }

  private stmts(stmts: Stmt[]) {
    for (const stmt of stmts) {
      if (stmt.type === "let") {
        this.line(`let ${this.define(stmt.name, false)};`);
        this.note(stmt.name, null);
      }
      if (stmt.type === "fn") {
        this.line(`let ${this.define(stmt.name, true)};`);
        this.note(stmt.name, null);
      }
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
        this.note(stmt.name, literal(stmt.expr));
        return;
      }
      case "fn": {
        const js = this.lookup(stmt.name);
        this.line(`${js} = ${this.fnExpr(stmt.params, stmt.body, stmt.name, stmt.line, stmt.col)};`);
        return;
      }
      case "assign": {
        const js = this.lookup(stmt.name);
        if (js) this.line(`${js} = ${this.expr(stmt.expr)};`);
        else this.line(`rt.set(${jsString(stmt.name)}, ${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`);
        this.note(stmt.name, literal(stmt.expr));
        return;
      }
      case "indexAssign":
        this.line(
          `rt.setIndex(${this.expr(stmt.target)}, ${this.expr(stmt.index)}, ${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`,
        );
        return;
      case "fieldAssign":
        this.line(
          `rt.setField(${this.expr(stmt.target)}, ${jsString(stmt.name)}, ${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`,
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
        const message = stmt.message ? `rt.show(${this.expr(stmt.message)})` : jsString("guard failed");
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
      this.line(
        `if (r${id}.count > $fuel) { rt.steps = ${this.limits.steps} - $fuel; rt.fail("shield stopped the program — too many steps", ${stmt.line}, ${stmt.col}); }`,
      );
      this.line(`$fuel -= r${id}.count;`);
      if (bodyHasFn(stmt.body)) {
        this.line(`let c${id} = r${id}.start;`);
        this.line(`const up${id} = r${id}.step > 0;`);
        this.line(`while (up${id} ? c${id} < r${id}.end : c${id} > r${id}.end) {`);
        this.pushScope();
        const js = this.define(stmt.name, false);
        this.note(stmt.name, null);
        this.line(`let ${js} = c${id};`);
        this.stmts(stmt.body);
        this.popScope();
        this.line(`c${id} = $add(c${id}, r${id}.step);`);
        this.line("}");
      } else {
        this.pushScope();
        const js = this.define(stmt.name, false);
        this.note(stmt.name, null);
        this.line(`let ${js} = r${id}.start;`);
        const vecNames = new Set<string>();
        const lane = laneVecs(stmt.body, new Set([stmt.name]), vecNames);
        if (lane) {
          for (const name of vecNames) {
            const slot = this.lookup(name);
            this.line(`const d_${name} = (${slot} && ${slot}.kind === "vec") ? ${slot}.data : null;`);
          }
          const fits = [...vecNames].map((name) => `d_${name} && r${id}.end <= d_${name}.length`).join(" && ");
          const laneBody = this.captureLane(stmt.body, stmt.name);
          const slowBody = this.capture(stmt.body, false);
          this.line(`if (${fits} && r${id}.step === 1 && r${id}.start >= 0) {`);
          this.line(`while (${js} < r${id}.end) {\n${laneBody}\n${js} = ${js} + 1;\n}`);
          this.line("} else {");
          this.line(`if (r${id}.step > 0) { while (${js} < r${id}.end) {\n${slowBody}\n${js} = $add(${js}, r${id}.step);\n} }`);
          this.line(`else { while (${js} > r${id}.end) {\n${slowBody}\n${js} = $add(${js}, r${id}.step);\n} }`);
          this.line("}");
        } else {
          const plain = loopPlain(stmt.body, stmt.name);
          const proved = plain !== null && plain.every((acc) => typeof this.known(acc.name) === "number");
          if (proved && plain) {
            const growth = plain
              .map((acc) => {
                const init = Math.abs(this.known(acc.name) ?? 0);
                return `(r${id}.count * r${id}.maxAbs * ${acc.units} + r${id}.count * ${acc.lit} + ${init}) <= ${SAFE}`;
              })
              .join(" && ");
            const gate = growth ? `r${id}.exact && ${growth}` : `r${id}.exact`;
            const rawBody = this.capture(stmt.body, true);
            const slowBody = this.capture(stmt.body, false);
            this.line(`if (${gate}) {`);
            this.line(`if (r${id}.step > 0) { while (${js} < r${id}.end) {\n${rawBody}\n${js} = ${js} + r${id}.step;\n} }`);
            this.line(`else { while (${js} > r${id}.end) {\n${rawBody}\n${js} = ${js} + r${id}.step;\n} }`);
            this.line("} else {");
            this.line(`if (r${id}.step > 0) { while (${js} < r${id}.end) {\n${slowBody}\n${js} = $add(${js}, r${id}.step);\n} }`);
            this.line(`else { while (${js} > r${id}.end) {\n${slowBody}\n${js} = $add(${js}, r${id}.step);\n} }`);
            this.line("}");
          } else {
            const slowBody = this.capture(stmt.body, false);
            this.line(`if (r${id}.step > 0) { while (${js} < r${id}.end) {\n${slowBody}\n${js} = $add(${js}, r${id}.step);\n} }`);
            this.line(`else { while (${js} > r${id}.end) {\n${slowBody}\n${js} = $add(${js}, r${id}.step);\n} }`);
          }
        }
        this.popScope();
      }
      this.line("}");
      return;
    }
    this.line("{");
    this.line(`const a${id} = rt.iter(${this.expr(stmt.expr)}, ${stmt.line}, ${stmt.col});`);
    this.line(`for (let i${id} = 0; i${id} < a${id}.length; i${id}++) {`);
    this.pushScope();
    const js = this.define(stmt.name, false);
    this.note(stmt.name, null);
    this.line(`let ${js} = a${id}[i${id}];`);
    this.fuel(stmt.line, stmt.col);
    this.stmts(stmt.body);
    this.popScope();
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
      `if (--$fuel < 0) { rt.steps = ${this.limits.steps} - $fuel; rt.fail("shield stopped the program — too many steps", ${line}, ${col}); }`,
    );
  }

  private fnExpr(params: string[], body: Stmt[], name: string | null, line: number, col: number): string {
    this.pushScope();
    const args = params.map((param) => {
      const js = this.define(param, false);
      this.note(param, null);
      return js;
    });
    const saved = this.out;
    this.out = [];
    this.stmts(body);
    this.line("return null;");
    const bodySrc = this.out.join("\n");
    this.out = saved;
    this.popScope();
    const label = name ? jsString(name) : "null";
    const wrapped = `rt.enter(${line}, ${col});\ntry {\n${bodySrc}\n} finally {\nrt.leave();\n}`;
    return `rt.fn(function(${args.join(", ")}) {\n${wrapped}\n}, ${params.length}, ${label})`;
  }

  private expr(expr: Expr): string {
    switch (expr.type) {
      case "number":
        return Object.is(expr.value, -0) ? "-0" : String(expr.value);
      case "string":
        return jsString(expr.value);
      case "bool":
        return expr.value ? "true" : "false";
      case "null":
        return "null";
      case "ident":
        return this.lookup(expr.name) ?? `rt.get(${jsString(expr.name)}, ${expr.line}, ${expr.col})`;
      case "list":
        return `[${expr.items.map((item) => this.expr(item)).join(", ")}]`;
      case "vec":
        return `rt.vec([${expr.items.map((item) => this.expr(item)).join(", ")}], ${expr.line}, ${expr.col})`;
      case "seal": {
        const fields = expr.fields
          .map((field) => `[${jsString(field.name)}, ${this.expr(field.expr)}]`)
          .join(", ");
        return `rt.seal([${fields}])`;
      }
      case "unary":
        if (this.laneIndex && expr.op === "-") return `(-${this.expr(expr.expr)})`;
        return expr.op === "not" ? `(!$truthy(${this.expr(expr.expr)}))` : `$neg(${this.expr(expr.expr)})`;
      case "binary":
        return this.binary(expr);
      case "call":
        return this.call(expr);
      case "index":
        if (
          this.laneIndex &&
          expr.target.type === "ident" &&
          expr.index.type === "ident" &&
          expr.index.name === this.laneIndex
        ) {
          return `d_${expr.target.name}[${this.lookup(expr.index.name)}]`;
        }
        return `rt.index(${this.expr(expr.target)}, ${this.expr(expr.index)}, ${expr.line}, ${expr.col})`;
      case "member":
        return `rt.field(${this.expr(expr.target)}, ${jsString(expr.name)}, ${expr.line}, ${expr.col})`;
      case "fn":
        return this.fnExpr(expr.params, expr.body, null, expr.line, expr.col);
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
      return `($type(${this.expr(expr.left)}) === ${jsString(expr.right.name)})`;
    }
    if ((this.raw || this.laneIndex) && (expr.op === "+" || expr.op === "-")) {
      return `(${this.expr(expr.left)} ${expr.op} ${this.expr(expr.right)})`;
    }
    if (this.laneIndex && expr.op === "*") {
      return `(${this.expr(expr.left)} * ${this.expr(expr.right)})`;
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
        return `rt.callBuiltin(${jsString(expr.callee.name)}, ${expr.line}, ${expr.col}${args ? `, ${args}` : ""})`;
      }
    }
    const list = expr.args.map((arg) => this.expr(arg)).join(", ");
    return `rt.call(${this.expr(expr.callee)}, [${list}], ${expr.line}, ${expr.col})`;
  }

  private captureLane(stmts: Stmt[], index: string): string {
    const saved = this.laneIndex;
    this.laneIndex = index;
    const body = this.capture(stmts, true);
    this.laneIndex = saved;
    return body;
  }

  private capture(stmts: Stmt[], raw: boolean): string {
    const saved = this.out;
    const savedRaw = this.raw;
    this.out = [];
    this.raw = raw;
    this.stmts(stmts);
    const body = this.out.join("\n");
    this.out = saved;
    this.raw = savedRaw;
    return body;
  }

  private pushScope() {
    this.scopes.push(new Map());
    this.nums.push(new Map());
  }

  private popScope() {
    this.scopes.pop();
    this.nums.pop();
  }

  private note(name: string, value: number | null) {
    for (let i = this.nums.length - 1; i >= 0; i--) {
      if (this.nums[i].has(name)) {
        this.nums[i].set(name, value);
        return;
      }
    }
    this.nums[this.nums.length - 1].set(name, value);
  }

  private known(name: string): number | null {
    for (let i = this.nums.length - 1; i >= 0; i--) {
      if (this.nums[i].has(name)) return this.nums[i].get(name) ?? null;
    }
    return null;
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
