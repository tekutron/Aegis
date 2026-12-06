import type { Expr, Stmt } from "./ast.ts";
import { AegisError } from "./errors.ts";
import { parse } from "./parser.ts";
import { installStdlib } from "./stdlib.ts";
import {
  Env,
  deepEqual,
  display,
  isFn,
  isNative,
  truthy,
  typeOf,
  type Value,
} from "./value.ts";

const MAX_STEPS = 250_000;
const MAX_DEPTH = 200;
const MAX_LINES = 400;

export interface RunFailure {
  message: string;
  line: number;
  col: number;
}

export interface RunResult {
  ok: boolean;
  lines: string[];
  error?: RunFailure;
  steps: number;
  ms: number;
}

class ReturnSignal {
  readonly value: Value;
  constructor(value: Value) {
    this.value = value;
  }
}

export function runAegis(source: string): RunResult {
  const started = performance.now();
  const interp = new Interpreter();
  try {
    interp.run(parse(source));
    return {
      ok: true,
      lines: interp.lines,
      steps: interp.steps,
      ms: Math.max(0, Math.round(performance.now() - started)),
    };
  } catch (err) {
    const ms = Math.max(0, Math.round(performance.now() - started));
    if (err instanceof AegisError) {
      return {
        ok: false,
        lines: interp.lines,
        error: { message: err.message, line: err.line, col: err.col },
        steps: interp.steps,
        ms,
      };
    }
    const message = err instanceof Error ? err.message : "unknown error";
    return {
      ok: false,
      lines: interp.lines,
      error: { message, line: 1, col: 1 },
      steps: interp.steps,
      ms,
    };
  }
}

class Interpreter {
  lines: string[] = [];
  steps = 0;
  private line = 1;
  private col = 1;
  private depth = 0;
  private env = new Env(null);

  run(program: Stmt[]) {
    const root = new Env(null);
    installStdlib(root);
    root.sealed = true;
    this.env = new Env(root);
    this.execStmts(program, this.env);
  }

  private execStmts(stmts: Stmt[], env: Env) {
    const prev = this.env;
    this.env = env;
    try {
      for (const stmt of stmts) this.exec(stmt);
    } finally {
      this.env = prev;
    }
  }

  private exec(stmt: Stmt): void {
    this.bump();
    this.note(stmt);
    switch (stmt.type) {
      case "let":
        this.env.define(stmt.name, this.eval(stmt.expr), stmt.line, stmt.col);
        return;
      case "assign":
        this.env.assign(stmt.name, this.eval(stmt.expr), stmt.line, stmt.col);
        return;
      case "indexAssign": {
        const target = this.eval(stmt.target);
        const index = this.eval(stmt.index);
        const value = this.eval(stmt.expr);
        this.note(stmt);
        if (!Array.isArray(target)) this.fail("only lists can be updated by index");
        if (typeof index !== "number" || !Number.isInteger(index)) {
          this.fail("list index must be an integer");
        }
        const at = index < 0 ? target.length + index : index;
        if (at < 0 || at >= target.length) this.fail("list index out of range");
        target[at] = value;
        return;
      }
      case "expr":
        this.eval(stmt.expr);
        return;
      case "say": {
        const value = this.eval(stmt.expr);
        if (this.lines.length >= MAX_LINES) {
          this.fail("shield stopped the program — too much output");
        }
        this.lines.push(display(value, false));
        return;
      }
      case "return":
        throw new ReturnSignal(stmt.expr ? this.eval(stmt.expr) : null);
      case "guard": {
        const ok = this.eval(stmt.expr);
        if (!truthy(ok)) {
          const message = stmt.message ? display(this.eval(stmt.message), false) : "guard failed";
          this.note(stmt);
          this.fail(message);
        }
        return;
      }
      case "if":
        if (truthy(this.eval(stmt.cond))) this.execStmts(stmt.then, new Env(this.env));
        else if (stmt.else) this.execStmts(stmt.else, new Env(this.env));
        return;
      case "while":
        while (truthy(this.eval(stmt.cond))) {
          this.bump();
          this.execStmts(stmt.body, new Env(this.env));
        }
        return;
      case "for": {
        const iterable = this.eval(stmt.expr);
        const seq = this.sequence(iterable);
        for (const item of seq) {
          this.bump();
          const iter = new Env(this.env);
          iter.define(stmt.name, item, stmt.line, stmt.col);
          this.execStmts(stmt.body, iter);
        }
        return;
      }
      case "fn":
        this.env.define(
          stmt.name,
          { kind: "fn", params: stmt.params, body: stmt.body, env: this.env, name: stmt.name },
          stmt.line,
          stmt.col,
        );
        return;
      case "block":
        this.execStmts(stmt.body, new Env(this.env));
        return;
      default:
        return;
    }
  }

  private sequence(value: Value): Value[] {
    if (typeof value === "string") return [...value];
    if (Array.isArray(value)) return value;
    this.fail("for expects a list or text");
  }

  private eval(expr: Expr): Value {
    this.note(expr);
    switch (expr.type) {
      case "number":
      case "string":
      case "bool":
        return expr.value;
      case "null":
        return null;
      case "ident":
        return this.env.get(expr.name, expr.line, expr.col);
      case "list":
        return expr.items.map((item) => this.eval(item));
      case "unary": {
        const value = this.eval(expr.expr);
        this.note(expr);
        if (expr.op === "not") return !truthy(value);
        if (typeof value !== "number") this.fail("unary minus expects a number");
        return -value;
      }
      case "binary":
        return this.evalBinary(expr);
      case "call": {
        const callee = this.eval(expr.callee);
        const args = expr.args.map((arg) => this.eval(arg));
        this.note(expr);
        return this.call(callee, args, expr.line, expr.col);
      }
      case "index":
        return this.evalIndex(expr);
      case "fn":
        return { kind: "fn", params: expr.params, body: expr.body, env: this.env, name: null };
      default:
        return null;
    }
  }

  private evalBinary(expr: Extract<Expr, { type: "binary" }>): Value {
    if (expr.op === "and") {
      const left = this.eval(expr.left);
      return truthy(left) ? this.eval(expr.right) : left;
    }
    if (expr.op === "or") {
      const left = this.eval(expr.left);
      return truthy(left) ? left : this.eval(expr.right);
    }
    if (expr.op === "is") {
      if (expr.right.type !== "ident") this.fail("expected a type name");
      return typeOf(this.eval(expr.left)) === expr.right.name;
    }
    const left = this.eval(expr.left);
    const right = this.eval(expr.right);
    this.note(expr);
    return this.applyBin(expr.op, left, right);
  }

  private applyBin(op: string, left: Value, right: Value): Value {
    if (op === "+") {
      if (typeof left === "string" || typeof right === "string") {
        return display(left, false) + display(right, false);
      }
      if (typeof left === "number" && typeof right === "number") return left + right;
      this.fail("can't add those values");
    }
    if (op === "==") return deepEqual(left, right);
    if (op === "!=") return !deepEqual(left, right);

    if (typeof left === "number" && typeof right === "number") {
      if (op === "-") return left - right;
      if (op === "*") return left * right;
      if (op === "/") {
        if (right === 0) this.fail("division by zero");
        return left / right;
      }
      if (op === "%") {
        if (right === 0) this.fail("modulo by zero");
        return left % right;
      }
      if (op === "<") return left < right;
      if (op === "<=") return left <= right;
      if (op === ">") return left > right;
      if (op === ">=") return left >= right;
    }

    if (typeof left === "string" && typeof right === "string") {
      if (op === "<") return left < right;
      if (op === "<=") return left <= right;
      if (op === ">") return left > right;
      if (op === ">=") return left >= right;
    }

    if (op === "-" || op === "*" || op === "/" || op === "%") {
      this.fail(`'${op}' expects numbers`);
    }
    this.fail("can't compare those values");
  }

  private evalIndex(expr: Extract<Expr, { type: "index" }>): Value {
    const target = this.eval(expr.target);
    const index = this.eval(expr.index);
    this.note(expr);
    if (typeof index !== "number" || !Number.isInteger(index)) {
      this.fail("index must be an integer");
    }
    if (typeof target === "string") {
      const at = index < 0 ? target.length + index : index;
      if (at < 0 || at >= target.length) this.fail("text index out of range");
      return target[at] ?? "";
    }
    if (Array.isArray(target)) {
      const at = index < 0 ? target.length + index : index;
      if (at < 0 || at >= target.length) this.fail("list index out of range");
      return target[at];
    }
    this.fail("only text and lists can be indexed");
  }

  private call(callee: Value, args: Value[], line: number, col: number): Value {
    this.depth += 1;
    if (this.depth > MAX_DEPTH) this.fail("shield stopped the program — call stack too deep");
    try {
      if (isNative(callee)) {
        try {
          return callee.call(args);
        } catch (err) {
          if (err instanceof AegisError || err instanceof ReturnSignal) throw err;
          const message = err instanceof Error ? err.message : "builtin failed";
          throw new AegisError(message, line, col);
        }
      }
      if (!isFn(callee)) this.fail("can only call functions");
      if (args.length !== callee.params.length) {
        const label = callee.name ?? "function";
        this.fail(`${label}() expects ${callee.params.length} argument(s), got ${args.length}`);
      }
      const env = new Env(callee.env);
      for (let i = 0; i < callee.params.length; i++) {
        env.define(callee.params[i], args[i], line, col);
      }
      try {
        this.execStmts(callee.body, env);
        return null;
      } catch (err) {
        if (err instanceof ReturnSignal) return err.value;
        throw err;
      }
    } finally {
      this.depth -= 1;
    }
  }

  private note(node: { line: number; col: number }) {
    this.line = node.line;
    this.col = node.col;
  }

  private bump() {
    this.steps += 1;
    if (this.steps > MAX_STEPS) {
      this.fail("shield stopped the program — too many steps");
    }
  }

  private fail(message: string): never {
    throw new AegisError(message, this.line, this.col);
  }
}
