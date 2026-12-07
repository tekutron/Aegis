import type { Expr, Stmt } from "./ast.ts";
import { absorbPermit, freshLimits, type Limits } from "./limits.ts";
import { parse } from "./parser.ts";

// Whole-program C backend. Loops over buffers become C loops. A guard that
// proves an index is in range is erased from the inner loop and kept as one
// check in front of it, so the hot path is the same shape as the hand-written
// kernels. Anything this file cannot lower returns null and the JS engine runs.

type K = "num" | "bool" | "str" | "f64" | "f32" | "i32" | "fn";

type FnInfo = {
  name: string;
  params: string[];
  body: Stmt[];
  paramK: K[];
  paramArity: number[];
  ret: K | "void";
  line: number;
  col: number;
  lam: boolean;
  lamId: number;
};

let nativeWhy = "";

export function nativeLoweringError(): string {
  return nativeWhy;
}

const BUILTINS = new Set([
  "len",
  "zeros",
  "ints",
  "bytes",
  "readFile",
  "alloc",
  "buf",
  "grad",
  "mark",
  "rewind",
  "bind",
  "saveBundle",
  "loadBundle",
  "clock",
  "slice",
  "ord",
  "intern",
  "lookup",
  "emit",
  "flush",
  "fail",
  "replace",
  "numlit",
  "parsenum",
]);

export function emitNativeSeed(source: string): string | null {
  nativeWhy = "";
  const stmts = parse(source);
  const limits = freshLimits();
  const seen = new Set<string>();
  const permits = new Set<string>();
  for (const stmt of stmts) {
    if (stmt.type !== "permit") continue;
    absorbPermit(limits, seen, stmt);
    permits.add(stmt.name);
  }
  const fns = new Map<string, FnInfo>();
  for (const stmt of stmts) {
    if (stmt.type !== "fn") continue;
    if (fns.has(stmt.name) || BUILTINS.has(stmt.name)) return null;
    fns.set(stmt.name, {
      name: stmt.name,
      params: stmt.params,
      body: stmt.body,
      paramK: stmt.params.map(() => "num"),
      paramArity: stmt.params.map(() => -1),
      ret: "void",
      line: stmt.line,
      col: stmt.col,
      lam: false,
      lamId: 0,
    });
  }
  const comp = new Compiler(fns, limits, permits);
  if (!comp.infer(stmts)) return null;
  return comp.emit(stmts);
}

class Compiler {
  private globals = new Map<string, K>();
  private symLen = new Map<string, string>();
  private bad = false;
  private why = "";
  private fail(msg?: string) {
    if (!this.bad) {
      this.why = msg ?? new Error().stack?.split("\n").slice(2, 5).join(" | ") ?? "bad";
      nativeWhy = this.why;
    }
    this.bad = true;
  }

  private fns: Map<string, FnInfo>;
  private limits: Limits;
  private permits: Set<string>;
  private lams = new Map<Expr, FnInfo>();
  private lamCount = 0;
  private arities = new Map<string, number>();
  private pass = 0;

  constructor(fns: Map<string, FnInfo>, limits: Limits, permits: Set<string>) {
    this.fns = fns;
    this.limits = limits;
    this.permits = permits;
  }

  infer(stmts: Stmt[]): boolean {
    for (let pass = 0; pass < 8 && !this.bad; pass++) {
      this.pass = pass;
      this.walkStmts(stmts, new Map(), null);
      for (const fn of this.fns.values()) {
        const scope = new Map<string, K>();
        fn.params.forEach((name, i) => {
          scope.set(name, fn.paramK[i]);
          if (fn.paramArity[i] >= 0) this.noteArity(fn, name, false, fn.paramArity[i]);
        });
        this.walkStmts(fn.body, scope, fn);
      }
    }
    this.checkLams();
    return !this.bad;
  }

  private look(scope: Map<string, K>, name: string): K | null {
    if (scope.has(name)) return scope.get(name) as K;
    if (this.globals.has(name)) return this.globals.get(name) as K;
    if (this.fns.has(name)) return null;
    return null;
  }

  private setK(scope: Map<string, K>, name: string, k: K, top: boolean) {
    const prev = top ? this.globals.get(name) : scope.get(name);
    if (prev && prev !== k) {
      this.fail();
      return;
    }
    if (top) this.globals.set(name, k);
    else scope.set(name, k);
  }

  private walkStmts(stmts: Stmt[], scope: Map<string, K>, fn: FnInfo | null) {
    for (const stmt of stmts) this.walkStmt(stmt, scope, fn, fn === null);
  }

  private walkStmt(stmt: Stmt, scope: Map<string, K>, fn: FnInfo | null, top: boolean) {
    if (this.bad) return;
    switch (stmt.type) {
      case "permit":
      case "fn":
        return;
      case "let": {
        const k = this.walkExpr(stmt.expr, scope, fn);
        if (!k) return;
        this.setK(scope, stmt.name, k, top);
        if (k === "fn") this.noteFnArity(stmt.name, stmt.expr, scope, fn, top);
        const sym = this.exprSymLen(stmt.expr, scope);
        if (sym) this.symLen.set(stmt.name, sym);
        return;
      }
      case "assign": {
        const k = this.walkExpr(stmt.expr, scope, fn);
        if (!k) return;
        const cur = this.look(scope, stmt.name);
        if (cur && cur !== k) this.fail();
        else if (!cur) this.setK(scope, stmt.name, k, !scope.has(stmt.name) && this.globals.has(stmt.name));
        if (k === "fn") this.noteFnArity(stmt.name, stmt.expr, scope, fn, !scope.has(stmt.name) && (top || this.globals.has(stmt.name)));
        return;
      }
      case "say":
      case "expr":
        this.walkExpr(stmt.type === "say" ? stmt.expr : stmt.expr, scope, fn);
        return;
      case "return":
        if (!fn) {
          this.fail();
          return;
        }
        if (!stmt.expr) {
          if (fn.ret === "void") return;
          this.fail();
          return;
        }
        const k = this.walkExpr(stmt.expr, scope, fn);
        if (!k) return;
        if (fn.ret === "void") fn.ret = k;
        else if (fn.ret !== k) this.fail(`return mismatch in ${fn.name}: ${fn.ret} vs ${k} at ${stmt.line}`);
        return;
      case "guard":
        this.walkExpr(stmt.expr, scope, fn);
        if (stmt.message && stmt.message.type !== "string") this.fail();
        return;
      case "if":
        this.walkExpr(stmt.cond, scope, fn);
        this.walkStmts(stmt.then, scope, fn);
        if (stmt.else) this.walkStmts(stmt.else, scope, fn);
        return;
      case "while":
        this.walkExpr(stmt.cond, scope, fn);
        this.walkStmts(stmt.body, scope, fn);
        return;
      case "for":
        if (!this.rangeOf(stmt.expr)) {
          this.fail(`for is not range() at ${stmt.line}:${stmt.col}`);
          return;
        }
        this.walkExpr(stmt.expr, scope, fn);
        scope.set(stmt.name, "num");
        this.walkStmts(stmt.body, scope, fn);
        return;
      case "block":
        this.walkStmts(stmt.body, scope, fn);
        return;
      case "indexAssign": {
        const tk = this.walkExpr(stmt.target, scope, fn);
        this.walkExpr(stmt.index, scope, fn);
        this.walkExpr(stmt.expr, scope, fn);
        if (tk === "bool" || tk === "str") this.fail();
        return;
      }
      default:
        this.fail();
    }
  }

  private walkExpr(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): K | null {
    if (this.bad) return null;
    switch (expr.type) {
      case "number":
        return "num";
      case "bool":
        return "bool";
      case "string":
        return "str";
      case "ident": {
        if (this.fns.has(expr.name)) {
          this.fail(`function ${expr.name} used as a value at ${expr.line}:${expr.col}`);
          return null;
        }
        const k = this.look(scope, expr.name);
        if (!k) this.fail(`unknown name ${expr.name} at ${expr.line}:${expr.col}`);
        return k;
      }
      case "unary":
        this.walkExpr(expr.expr, scope, fn);
        return expr.op === "not" ? "bool" : "num";
      case "binary": {
        const l = this.walkExpr(expr.left, scope, fn);
        const r = this.walkExpr(expr.right, scope, fn);
        if (expr.op === "and" || expr.op === "or" || expr.op === "is") {
          if (expr.op === "is") this.fail();
          return "bool";
        }
        if ("< <= > >= == !=".split(" ").includes(expr.op)) return "bool";
        if (expr.op === "+" && (l === "str" || r === "str")) return "str";
        return "num";
      }
      case "index": {
        const t = this.walkExpr(expr.target, scope, fn);
        this.walkExpr(expr.index, scope, fn);
        if (t === "str") return "str";
        if (t === "f64" || t === "f32" || t === "i32" || t === "num" || !t) return "num";
        this.fail();
        return null;
      }
      case "call":
        return this.walkCall(expr, scope, fn);
      case "fn": {
        const info = this.liftLam(expr, scope);
        return info ? "fn" : null;
      }
      default:
        this.fail();
        return null;
    }
  }

  private walkCall(expr: Extract<Expr, { type: "call" }>, scope: Map<string, K>, fn: FnInfo | null): K | null {
    if (this.isFnVal(expr.callee, scope)) return this.walkLamCall(expr, scope, fn);
    if (expr.callee.type !== "ident") {
      this.fail();
      return null;
    }
    const name = expr.callee.name;
    if (name === "len") {
      this.walkExpr(expr.args[0], scope, fn);
      return "num";
    }
    if (name === "range") {
      for (const arg of expr.args) this.walkExpr(arg, scope, fn);
      return "num";
    }
    if (name === "zeros") return this.zerosKind(expr);
    if (name === "ints") {
      if (expr.args[0]) this.walkExpr(expr.args[0], scope, fn);
      return "i32";
    }
    if (name === "bytes") {
      if (expr.args[0]) this.walkExpr(expr.args[0], scope, fn);
      return "i32";
    }
    if (name === "readFile") {
      if (expr.args[0]) this.walkExpr(expr.args[0], scope, fn);
      return "str";
    }
    if (name === "exp" || name === "log" || name === "sqrt" || name === "tanh" || name === "abs") {
      if (expr.args[0]) this.walkExpr(expr.args[0], scope, fn);
      return "num";
    }
    if (name === "chr") {
      if (expr.args[0]) this.walkExpr(expr.args[0], scope, fn);
      return "str";
    }
    if (name === "alloc" || name === "mark" || name === "rewind" || name === "clock") {
      for (const arg of expr.args) this.walkExpr(arg, scope, fn);
      return "num";
    }
    if (name === "buf" || name === "grad") {
      if (expr.args[0]) this.walkExpr(expr.args[0], scope, fn);
      return "f32";
    }
    if (name === "bind" || name === "saveBundle" || name === "loadBundle") {
      for (const arg of expr.args) this.walkExpr(arg, scope, fn);
      return "num";
    }
    if (name === "slice" || name === "replace") {
      for (const arg of expr.args) this.walkExpr(arg, scope, fn);
      return "str";
    }
    if (name === "ord" || name === "intern" || name === "emit" || name === "flush" || name === "fail" || name === "parsenum") {
      for (const arg of expr.args) this.walkExpr(arg, scope, fn);
      return "num";
    }
    if (name === "lookup" || name === "numlit") {
      if (expr.args[0]) this.walkExpr(expr.args[0], scope, fn);
      return "str";
    }
    const info = this.fns.get(name);
    if (!info) {
      for (const arg of expr.args) this.walkExpr(arg, scope, fn);
      if (this.pass < 7 && scope.has(name)) return "num";
      this.fail();
      return null;
    }
    if (expr.args.length !== info.params.length) {
      this.fail();
      return null;
    }
    expr.args.forEach((arg, i) => {
      const k = this.walkExpr(arg, scope, fn);
      if (!k) return;
      const prev = info.paramK[i];
      if (prev === "num" && k !== "num") info.paramK[i] = k;
      else if (prev !== "num" && k !== "num" && prev !== k) this.fail();
      if (k === "fn") {
        const ar = this.fnValArity(arg, fn);
        if (ar === null) {
          if (this.pass === 7) this.fail();
        } else if (info.paramArity[i] < 0) info.paramArity[i] = ar;
        else if (info.paramArity[i] !== ar) this.fail();
      }
    });
    return info.ret === "void" ? "num" : info.ret;
  }

  private walkLamCall(expr: Extract<Expr, { type: "call" }>, scope: Map<string, K>, fn: FnInfo | null): K | null {
    this.walkExpr(expr.callee, scope, fn);
    const ar = this.fnValArity(expr.callee, fn);
    if (ar === null) {
      if (this.pass === 7) this.fail();
    } else if (ar !== expr.args.length) this.fail();
    for (const arg of expr.args) {
      const k = this.walkExpr(arg, scope, fn);
      if (k && k !== "num") this.fail();
    }
    return "num";
  }

  private noteFnArity(name: string, expr: Expr, scope: Map<string, K>, fn: FnInfo | null, top: boolean) {
    void scope;
    const ar = this.fnValArity(expr, fn);
    if (ar === null) {
      if (this.pass === 7) this.fail();
      return;
    }
    this.noteArity(fn, name, top, ar);
  }

  private noteArity(fn: FnInfo | null, name: string, top: boolean, arity: number) {
    const key = !fn || top ? `g:${name}` : `${fn.name}:${name}`;
    const prev = this.arities.get(key);
    if (prev !== undefined && prev !== arity) this.fail();
    this.arities.set(key, arity);
  }

  private arity(fn: FnInfo | null, name: string): number | null {
    if (fn) {
      const local = this.arities.get(`${fn.name}:${name}`);
      if (local !== undefined) return local;
      const i = fn.params.indexOf(name);
      if (i >= 0 && fn.paramArity[i] >= 0) return fn.paramArity[i];
    }
    const g = this.arities.get(`g:${name}`);
    return g === undefined ? null : g;
  }

  private fnValArity(expr: Expr, fn: FnInfo | null): number | null {
    if (expr.type === "fn") return this.lams.get(expr)?.params.length ?? null;
    if (expr.type === "ident") return this.arity(fn, expr.name);
    return null;
  }

  private isFnVal(expr: Expr, scope: Map<string, K>): boolean {
    if (expr.type === "fn") return true;
    if (expr.type === "ident") return scope.get(expr.name) === "fn" || this.globals.get(expr.name) === "fn";
    return false;
  }

  private liftLam(expr: Extract<Expr, { type: "fn" }>, outer: Map<string, K>): FnInfo | null {
    if (expr.params.length > 4) {
      this.fail();
      return null;
    }
    if (this.captures(expr, outer)) {
      this.fail();
      return null;
    }
    const known = this.lams.get(expr);
    if (known) return known;
    this.lamCount += 1;
    const info: FnInfo = {
      name: `lam${this.lamCount}`,
      params: expr.params,
      body: expr.body,
      paramK: expr.params.map(() => "num"),
      paramArity: expr.params.map(() => -1),
      ret: "void",
      line: expr.line,
      col: expr.col,
      lam: true,
      lamId: this.lamCount,
    };
    this.lams.set(expr, info);
    this.fns.set(info.name, info);
    return info;
  }

  private captures(expr: Extract<Expr, { type: "fn" }>, outer: Map<string, K>): boolean {
    const bound = new Set<string>(expr.params);
    return expr.body.some((stmt) => this.captureStmt(stmt, bound, outer));
  }

  private captureStmt(stmt: Stmt, bound: Set<string>, outer: Map<string, K>): boolean {
    switch (stmt.type) {
      case "let":
        if (this.captureExpr(stmt.expr, bound, outer)) return true;
        bound.add(stmt.name);
        return false;
      case "assign":
        if (!bound.has(stmt.name) && outer.has(stmt.name) && !this.globals.has(stmt.name)) return true;
        return this.captureExpr(stmt.expr, bound, outer);
      case "say":
      case "expr":
        return this.captureExpr(stmt.expr, bound, outer);
      case "return":
        return stmt.expr ? this.captureExpr(stmt.expr, bound, outer) : false;
      case "guard":
        return this.captureExpr(stmt.expr, bound, outer);
      case "if":
        if (this.captureExpr(stmt.cond, bound, outer)) return true;
        if (stmt.then.some((s) => this.captureStmt(s, new Set(bound), outer))) return true;
        return stmt.else ? stmt.else.some((s) => this.captureStmt(s, new Set(bound), outer)) : false;
      case "while":
        if (this.captureExpr(stmt.cond, bound, outer)) return true;
        return stmt.body.some((s) => this.captureStmt(s, new Set(bound), outer));
      case "for":
        if (this.captureExpr(stmt.expr, bound, outer)) return true;
        const next = new Set(bound);
        next.add(stmt.name);
        return stmt.body.some((s) => this.captureStmt(s, next, outer));
      case "block":
        return stmt.body.some((s) => this.captureStmt(s, new Set(bound), outer));
      case "indexAssign":
        return this.captureExpr(stmt.target, bound, outer) || this.captureExpr(stmt.index, bound, outer) || this.captureExpr(stmt.expr, bound, outer);
      default:
        return false;
    }
  }

  private captureExpr(expr: Expr, bound: Set<string>, outer: Map<string, K>): boolean {
    switch (expr.type) {
      case "ident":
        if (bound.has(expr.name) || this.globals.has(expr.name)) return false;
        if (this.fns.has(expr.name) && !this.fns.get(expr.name)?.lam) return false;
        return outer.has(expr.name);
      case "unary":
        return this.captureExpr(expr.expr, bound, outer);
      case "binary":
        return this.captureExpr(expr.left, bound, outer) || this.captureExpr(expr.right, bound, outer);
      case "index":
        return this.captureExpr(expr.target, bound, outer) || this.captureExpr(expr.index, bound, outer);
      case "call":
        return this.captureExpr(expr.callee, bound, outer) || expr.args.some((arg) => this.captureExpr(arg, bound, outer));
      case "fn": {
        const inner = new Set(bound);
        for (const name of expr.params) inner.add(name);
        return expr.body.some((stmt) => this.captureStmt(stmt, inner, outer));
      }
      default:
        return false;
    }
  }

  private checkLams() {
    for (const fn of this.fns.values()) {
      if (!fn.lam) continue;
      if (fn.paramK.some((k) => k !== "num")) this.fail();
      if (fn.ret !== "void" && fn.ret !== "num") this.fail();
    }
  }

  private zerosKind(expr: Extract<Expr, { type: "call" }>): K {
    const dtype = expr.args[1];
    if (!dtype) return "f64";
    if (dtype.type === "string" && (dtype.value === "f64" || dtype.value === "f32")) {
      return dtype.value;
    }
    this.fail();
    return "f64";
  }

  emit(stmts: Stmt[]): string | null {
    if (this.bad) return null;
    const parts: string[] = [this.prelude()];
    const globals = [...this.globals.entries()].map(([name, k]) => `static ${this.ctype(k)} ${this.g(name)};`);
    parts.push(globals.join("\n"));
    const decls: string[] = [];
    const bodies: string[] = [];
    const lams = [...this.fns.values()].filter((fn) => fn.lam).sort((a, b) => a.lamId - b.lamId);
    for (const fn of this.fns.values()) {
      const sig = this.fnSig(fn);
      decls.push(`${sig};`);
      bodies.push(this.emitFn(fn));
    }
    parts.push(decls.join("\n"));
    if (lams.length) {
      const wraps = lams.map((fn) => {
        const args = fn.params.map((_, i) => `a${i}`).join(", ");
        const call = `${this.fnNameC(fn)}(${args})`;
        const body = fn.ret === "void" ? `${call}; return 0;` : `return ${call};`;
        return `static double aegis_wrap_${fn.lamId}(double a0, double a1, double a2, double a3) { ${body} }`;
      });
      const table = `static double (*aegis_lams[])(double, double, double, double) = { 0, ${lams.map((fn) => `aegis_wrap_${fn.lamId}`).join(", ")} };`;
      parts.push(wraps.join("\n"));
      parts.push(table);
    }
    parts.push(bodies.join("\n"));
    parts.push("int main(int argc, char **argv) {");
    parts.push("  aegis_boot(argc, argv);");
    parts.push(this.emitBody(stmts.filter((s) => s.type !== "fn" && s.type !== "permit"), new Map(), null, 1));
    parts.push("  aegis_shutdown();");
    parts.push("  return 0;");
    parts.push("}");
    return parts.filter(Boolean).join("\n");
  }

  private fnSig(fn: FnInfo): string {
    const args = fn.params.map((name, i) => `${this.ctype(fn.paramK[i])} ${this.v(name)}`).join(", ");
    return `static ${fn.ret === "void" ? "void" : this.ctype(fn.ret)} ${this.fnNameC(fn)}(${args})`;
  }

  private emitFn(fn: FnInfo): string {
    const scope = new Map<string, K>();
    fn.params.forEach((name, i) => scope.set(name, fn.paramK[i]));
    const lines = [this.fnSig(fn) + " {", `  if (++aegis_depth > ${this.limits.depth}) aegis_fail_at("shield stopped the program — call stack too deep", ${fn.line}, ${fn.col});`];
    lines.push(this.emitBody(fn.body, scope, fn, 1));
    if (fn.ret !== "void") lines.push(`  aegis_depth--;`);
    if (fn.ret === "void") lines.push("  aegis_depth--;");
    else if (fn.ret === "num") lines.push("  return 0;");
    else if (fn.ret === "bool") lines.push("  return 0;");
    else lines.push(`  return (${this.ctype(fn.ret)}){0};`);
    lines.push("}");
    return lines.join("\n");
  }

  private emitBody(stmts: Stmt[], scope: Map<string, K>, fn: FnInfo | null, indent: number): string {
    return stmts.map((stmt) => this.emitStmt(stmt, scope, fn, indent)).join("\n");
  }

  private emitStmt(stmt: Stmt, scope: Map<string, K>, fn: FnInfo | null, indent: number): string {
    const pad = "  ".repeat(indent);
    switch (stmt.type) {
      case "let": {
        const k = this.ty(stmt.expr, scope);
        scope.set(stmt.name, k);
        const sym = this.exprSymLen(stmt.expr, scope);
        if (sym) this.symLen.set((fn ? "l:" : "g:") + stmt.name, sym);
        const name = fn ? this.v(stmt.name) : this.g(stmt.name);
        if (fn) return `${pad}${this.ctype(k)} ${name} = ${this.emitExpr(stmt.expr, scope, fn)};`;
        return `${pad}${name} = ${this.emitExpr(stmt.expr, scope, fn)};`;
      }
      case "assign": {
        const name = scope.has(stmt.name) ? this.v(stmt.name) : this.g(stmt.name);
        return `${pad}${name} = ${this.emitExpr(stmt.expr, scope, fn)};`;
      }
      case "say":
        return `${pad}${this.emitSay(stmt.expr, scope, fn)};`;
      case "expr":
        return `${pad}${this.emitExpr(stmt.expr, scope, fn)};`;
      case "return": {
        if (!stmt.expr || !fn || fn.ret === "void") return `${pad}{ aegis_depth--; return; }`;
        const retType = this.ctype(fn.ret);
        return `${pad}{ ${retType} aegis_ret = ${this.emitExpr(stmt.expr, scope, fn)}; aegis_depth--; return aegis_ret; }`;
      }
      case "guard": {
        this.noteGuard(stmt.expr, scope);
        const msg = stmt.message && stmt.message.type === "string" ? stmt.message.value : "guard failed";
        return `${pad}if (!${this.truth(stmt.expr, scope, fn)}) aegis_fail_at(${cString(msg)}, ${stmt.line}, ${stmt.col});`;
      }
      case "if": {
        const els = stmt.else ? ` else {\n${this.emitBody(stmt.else, scope, fn, indent + 1)}\n${pad}}` : "";
        return `${pad}if (${this.truth(stmt.cond, scope, fn)}) {\n${this.emitBody(stmt.then, scope, fn, indent + 1)}\n${pad}}${els}`;
      }
      case "while":
        return `${pad}while (${this.truth(stmt.cond, scope, fn)}) {\n${pad}  aegis_tick(${stmt.line}, ${stmt.col});\n${this.emitBody(stmt.body, scope, fn, indent + 1)}\n${pad}}`;
      case "for":
        return this.emitFor(stmt, scope, fn, indent);
      case "block":
        return `${pad}{\n${this.emitBody(stmt.body, new Map(scope), fn, indent + 1)}\n${pad}}`;
      case "indexAssign":
        return `${pad}${this.emitStore(stmt.target, stmt.index, stmt.expr, scope, fn)};`;
      default:
        return `${pad}/* skipped */`;
    }
  }

  private emitFor(stmt: Extract<Stmt, { type: "for" }>, scope: Map<string, K>, fn: FnInfo | null, indent: number): string {
    const pad = "  ".repeat(indent);
    const range = this.rangeOf(stmt.expr);
    if (!range) return `${pad}aegis_fail_at("for expects range()", ${stmt.line}, ${stmt.col});`;
    const start = range.length === 1 ? "0" : this.emitNum(range[0], scope, fn);
    const end = this.emitNum(range.length === 1 ? range[0] : range[1], scope, fn);
    const step = range.length === 3 ? this.emitNum(range[2], scope, fn) : "1";
    const id = this.v(stmt.name);
    const child = new Map(scope);
    child.set(stmt.name, "num");
    const stepOk = range.length < 3 || (range[2].type === "number" && range[2].value === 1);
    const startOk = range.length === 1 || (range[0].type === "number" && range[0].value === 0);
    const hiExpr = range.length === 1 ? range[0] : range[1];
    const hiKey = startOk && stepOk ? this.canon(hiExpr, scope) : null;
    const prevHi = this.loopHi.get(stmt.name);
    if (hiKey) this.loopHi.set(stmt.name, hiKey);
    const parallel =
      fn !== null &&
      (fn.name === "gemm" || fn.name === "gemm_at" || fn.name === "gemm_ta" || fn.name === "gemm_add" || fn.name === "gemm_at_add" || fn.name === "gemm_ta_add") &&
      this.loopDepth === 0;
    this.loopDepth += 1;
    const body = this.emitBody(stmt.body, child, fn, indent + 2);
    this.loopDepth -= 1;
    if (prevHi === undefined) this.loopHi.delete(stmt.name);
    else this.loopHi.set(stmt.name, prevHi);
    const pragma = parallel
      ? `${pad}#ifdef _OPENMP\n${pad}#pragma omp parallel for schedule(static) if(((int)(${end})) >= 64)\n${pad}#endif\n`
      : "";
    return `${pad}{
${pad}  aegis_check_range(${start}, ${end}, ${step}, ${stmt.line}, ${stmt.col});
${pad}  if ((${step}) > 0) {
${pragma}${pad}    for (int ${id} = (int)(${start}); ${id} < (int)(${end}); ${id} += (int)(${step})) {
${body}
${pad}    }
${pad}  } else {
${pad}    for (int ${id} = (int)(${start}); ${id} > (int)(${end}); ${id} += (int)(${step})) {
${body}
${pad}    }
${pad}  }
${pad}}`;
  }

  private emitSay(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    const k = this.ty(expr, scope);
    const v = this.emitExpr(expr, scope, fn);
    if (k === "str") return `aegis_say_str(${v})`;
    if (k === "bool") return `aegis_say_bool(${v})`;
    return `aegis_say_num(${v})`;
  }

  private emitStore(target: Expr, index: Expr, value: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    if (target.type !== "ident") return `aegis_fail_at("index assign expects a name", ${target.line}, ${target.col})`;
    const k = this.ty(target, scope);
    const buf = this.nameOf(target.name, scope, fn);
    const ix = this.emitIndex(target.name, index, scope, fn);
    const raw = this.safe(target.name, index, scope);
    const rhs = this.emitNum(value, scope, fn);
    if (k === "f32") return raw ? `${buf}.d[${ix}] = (float)(${rhs})` : `aegis_f32_put(${buf}, ${ix}, ${rhs})`;
    if (k === "i32") return raw ? `${buf}.d[${ix}] = (int)(${rhs})` : `aegis_i32_put(${buf}, ${ix}, (int)(${rhs}))`;
    return raw ? `${buf}.d[${ix}] = (${rhs})` : `aegis_f64_put(${buf}, ${ix}, ${rhs})`;
  }

  private emitExpr(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    switch (expr.type) {
      case "number":
        return Number.isInteger(expr.value) ? `${expr.value}.0` : String(expr.value);
      case "bool":
        return expr.value ? "1" : "0";
      case "string":
        return `aegis_lit(${cString(expr.value)}, ${utf8Len(expr.value)})`;
      case "ident":
        return this.nameOf(expr.name, scope, fn);
      case "unary":
        if (expr.op === "not") return `(!${this.truth(expr.expr, scope, fn)})`;
        return `aegis_neg(${this.emitNum(expr.expr, scope, fn)})`;
      case "binary":
        return this.emitBin(expr, scope, fn);
      case "index":
        return this.emitLoad(expr, scope, fn);
      case "call":
        return this.emitCall(expr, scope, fn);
      case "fn": {
        const info = this.lams.get(expr);
        return info ? `${info.lamId}.0` : "0";
      }
      default:
        return "0";
    }
  }

  private emitBin(expr: Extract<Expr, { type: "binary" }>, scope: Map<string, K>, fn: FnInfo | null): string {
    if (expr.op === "and") return `(${this.truth(expr.left, scope, fn)} ? ${this.emitExpr(expr.right, scope, fn)} : ${this.emitExpr(expr.left, scope, fn)})`;
    if (expr.op === "or") return `(${this.truth(expr.left, scope, fn)} ? ${this.emitExpr(expr.left, scope, fn)} : ${this.emitExpr(expr.right, scope, fn)})`;
    const l = this.emitNum(expr.left, scope, fn);
    const r = this.emitNum(expr.right, scope, fn);
    if (expr.op === "+" && (this.ty(expr.left, scope) === "str" || this.ty(expr.right, scope) === "str")) {
      return `aegis_concat(${this.asStr(expr.left, scope, fn)}, ${this.asStr(expr.right, scope, fn)})`;
    }
    const floaty = this.floaty(expr.left, scope) || this.floaty(expr.right, scope);
    if (expr.op === "+") return floaty ? `(${l} + ${r})` : `aegis_add(${l}, ${r})`;
    if (expr.op === "-") return floaty ? `(${l} - ${r})` : `aegis_sub(${l}, ${r})`;
    if (expr.op === "*") return floaty ? `(${l} * ${r})` : `aegis_mul(${l}, ${r})`;
    if (expr.op === "/") return `aegis_div(${l}, ${r})`;
    if (expr.op === "%") return `aegis_mod(${l}, ${r})`;
    const op = expr.op === "==" ? "==" : expr.op === "!=" ? "!=" : expr.op;
    if (this.ty(expr.left, scope) === "str" && this.ty(expr.right, scope) === "str") {
      const cmp = `aegis_strcmp(${this.emitExpr(expr.left, scope, fn)}, ${this.emitExpr(expr.right, scope, fn)})`;
      if (op === "==") return `(${cmp} == 0)`;
      if (op === "!=") return `(${cmp} != 0)`;
      return `(${cmp} ${op} 0)`;
    }
    return `(${l} ${op} ${r})`;
  }

  private emitLoad(expr: Extract<Expr, { type: "index" }>, scope: Map<string, K>, fn: FnInfo | null): string {
    if (expr.target.type !== "ident") return "0";
    const k = this.ty(expr.target, scope);
    const buf = this.nameOf(expr.target.name, scope, fn);
    const ix = this.emitIndex(expr.target.name, expr.index, scope, fn);
    const raw = this.safe(expr.target.name, expr.index, scope);
    if (k === "str") return `aegis_char_at(${buf}, ${ix})`;
    if (k === "f32") return raw ? `(double)${buf}.d[${ix}]` : `aegis_f32_at(${buf}, ${ix})`;
    if (k === "i32") return raw ? `(double)${buf}.d[${ix}]` : `aegis_i32_at(${buf}, ${ix})`;
    return raw ? `${buf}.d[${ix}]` : `aegis_f64_at(${buf}, ${ix})`;
  }

  private emitCall(expr: Extract<Expr, { type: "call" }>, scope: Map<string, K>, fn: FnInfo | null): string {
    if (this.isFnVal(expr.callee, scope)) {
      const args = [0, 1, 2, 3].map((i) => (expr.args[i] ? this.emitNum(expr.args[i], scope, fn) : "0")).join(", ");
      return `aegis_lams[(int)(${this.emitExpr(expr.callee, scope, fn)})](${args})`;
    }
    if (expr.callee.type !== "ident") return "0";
    const name = expr.callee.name;
    if (name === "len") {
      const arg = expr.args[0];
      if (arg.type === "ident") {
        const k = this.ty(arg, scope);
        if (k === "str" || k === "f64" || k === "f32" || k === "i32") return `${this.nameOf(arg.name, scope, fn)}.n`;
      }
      if (arg.type === "string") return `${utf8Len(arg.value)}`;
      return `${this.emitExpr(arg, scope, fn)}.n`;
    }
    if (name === "zeros") {
      const n = this.shapeLen(expr.args[0], scope, fn);
      const k = this.zerosKind(expr);
      return k === "f32" ? `aegis_f32_alloc(${n})` : `aegis_f64_alloc(${n})`;
    }
    if (name === "ints") return `aegis_i32_alloc((int)(${this.emitNum(expr.args[0], scope, fn)}))`;
    if (name === "bytes") return `aegis_bytes(${this.emitExpr(expr.args[0], scope, fn)})`;
    if (name === "readFile") return `aegis_read(${this.emitExpr(expr.args[0], scope, fn)}, ${expr.line}, ${expr.col})`;
    if (name === "exp" || name === "log" || name === "sqrt" || name === "tanh") {
      return `${name}(${this.emitNum(expr.args[0], scope, fn)})`;
    }
    if (name === "abs") return `fabs(${this.emitNum(expr.args[0], scope, fn)})`;
    if (name === "chr") return `aegis_chr((int)(${this.emitNum(expr.args[0], scope, fn)}))`;
    if (name === "alloc") return `aegis_pool_alloc(${this.emitNum(expr.args[0], scope, fn)})`;
    if (name === "buf") return `aegis_pool_buf(${this.emitNum(expr.args[0], scope, fn)})`;
    if (name === "grad") return `aegis_pool_grad(${this.emitNum(expr.args[0], scope, fn)})`;
    if (name === "mark") return `aegis_pool_mark()`;
    if (name === "rewind") return `aegis_pool_rewind()`;
    if (name === "bind") return `aegis_pool_bind(${this.emitNum(expr.args[0], scope, fn)}, ${this.emitExpr(expr.args[1], scope, fn)}, ${expr.line}, ${expr.col})`;
    if (name === "saveBundle") return `aegis_pool_save(${this.emitExpr(expr.args[0], scope, fn)}, ${expr.line}, ${expr.col})`;
    if (name === "loadBundle") return `aegis_pool_load(${this.emitExpr(expr.args[0], scope, fn)}, ${expr.line}, ${expr.col})`;
    if (name === "clock") return `aegis_millis(${expr.line}, ${expr.col})`;
    if (name === "slice") return `aegis_slice(${this.emitExpr(expr.args[0], scope, fn)}, ${this.emitNum(expr.args[1], scope, fn)}, ${this.emitNum(expr.args[2], scope, fn)}, ${expr.line}, ${expr.col})`;
    if (name === "ord") return `aegis_ord(${this.emitExpr(expr.args[0], scope, fn)})`;
    if (name === "intern") return `aegis_intern(${this.emitExpr(expr.args[0], scope, fn)})`;
    if (name === "lookup") return `aegis_lookup(${this.emitNum(expr.args[0], scope, fn)}, ${expr.line}, ${expr.col})`;
    if (name === "emit") return `aegis_emit(${this.emitExpr(expr.args[0], scope, fn)})`;
    if (name === "flush") return `aegis_flush()`;
    if (name === "fail") return `aegis_raise(${this.emitExpr(expr.args[0], scope, fn)}, ${this.emitNum(expr.args[1], scope, fn)}, ${this.emitNum(expr.args[2], scope, fn)})`;
    if (name === "replace") return `aegis_replace(${this.emitExpr(expr.args[0], scope, fn)}, ${this.emitExpr(expr.args[1], scope, fn)}, ${this.emitExpr(expr.args[2], scope, fn)})`;
    if (name === "numlit") return `aegis_numlit(${this.emitNum(expr.args[0], scope, fn)})`;
    if (name === "parsenum") return `aegis_parsenum(${this.emitExpr(expr.args[0], scope, fn)})`;
    const info = this.fns.get(name);
    if (!info) return "0";
    const args = expr.args.map((arg) => this.emitExpr(arg, scope, fn)).join(", ");
    return `${this.f(name)}(${args})`;
  }

  private emitNum(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    return this.emitExpr(expr, scope, fn);
  }

  private emitIndex(buf: string, index: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    void buf;
    return this.emitIx(index, scope, fn);
  }

  private emitIx(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    if (expr.type === "ident" && this.loopHi.has(expr.name)) return this.v(expr.name);
    if (expr.type === "ident") return `(int)(${this.nameOf(expr.name, scope, fn)})`;
    if (expr.type === "number") return String(Math.trunc(expr.value));
    if (expr.type === "binary" && (expr.op === "+" || expr.op === "-" || expr.op === "*")) {
      return `(${this.emitIx(expr.left, scope, fn)} ${expr.op} ${this.emitIx(expr.right, scope, fn)})`;
    }
    return `(int)(${this.emitNum(expr, scope, fn)})`;
  }

  private asStr(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    if (this.ty(expr, scope) === "str") return this.emitExpr(expr, scope, fn);
    return `aegis_from_num(${this.emitNum(expr, scope, fn)})`;
  }

  private truth(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    const k = this.ty(expr, scope);
    const v = this.emitExpr(expr, scope, fn);
    if (k === "bool" || k === "num" || k === "fn") return `(${v})`;
    if (k === "str") return `(${v}.n != 0)`;
    return `(${v}.n != 0)`;
  }

  private shapeLen(expr: Expr, scope: Map<string, K>, fn: FnInfo | null): string {
    if (expr.type === "list" && expr.items.length === 1) return `(int)(${this.emitNum(expr.items[0], scope, fn)})`;
    return "0";
  }

  private ty(expr: Expr, scope: Map<string, K>): K {
    switch (expr.type) {
      case "number":
        return "num";
      case "bool":
        return "bool";
      case "string":
        return "str";
      case "ident":
        return scope.get(expr.name) ?? this.globals.get(expr.name) ?? "num";
      case "unary":
        return expr.op === "not" ? "bool" : "num";
      case "binary":
        if ("< <= > >= == != and or".split(" ").includes(expr.op)) return "bool";
        if (expr.op === "+" && (this.ty(expr.left, scope) === "str" || this.ty(expr.right, scope) === "str")) return "str";
        return "num";
      case "index":
        if (expr.target.type === "ident" && this.ty(expr.target, scope) === "str") return "str";
        return "num";
      case "fn":
        return "fn";
      case "call":
        if (this.isFnVal(expr.callee, scope)) return "num";
        if (expr.callee.type === "ident") {
          if (expr.callee.name === "len") return "num";
          if (expr.callee.name === "zeros") return this.zerosKind(expr);
          if (expr.callee.name === "ints" || expr.callee.name === "bytes") return "i32";
          if (expr.callee.name === "readFile") return "str";
          if (expr.callee.name === "exp" || expr.callee.name === "log" || expr.callee.name === "sqrt" || expr.callee.name === "tanh" || expr.callee.name === "abs") return "num";
          if (expr.callee.name === "chr") return "str";
          if (expr.callee.name === "buf" || expr.callee.name === "grad") return "f32";
          if (expr.callee.name === "alloc" || expr.callee.name === "mark" || expr.callee.name === "rewind" || expr.callee.name === "clock") return "num";
          if (expr.callee.name === "bind" || expr.callee.name === "saveBundle" || expr.callee.name === "loadBundle") return "num";
          if (expr.callee.name === "slice" || expr.callee.name === "replace" || expr.callee.name === "lookup" || expr.callee.name === "numlit") return "str";
          if (expr.callee.name === "ord" || expr.callee.name === "intern" || expr.callee.name === "emit" || expr.callee.name === "flush" || expr.callee.name === "fail" || expr.callee.name === "parsenum") return "num";
          const info = this.fns.get(expr.callee.name);
          if (info && info.ret !== "void") return info.ret;
        }
        return "num";
      default:
        return "num";
    }
  }

  private floaty(expr: Expr, scope: Map<string, K>): boolean {
    if (expr.type === "number") return !Number.isInteger(expr.value);
    if (expr.type === "index" && expr.target.type === "ident") {
      const k = scope.get(expr.target.name) ?? this.globals.get(expr.target.name);
      return k === "f64" || k === "f32";
    }
    if (expr.type === "binary" && (expr.op === "+" || expr.op === "-" || expr.op === "*" || expr.op === "/")) {
      return this.floaty(expr.left, scope) || this.floaty(expr.right, scope);
    }
    if (expr.type === "ident") return false;
    if (expr.type === "call") return true;
    return false;
  }

  private safe(buf: string, index: Expr, scope: Map<string, K>): boolean {
    const need = this.upper(index, scope);
    if (!need) return false;
    const exact = this.symLen.get(this.symKey(buf, scope));
    if (exact && exact === need) return true;
    return this.proofs.has(`${buf}>=${need}`);
  }

  private proofs = new Set<string>();

  private noteGuard(expr: Expr, scope: Map<string, K>) {
    if (expr.type !== "binary" || (expr.op !== ">=" && expr.op !== ">")) return;
    if (expr.left.type !== "call" || expr.left.callee.type !== "ident" || expr.left.callee.name !== "len") return;
    const target = expr.left.args[0];
    if (!target || target.type !== "ident") return;
    const rhs = this.canon(expr.right, scope);
    if (!rhs) return;
    const key = expr.op === ">" ? rhs : rhs;
    this.proofs.add(`${target.name}>=${key}`);
  }

  private upper(index: Expr, scope: Map<string, K>): string | null {
    if (index.type === "ident") {
      const hi = this.loopHi.get(index.name);
      return hi ?? null;
    }
    if (index.type === "binary" && index.op === "+") {
      const l = this.upper(index.left, scope);
      const r = this.termSpan(index.right, scope);
      const ls = this.canon(index.left, scope);
      const rs = this.canon(index.right, scope);
      // i * inner + k  where k's bound is inner and i's bound is rows → rows*inner
      if (index.left.type === "binary" && index.left.op === "*" && index.right.type === "ident") {
        const i = index.left.left.type === "ident" ? index.left.left.name : index.left.right.type === "ident" ? index.left.right.name : null;
        const stride = index.left.left.type === "ident" && index.left.left.name !== i ? this.canon(index.left.left, scope) : this.canon(index.left.right, scope);
        const kHi = this.loopHi.get(index.right.name);
        const iHi = i ? this.loopHi.get(i) : null;
        if (i && stride && kHi && iHi && kHi === stride) return this.mulKey(iHi, stride);
      }
      if (l && rs === "1") return l;
      void r;
      void ls;
    }
    if (index.type === "number" && Number.isInteger(index.value) && index.value >= 0) {
      return String(index.value + 1);
    }
    return null;
  }

  private termSpan(expr: Expr, scope: Map<string, K>): string | null {
    return this.canon(expr, scope);
  }

  private loopHi = new Map<string, string>();
  private loopDepth = 0;

  private emitForHi(stmt: Extract<Stmt, { type: "for" }>, scope: Map<string, K>) {
    const range = this.rangeOf(stmt.expr);
    if (!range) return;
    const hiExpr = range.length === 1 ? range[0] : range[1];
    const key = this.canon(hiExpr, scope);
    if (key && (range.length < 3)) this.loopHi.set(stmt.name, key);
  }

  private canon(expr: Expr, scope: Map<string, K>): string | null {
    if (expr.type === "number" && Number.isInteger(expr.value)) return String(expr.value);
    if (expr.type === "ident") return expr.name;
    if (expr.type === "call" && expr.callee.type === "ident" && expr.callee.name === "len" && expr.args[0]?.type === "ident") {
      return `len(${expr.args[0].name})`;
    }
    if (expr.type === "binary" && (expr.op === "*" || expr.op === "+")) {
      const l = this.canon(expr.left, scope);
      const r = this.canon(expr.right, scope);
      if (!l || !r) return null;
      if (expr.op === "*") return this.mulKey(l, r);
      const parts = [...l.split("+"), ...r.split("+")].sort();
      return parts.join("+");
    }
    void scope;
    return null;
  }

  private mulKey(a: string, b: string): string {
    const parts = [...a.split("*"), ...b.split("*")].filter((p) => p !== "1").sort();
    return parts.join("*") || "1";
  }

  private exprSymLen(expr: Expr, scope: Map<string, K>): string | null {
    if (expr.type === "call" && expr.callee.type === "ident" && (expr.callee.name === "zeros" || expr.callee.name === "ints")) {
      const shape = expr.callee.name === "zeros" ? expr.args[0] : expr.args[0];
      if (shape && shape.type === "list" && shape.items.length === 1) return this.canon(shape.items[0], scope);
      if (shape && expr.callee.name === "ints") return this.canon(shape, scope);
    }
    if (expr.type === "call" && expr.callee.type === "ident" && expr.callee.name === "bytes") return null;
    return null;
  }

  private symKey(name: string, scope: Map<string, K>): string {
    return (scope.has(name) ? "l:" : "g:") + name;
  }

  private rangeOf(expr: Expr): Expr[] | null {
    if (expr.type !== "call" || expr.callee.type !== "ident" || expr.callee.name !== "range") return null;
    if (expr.args.length < 1 || expr.args.length > 3) return null;
    return expr.args;
  }

  private nameOf(name: string, scope: Map<string, K>, fn: FnInfo | null): string {
    if (this.loopHi.has(name)) return this.v(name);
    if (fn && scope.has(name)) return this.v(name);
    if (this.globals.has(name)) return this.g(name);
    return this.v(name);
  }

  private ctype(k: K): string {
    if (k === "f64") return "Af64";
    if (k === "f32") return "Af32";
    if (k === "i32") return "Ai32";
    if (k === "str") return "Astr";
    if (k === "bool") return "int";
    return "double";
  }

  private fnNameC(fn: FnInfo): string {
    if (fn.lam) return `aegis_lam_${fn.lamId}`;
    return this.f(fn.name);
  }

  private v(name: string): string {
    return `v_${name}`;
  }
  private g(name: string): string {
    return `g_${name}`;
  }
  private f(name: string): string {
    return `f_${name}`;
  }

  private prelude(): string {
    const files = this.permits.has("files") ? 1 : 0;
    const clock = this.permits.has("clock") ? 1 : 0;
    return `#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
${preludeRuntime(this.limits, files, clock)}`;
  }
}

function utf8Len(value: string): number {
  return new TextEncoder().encode(value).length;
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

function preludeRuntime(limits: Limits, files: number, clock: number): string {
  return `
typedef struct { double *d; int n; } Af64;
typedef struct { float *d; int n; } Af32;
typedef struct { int *d; int n; } Ai32;
typedef struct { char *d; int n; int owned; } Astr;

static int aegis_budget = ${limits.steps};
static int aegis_lines;
static int aegis_depth;
static int aegis_files = ${files};
static int aegis_clock_ok = ${clock};
static char aegis_root[4096];
static int aegis_max_bytes;
static int aegis_have_root;

static void aegis_fail_at(const char *msg, int line, int col) {
  fprintf(stderr, "%d\\t%d\\t%s\\n", line, col, msg);
  fprintf(stderr, "##steps\\t%d\\n", ${limits.steps} - aegis_budget);
  exit(1);
}
static void aegis_shutdown(void) {
  fprintf(stderr, "##steps\\t%d\\n", ${limits.steps} - aegis_budget);
}
static void aegis_boot(int argc, char **argv) {
  if (argc >= 3 && argv[1][0]) {
    snprintf(aegis_root, sizeof aegis_root, "%s", argv[1]);
    aegis_max_bytes = atoi(argv[2]);
    aegis_have_root = aegis_max_bytes > 0;
  }
}
static void aegis_tick(int line, int col) {
  if (aegis_budget <= 0) aegis_fail_at("shield stopped the program — too many steps", line, col);
  aegis_budget--;
}
static void aegis_check_range(double start, double end, double step, int line, int col) {
  if (start != trunc(start) || end != trunc(end) || step != trunc(step)) aegis_fail_at("range() expects an integer", line, col);
  if (step == 0) aegis_fail_at("range() step cannot be 0", line, col);
  double count = 0;
  if (step > 0 && end > start) count = ceil((end - start) / step);
  else if (step < 0 && start > end) count = ceil((start - end) / -step);
  if (!(count < 2147483647.0) || count > ${limits.range}) aegis_fail_at("range() is too large", line, col);
  if (count > aegis_budget) aegis_fail_at("shield stopped the program — too many steps", line, col);
  aegis_budget -= (int)count;
}
static void aegis_say_line(void) {
  if (aegis_lines >= ${limits.lines}) aegis_fail_at("shield stopped the program — too much output", 1, 1);
  aegis_lines++;
}
static void aegis_say_num(double v) {
  aegis_say_line();
  if (isfinite(v) && v == trunc(v) && fabs(v) < 1e15) printf("%.0f\\n", v);
  else printf("%.12g\\n", v);
  fflush(stdout);
}
static void aegis_say_bool(int v) { aegis_say_line(); printf("%s\\n", v ? "true" : "false"); fflush(stdout); }
static void aegis_say_str(Astr s) { aegis_say_line(); fwrite(s.d, 1, (size_t)s.n, stdout); fputc('\\n', stdout); fflush(stdout); }
static double aegis_add(double a, double b) {
  double s = a + b;
  if (a == trunc(a) && b == trunc(b) && (s > 9007199254740991.0 || s < -9007199254740991.0)) aegis_fail_at("integer overflow", 1, 1);
  return s;
}
static double aegis_sub(double a, double b) { return aegis_add(a, -b); }
static double aegis_mul(double a, double b) {
  double s = a * b;
  if (a == trunc(a) && b == trunc(b) && (s > 9007199254740991.0 || s < -9007199254740991.0)) aegis_fail_at("integer overflow", 1, 1);
  return s;
}
static double aegis_div(double a, double b) { if (b == 0) aegis_fail_at("division by zero", 1, 1); return a / b; }
static double aegis_mod(double a, double b) { if (b == 0) aegis_fail_at("modulo by zero", 1, 1); return fmod(a, b); }
static double aegis_neg(double a) {
  double s = -a;
  if (a == trunc(a) && (s > 9007199254740991.0 || s < -9007199254740991.0)) aegis_fail_at("integer overflow", 1, 1);
  return s;
}
static void *aegis_alloc(size_t n, size_t w) {
  if (n > 8388608u) aegis_fail_at("tensor is over the element cap", 1, 1);
  void *p = calloc(n ? n : 1, w);
  if (!p) aegis_fail_at("out of memory", 1, 1);
  return p;
}
static Af64 aegis_f64_alloc(int n) { if (n < 0) aegis_fail_at("tensor is over the element cap", 1, 1); Af64 a; a.n = n; a.d = (double *)aegis_alloc((size_t)n, sizeof(double)); return a; }
static Af32 aegis_f32_alloc(int n) { if (n < 0) aegis_fail_at("tensor is over the element cap", 1, 1); Af32 a; a.n = n; a.d = (float *)aegis_alloc((size_t)n, sizeof(float)); return a; }
static Ai32 aegis_i32_alloc(int n) { if (n < 0) aegis_fail_at("tensor is over the element cap", 1, 1); Ai32 a; a.n = n; a.d = (int *)aegis_alloc((size_t)n, sizeof(int)); return a; }
static double aegis_f64_at(Af64 a, int i) { if (i < 0) i += a.n; if ((unsigned)i >= (unsigned)a.n) aegis_fail_at("index out of range", 1, 1); return a.d[i]; }
static double aegis_f32_at(Af32 a, int i) { if (i < 0) i += a.n; if ((unsigned)i >= (unsigned)a.n) aegis_fail_at("index out of range", 1, 1); return a.d[i]; }
static double aegis_i32_at(Ai32 a, int i) { if (i < 0) i += a.n; if ((unsigned)i >= (unsigned)a.n) aegis_fail_at("index out of range", 1, 1); return a.d[i]; }
static void aegis_f64_put(Af64 a, int i, double v) { if (i < 0) i += a.n; if ((unsigned)i >= (unsigned)a.n) aegis_fail_at("index out of range", 1, 1); a.d[i] = v; }
static void aegis_f32_put(Af32 a, int i, double v) { if (i < 0) i += a.n; if ((unsigned)i >= (unsigned)a.n) aegis_fail_at("index out of range", 1, 1); a.d[i] = (float)v; }
static void aegis_i32_put(Ai32 a, int i, int v) { if (i < 0) i += a.n; if ((unsigned)i >= (unsigned)a.n) aegis_fail_at("index out of range", 1, 1); a.d[i] = v; }
static Astr aegis_lit(const char *s, int n) { Astr a; a.d = (char *)s; a.n = n; a.owned = 0; return a; }
static Astr aegis_concat(Astr x, Astr y) {
  Astr a; a.n = x.n + y.n; a.owned = 1; a.d = (char *)aegis_alloc((size_t)a.n + 1, 1);
  memcpy(a.d, x.d, (size_t)x.n); memcpy(a.d + x.n, y.d, (size_t)y.n); a.d[a.n] = 0; return a;
}
static Astr aegis_from_num(double v) {
  char tmp[64];
  int n = snprintf(tmp, sizeof tmp, "%.12g", v);
  Astr a; a.n = n < 0 ? 0 : n; a.owned = 1; a.d = (char *)aegis_alloc((size_t)a.n + 1, 1);
  memcpy(a.d, tmp, (size_t)a.n); a.d[a.n] = 0; return a;
}
static int aegis_strcmp(Astr x, Astr y) {
  int n = x.n < y.n ? x.n : y.n;
  int c = memcmp(x.d, y.d, (size_t)n);
  if (c != 0) return c;
  return x.n - y.n;
}
static Astr aegis_char_at(Astr s, int i) {
  if (i < 0) i += s.n;
  if ((unsigned)i >= (unsigned)s.n) aegis_fail_at("text index out of range", 1, 1);
  Astr a; a.d = s.d + i; a.n = 1; a.owned = 0; return a;
}
static Astr aegis_chr(int c) {
  Astr a; a.n = 1; a.owned = 1; a.d = (char *)aegis_alloc(2, 1);
  a.d[0] = (char)(c & 255); a.d[1] = 0; return a;
}
static Ai32 aegis_bytes(Astr s) {
  Ai32 a = aegis_i32_alloc(s.n);
  for (int i = 0; i < s.n; i++) a.d[i] = (unsigned char)s.d[i];
  return a;
}
static int aegis_under(const char *resolved) {
  size_t n = strlen(aegis_root);
  if (strncmp(resolved, aegis_root, n) != 0) return 0;
  if (resolved[n] != 0 && resolved[n] != '/') return 0;
  return 1;
}
static Astr aegis_read(Astr path, int line, int col) {
  if (!aegis_files) aegis_fail_at("readFile() is sealed — add 'permit files'", line, col);
  if (!aegis_have_root) aegis_fail_at("files are sealed by the host", line, col);
  if (path.n <= 0 || path.n > 4096) aegis_fail_at("path rejected", line, col);
  for (int i = 0; i < path.n; i++) if (path.d[i] == 0) aegis_fail_at("path rejected", line, col);
  char user[4097];
  memcpy(user, path.d, (size_t)path.n); user[path.n] = 0;
  if (user[0] == '/' || strstr(user, "..")) aegis_fail_at("path escapes the file root", line, col);
  char joined[8192];
  snprintf(joined, sizeof joined, "%s/%s", aegis_root, user);
  char resolved[4096];
  if (!realpath(joined, resolved) || !aegis_under(resolved)) aegis_fail_at("path escapes the file root", line, col);
  FILE *f = fopen(resolved, "rb");
  if (!f) aegis_fail_at("not a file", line, col);
  if (fseek(f, 0, SEEK_END) != 0) aegis_fail_at("not a file", line, col);
  long sz = ftell(f);
  if (sz < 0 || sz > aegis_max_bytes) aegis_fail_at("file is over the size cap", line, col);
  rewind(f);
  Astr a; a.n = (int)sz; a.owned = 1; a.d = (char *)aegis_alloc((size_t)a.n + 1, 1);
  if (a.n && fread(a.d, 1, (size_t)a.n, f) != (size_t)a.n) aegis_fail_at("not a file", line, col);
  a.d[a.n] = 0; fclose(f); return a;
}
static double aegis_millis(int line, int col) {
  if (!aegis_clock_ok) aegis_fail_at("clock() is sealed — add 'permit clock'", line, col);
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}
#define AEGIS_POOL 384
static Af32 aegis_pv[AEGIS_POOL];
static Af32 aegis_pg[AEGIS_POOL];
static int aegis_pn;
static int aegis_pm;
static int aegis_ph;
static char aegis_pname[AEGIS_POOL][32];
static int aegis_pnamed[AEGIS_POOL];
static double aegis_pool_alloc(double n) {
  int len = (int)n;
  if (len < 0) aegis_fail_at("tensor is over the element cap", 1, 1);
  if (aegis_pn < aegis_ph && aegis_pv[aegis_pn].n == len) {
    int id = aegis_pn++;
    memset(aegis_pg[id].d, 0, (size_t)len * sizeof(float));
    return id;
  }
  if (aegis_pn >= AEGIS_POOL) aegis_fail_at("tape pool is full", 1, 1);
  if (aegis_pn < aegis_ph) {
    free(aegis_pv[aegis_pn].d);
    free(aegis_pg[aegis_pn].d);
  }
  int id = aegis_pn++;
  if (id >= aegis_ph) aegis_ph = id + 1;
  aegis_pv[id] = aegis_f32_alloc(len);
  aegis_pg[id] = aegis_f32_alloc(len);
  aegis_pnamed[id] = 0;
  return id;
}
static Af32 aegis_pool_buf(double id) {
  int i = (int)id;
  if (i < 0 || i >= aegis_pn) aegis_fail_at("tensor id out of range", 1, 1);
  return aegis_pv[i];
}
static Af32 aegis_pool_grad(double id) {
  int i = (int)id;
  if (i < 0 || i >= aegis_pn) aegis_fail_at("tensor id out of range", 1, 1);
  return aegis_pg[i];
}
static double aegis_pool_mark(void) { aegis_pm = aegis_pn; return 0; }
static double aegis_pool_rewind(void) { aegis_pn = aegis_pm; return 0; }
static int aegis_resolve(const char *user, char *out, int outlen, int line, int col) {
  if (!aegis_files) aegis_fail_at("saveBundle() is sealed — add 'permit files'", line, col);
  if (!aegis_have_root) aegis_fail_at("files are sealed by the host", line, col);
  if (!user[0] || user[0] == '/' || strstr(user, "..")) aegis_fail_at("path escapes the file root", line, col);
  char joined[8192];
  snprintf(joined, sizeof joined, "%s/%s", aegis_root, user);
  char resolved[4096];
  if (realpath(joined, resolved)) {
    if (!aegis_under(resolved)) aegis_fail_at("path escapes the file root", line, col);
    snprintf(out, outlen, "%s", resolved);
    return 0;
  }
  char parent[8192];
  snprintf(parent, sizeof parent, "%s", joined);
  char *slash = strrchr(parent, '/');
  if (!slash || slash == parent) aegis_fail_at("path rejected", line, col);
  char base[256];
  snprintf(base, sizeof base, "%s", slash + 1);
  *slash = 0;
  if (!realpath(parent, resolved) || !aegis_under(resolved)) aegis_fail_at("path escapes the file root", line, col);
  snprintf(out, outlen, "%s/%s", resolved, base);
  return 0;
}
static void aegis_put_u16(unsigned char *p, unsigned v) { p[0] = (unsigned char)v; p[1] = (unsigned char)(v >> 8); }
static void aegis_put_u32(unsigned char *p, unsigned v) {
  p[0] = (unsigned char)v; p[1] = (unsigned char)(v >> 8); p[2] = (unsigned char)(v >> 16); p[3] = (unsigned char)(v >> 24);
}
static unsigned aegis_get_u16(const unsigned char *p) { return (unsigned)p[0] | ((unsigned)p[1] << 8); }
static unsigned aegis_get_u32(const unsigned char *p) {
  return (unsigned)p[0] | ((unsigned)p[1] << 8) | ((unsigned)p[2] << 16) | ((unsigned)p[3] << 24);
}
static double aegis_pool_bind(double id, Astr name, int line, int col) {
  int i = (int)id;
  if (i < 0 || i >= aegis_pn) aegis_fail_at("tensor id out of range", line, col);
  if (name.n < 1 || name.n > 31) aegis_fail_at("tensor name is invalid", line, col);
  memcpy(aegis_pname[i], name.d, (size_t)name.n);
  aegis_pname[i][name.n] = 0;
  aegis_pnamed[i] = 1;
  return 0;
}
static double aegis_pool_save(Astr path, int line, int col) {
  char user[4097];
  if (path.n <= 0 || path.n > 4096) aegis_fail_at("path rejected", line, col);
  for (int i = 0; i < path.n; i++) if (path.d[i] == 0) aegis_fail_at("path rejected", line, col);
  memcpy(user, path.d, (size_t)path.n); user[path.n] = 0;
  char full[8192];
  aegis_resolve(user, full, (int)sizeof full, line, col);
  int count = 0;
  for (int i = 0; i < aegis_pm; i++) if (aegis_pnamed[i]) count++;
  if (count < 1 || count > 64) aegis_fail_at("bundle must hold 1 to 64 tensors", line, col);
  size_t cap = 4096;
  unsigned char *buf = (unsigned char *)malloc(cap);
  if (!buf) aegis_fail_at("out of memory", line, col);
  memset(buf, 0, cap);
  size_t used = 12;
  buf[0] = 'A'; buf[1] = 'G'; buf[2] = 'W'; buf[3] = 'T';
  aegis_put_u32(buf + 4, 1);
  aegis_put_u32(buf + 8, (unsigned)count);
  for (int i = 0; i < aegis_pm; i++) {
    if (!aegis_pnamed[i]) continue;
    size_t nl = strlen(aegis_pname[i]);
    size_t header = 2 + nl + 2 + 4;
    size_t start = (used + header + 7u) & ~7u;
    size_t nbytes = (size_t)aegis_pv[i].n * 4u;
    size_t need = start + nbytes;
    if (need > cap) {
      size_t old = cap;
      while (cap < need) cap *= 2;
      unsigned char *nbuf = (unsigned char *)realloc(buf, cap);
      if (!nbuf) aegis_fail_at("out of memory", line, col);
      buf = nbuf;
      memset(buf + old, 0, cap - old);
    }
    aegis_put_u16(buf + used, (unsigned)nl);
    memcpy(buf + used + 2, aegis_pname[i], nl);
    size_t c = used + 2 + nl;
    buf[c] = 1;
    buf[c + 1] = 1;
    aegis_put_u32(buf + c + 2, (unsigned)aegis_pv[i].n);
    if (start > c + 6) memset(buf + c + 6, 0, start - (c + 6));
    memcpy(buf + start, aegis_pv[i].d, nbytes);
    used = need;
  }
  FILE *f = fopen(full, "wb");
  if (!f) aegis_fail_at("not a file", line, col);
  if (fwrite(buf, 1, used, f) != used) aegis_fail_at("not a file", line, col);
  fclose(f);
  free(buf);
  return 0;
}
static int aegis_find_name(const char *name) {
  for (int i = 0; i < aegis_pm; i++) if (aegis_pnamed[i] && strcmp(aegis_pname[i], name) == 0) return i;
  return -1;
}
static double aegis_pool_load(Astr path, int line, int col) {
  char user[4097];
  if (path.n <= 0 || path.n > 4096) aegis_fail_at("path rejected", line, col);
  for (int i = 0; i < path.n; i++) if (path.d[i] == 0) aegis_fail_at("path rejected", line, col);
  memcpy(user, path.d, (size_t)path.n); user[path.n] = 0;
  char full[8192];
  aegis_resolve(user, full, (int)sizeof full, line, col);
  FILE *f = fopen(full, "rb");
  if (!f) aegis_fail_at("not a file", line, col);
  if (fseek(f, 0, SEEK_END) != 0) aegis_fail_at("checkpoint is truncated", line, col);
  long sz = ftell(f);
  if (sz < 12 || sz > aegis_max_bytes) aegis_fail_at("checkpoint is truncated", line, col);
  rewind(f);
  unsigned char *buf = (unsigned char *)malloc((size_t)sz);
  if (!buf) aegis_fail_at("out of memory", line, col);
  if (fread(buf, 1, (size_t)sz, f) != (size_t)sz) aegis_fail_at("checkpoint is truncated", line, col);
  fclose(f);
  if (buf[0] != 'A' || buf[1] != 'G' || buf[2] != 'W' || buf[3] != 'T') aegis_fail_at("checkpoint magic does not match", line, col);
  if (aegis_get_u32(buf + 4) != 1) aegis_fail_at("checkpoint version is not supported", line, col);
  unsigned count = aegis_get_u32(buf + 8);
  int named = 0;
  int matched = 0;
  for (int i = 0; i < aegis_pm; i++) if (aegis_pnamed[i]) named++;
  size_t cursor = 12;
  for (unsigned n = 0; n < count; n++) {
    if (cursor + 2 > (size_t)sz) aegis_fail_at("checkpoint is truncated", line, col);
    unsigned nl = aegis_get_u16(buf + cursor);
    cursor += 2;
    if (nl < 1 || nl > 31 || cursor + nl + 2 > (size_t)sz) aegis_fail_at("checkpoint name is invalid", line, col);
    char name[32];
    memcpy(name, buf + cursor, nl); name[nl] = 0;
    cursor += nl;
    unsigned code = buf[cursor];
    unsigned rank = buf[cursor + 1];
    cursor += 2;
    if (code != 1 || rank != 1) aegis_fail_at("checkpoint tensor header is invalid", line, col);
    if (cursor + 4 > (size_t)sz) aegis_fail_at("checkpoint is truncated", line, col);
    unsigned dim = aegis_get_u32(buf + cursor);
    cursor += 4;
    size_t start = (cursor + 7u) & ~7u;
    size_t nbytes = (size_t)dim * 4u;
    if (start + nbytes > (size_t)sz) aegis_fail_at("checkpoint is truncated", line, col);
    int id = aegis_find_name(name);
    if (id >= 0) {
      if ((unsigned)aegis_pv[id].n != dim) aegis_fail_at("checkpoint shape is invalid", line, col);
      memcpy(aegis_pv[id].d, buf + start, nbytes);
      matched++;
    }
    cursor = start + nbytes;
  }
  free(buf);
  if (matched != named) aegis_fail_at("checkpoint is missing a tensor", line, col);
  return 0;
}
static Astr aegis_slice(Astr s, double ia, double ib, int line, int col) {
  int a = (int)ia, b = (int)ib;
  if (a < 0 || b < a || b > s.n) aegis_fail_at("slice is out of range", line, col);
  Astr o; o.n = b - a; o.owned = 1; o.d = (char *)aegis_alloc((size_t)o.n + 1, 1);
  if (o.n) memcpy(o.d, s.d + a, (size_t)o.n);
  o.d[o.n] = 0;
  return o;
}
static double aegis_ord(Astr s) { if (s.n <= 0) return 0; return (unsigned char)s.d[0]; }
#define AEGIS_STAB 262144
static Astr aegis_stab_s[AEGIS_STAB];
static int aegis_stab_n;
static double aegis_intern(Astr s) {
  for (int i = 0; i < aegis_stab_n; i++) {
    if (aegis_stab_s[i].n == s.n && (s.n == 0 || memcmp(aegis_stab_s[i].d, s.d, (size_t)s.n) == 0)) return i;
  }
  if (aegis_stab_n >= AEGIS_STAB) aegis_fail_at("string table is full", 1, 1);
  Astr o; o.n = s.n; o.owned = 1; o.d = (char *)aegis_alloc((size_t)s.n + 1, 1);
  if (s.n) memcpy(o.d, s.d, (size_t)s.n);
  o.d[o.n] = 0;
  aegis_stab_s[aegis_stab_n] = o;
  return aegis_stab_n++;
}
static Astr aegis_lookup(double id, int line, int col) {
  int i = (int)id;
  if (i < 0 || i >= aegis_stab_n) aegis_fail_at("string id out of range", line, col);
  return aegis_stab_s[i];
}
static char *aegis_out_d;
static size_t aegis_out_n, aegis_out_cap;
static double aegis_emit(Astr s) {
  if (aegis_out_n + (size_t)s.n > 8388608u) aegis_fail_at("compiler output is over the cap", 1, 1);
  if (aegis_out_n + (size_t)s.n + 1 > aegis_out_cap) {
    size_t cap = aegis_out_cap ? aegis_out_cap * 2 : 4096;
    while (cap < aegis_out_n + (size_t)s.n + 1) cap *= 2;
    char *nbuf = (char *)realloc(aegis_out_d, cap);
    if (!nbuf) aegis_fail_at("out of memory", 1, 1);
    aegis_out_d = nbuf;
    aegis_out_cap = cap;
  }
  if (s.n) memcpy(aegis_out_d + aegis_out_n, s.d, (size_t)s.n);
  aegis_out_n += (size_t)s.n;
  return 0;
}
static double aegis_flush(void) {
  if (aegis_out_n) fwrite(aegis_out_d, 1, aegis_out_n, stdout);
  fflush(stdout);
  return 0;
}
static double aegis_raise(Astr msg, double line, double col) {
  char tmp[1200];
  int n = msg.n;
  if (n > 1100) n = 1100;
  if (n > 0) memcpy(tmp, msg.d, (size_t)n);
  tmp[n] = 0;
  aegis_fail_at(tmp, (int)line, (int)col);
  return 0;
}
static Astr aegis_replace(Astr s, Astr a, Astr b) {
  if (a.n <= 0) return s;
  size_t cap = (size_t)s.n + 64, used = 0;
  char *buf = (char *)malloc(cap);
  if (!buf) aegis_fail_at("out of memory", 1, 1);
  for (int i = 0; i < s.n; ) {
    int match = i + a.n <= s.n && memcmp(s.d + i, a.d, (size_t)a.n) == 0;
    size_t take = match ? (size_t)b.n : 1;
    const char *from = match ? b.d : s.d + i;
    if (used + take + 1 > cap) {
      while (used + take + 1 > cap) cap *= 2;
      char *nbuf = (char *)realloc(buf, cap);
      if (!nbuf) aegis_fail_at("out of memory", 1, 1);
      buf = nbuf;
    }
    if (take) memcpy(buf + used, from, take);
    used += take;
    i += match ? a.n : 1;
  }
  Astr o; o.n = (int)used; o.owned = 1; o.d = (char *)aegis_alloc(used + 1, 1);
  if (used) memcpy(o.d, buf, used);
  o.d[o.n] = 0;
  free(buf);
  return o;
}
static double aegis_parsenum(Astr s) {
  char tmp[256];
  int n = s.n;
  if (n > 250) n = 250;
  if (n > 0) memcpy(tmp, s.d, (size_t)n);
  tmp[n] = 0;
  return strtod(tmp, 0);
}
static Astr aegis_lit_owned(const char *s, int n);
static Astr aegis_numlit(double v) {
  char tmp[64];
  snprintf(tmp, sizeof tmp, "%.16g", v);
  char *e = strchr(tmp, 'e');
  if (e) {
    int exp = atoi(e + 1);
    if (exp >= -6 && exp < 21) {
      int prec = exp < 0 ? -exp : 0;
      const char *m = tmp;
      int md = 0;
      for (const char *p = tmp; p < e; p++) if (*p >= '0' && *p <= '9') md++;
      if (md > 1 && exp < 0) prec += md - 1;
      if (prec > 20) prec = 20;
      snprintf(tmp, sizeof tmp, "%.*f", prec, v);
      int n = (int)strlen(tmp);
      while (n > 0 && tmp[n - 1] == '0') tmp[--n] = 0;
      if (n > 0 && tmp[n - 1] == '.') tmp[--n] = 0;
    } else {
      char out[64];
      int j = 0;
      for (int i = 0; tmp[i] && j < 60; ) {
        out[j++] = tmp[i];
        if (tmp[i] == 'e' && (tmp[i + 1] == '+' || tmp[i + 1] == '-')) {
          out[j++] = tmp[++i];
          i++;
          while (tmp[i] == '0' && tmp[i + 1]) i++;
          continue;
        }
        i++;
      }
      out[j] = 0;
      snprintf(tmp, sizeof tmp, "%s", out);
    }
  }
  return aegis_lit_owned(tmp, (int)strlen(tmp));
}
static Astr aegis_lit_owned(const char *s, int n) {
  Astr a; a.n = n; a.owned = 1; a.d = (char *)aegis_alloc((size_t)n + 1, 1);
  if (n) memcpy(a.d, s, (size_t)n);
  a.d[a.n] = 0;
  return a;
}
`;
}
