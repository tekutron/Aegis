import type { Expr, Stmt } from "./ast.ts";
import { XaeError } from "./errors.ts";
import { lex, type Token, type TokenType } from "./lexer.ts";
import { capCeiling, isCapPermit, isEffectPermit } from "./limits.ts";

const TYPES = new Set(["number", "text", "bool", "list", "fn", "null", "seal", "vec", "tensor", "vocab", "profile"]);

export function parse(source: string): Stmt[] {
  return new Parser(lex(source)).parse();
}

class Parser {
  private i = 0;
  private fnDepth = 0;
  private nest = 0;
  private scopes: Set<string>[] = [new Set()];
  private readonly tokens: Token[];

  constructor(tokens: Token[]) {
    this.tokens = tokens;
  }

  parse(): Stmt[] {
    this.prebind(false);
    const stmts: Stmt[] = [];
    while (true) {
      this.skipNl();
      if (this.check("eof")) break;
      stmts.push(this.statementBody());
      this.endStmt();
    }
    return stmts;
  }

  private statementBody(): Stmt {
    if (this.check("let")) return this.letStmt();
    if (this.peek().type === "ident" && this.peek().lexeme === "extern" && this.lookahead(1).type === "fn") return this.externStmt();
    if (this.check("fn") && this.lookahead(1).type === "ident") return this.fnStmt();
    if (this.check("if")) return this.ifStmt();
    if (this.check("while")) return this.whileStmt();
    if (this.check("for")) return this.forStmt();
    if (this.check("return")) return this.returnStmt();
    if (this.check("guard")) return this.guardStmt();
    if (this.check("permit")) return this.permitStmt();
    if (this.check("say")) return this.sayStmt();
    if (this.looksLikeFn()) return this.compactFn();
    if (this.peek().type === "ident" && this.lookahead(1).type === "=" && !this.known(this.peek().lexeme)) return this.bindStmt();
    if (this.check("{")) {
      const tok = this.peek();
      return { type: "block", body: this.block(), line: tok.line, col: tok.col };
    }
    if (this.check("else")) {
      const tok = this.peek();
      throw new XaeError("'else' without a matching 'if'", tok.line, tok.col);
    }

    const expr = this.expression();
    if (this.match("=")) {
      const value = this.expression();
      if (expr.type === "ident") {
        return { type: "assign", name: expr.name, expr: value, line: expr.line, col: expr.col };
      }
      if (expr.type === "index") {
        return {
          type: "indexAssign",
          target: expr.target,
          index: expr.index,
          expr: value,
          line: expr.line,
          col: expr.col,
        };
      }
      if (expr.type === "member") {
        return {
          type: "fieldAssign",
          target: expr.target,
          name: expr.name,
          expr: value,
          line: expr.line,
          col: expr.col,
        };
      }
      throw new XaeError("can't assign to that", expr.line, expr.col);
    }
    return { type: "expr", expr, line: expr.line, col: expr.col };
  }

  private letStmt(): Stmt {
    const tok = this.advance();
    const name = this.consume("ident", "expected a name after let");
    this.consume("=", "expected '='");
    const expr = this.expression();
    this.bind(name.lexeme);
    return { type: "let", name: name.lexeme, expr, line: tok.line, col: tok.col };
  }

  private bindStmt(): Stmt {
    const name = this.advance();
    this.consume("=", "expected '='");
    const expr = this.expression();
    this.bind(name.lexeme);
    return { type: "let", name: name.lexeme, expr, line: name.line, col: name.col };
  }

  private externStmt(): Stmt {
    const tok = this.advance();
    this.consume("fn", "expected 'fn' after extern");
    const name = this.consume("ident", "expected a C function name");
    const params = this.paramList();
    return { type: "extern", name: name.lexeme, params, line: tok.line, col: tok.col };
  }

  private fnStmt(): Stmt {
    const tok = this.advance();
    return this.finishFunction(tok, true);
  }

  private compactFn(): Stmt {
    return this.finishFunction(this.peek(), false);
  }

  private finishFunction(tok: Token, keyword: boolean): Stmt {
    const name = this.consume("ident", "expected a function name");
    const params = this.paramList();
    this.fnDepth += 1;
    const body = this.block(params);
    this.fnDepth -= 1;
    if (!keyword) this.implicitReturn(body);
    return { type: "fn", name: name.lexeme, params, body, line: tok.line, col: tok.col };
  }

  private implicitReturn(body: Stmt[]) {
    const last = body[body.length - 1];
    if (last?.type === "expr") body[body.length - 1] = { type: "return", expr: last.expr, line: last.line, col: last.col };
  }

  private ifStmt(): Stmt {
    const tok = this.advance();
    const cond = this.expression();
    const thenBody = this.block();
    let otherwise: Stmt[] | null = null;
    if (this.looksAhead("else")) {
      this.skipNl();
      this.advance();
      this.skipNl();
      otherwise = this.check("if") ? [this.ifStmt()] : this.block();
    }
    return { type: "if", cond, then: thenBody, else: otherwise, line: tok.line, col: tok.col };
  }

  private whileStmt(): Stmt {
    const tok = this.advance();
    const cond = this.expression();
    const body = this.block();
    return { type: "while", cond, body, line: tok.line, col: tok.col };
  }

  private forStmt(): Stmt {
    const tok = this.advance();
    const name = this.consume("ident", "expected a name after for");
    this.consume("in", "expected 'in'");
    const expr = this.expression();
    const body = this.block([name.lexeme]);
    return { type: "for", name: name.lexeme, expr, body, line: tok.line, col: tok.col };
  }

  private returnStmt(): Stmt {
    const tok = this.advance();
    this.requireFunction("return", tok);
    if (this.check("newline") || this.check("semi") || this.check("}") || this.check("eof")) {
      return { type: "return", expr: null, line: tok.line, col: tok.col };
    }
    return { type: "return", expr: this.expression(), line: tok.line, col: tok.col };
  }

  private guardStmt(): Stmt {
    const tok = this.advance();
    this.requireFunction("guard", tok);
    const expr = this.expression();
    let message: Expr | null = null;
    if (this.match(":")) message = this.expression();
    return { type: "guard", expr, message, line: tok.line, col: tok.col };
  }

  private sayStmt(): Stmt {
    const tok = this.advance();
    const expr = this.expression();
    return { type: "say", expr, line: tok.line, col: tok.col };
  }

  private permitStmt(): Stmt {
    const tok = this.advance();
    if (this.fnDepth !== 0 || this.nest !== 0) {
      throw new XaeError("'permit' is only allowed at the top level", tok.line, tok.col);
    }
    const name = this.consume("ident", "expected an effect name after permit");
    if (isCapPermit(name.lexeme)) {
      const amountTok = this.consume("number", `expected a positive integer after permit ${name.lexeme}`);
      const amount = amountTok.value;
      const ceiling = capCeiling(name.lexeme) ?? 0;
      if (typeof amount !== "number" || !Number.isSafeInteger(amount) || amount < 1) {
        throw new XaeError(`permit ${name.lexeme} expects a positive integer`, amountTok.line, amountTok.col);
      }
      if (amount > ceiling) {
        throw new XaeError(`permit ${name.lexeme} cannot exceed ${ceiling}`, amountTok.line, amountTok.col);
      }
      return { type: "permit", name: name.lexeme, amount, line: tok.line, col: tok.col };
    }
    if (!isEffectPermit(name.lexeme)) {
      throw new XaeError(
        `unknown permit '${name.lexeme}' — clock, entropy, files, foreign, memory, syscall, libsystem, simd, metal, device, layer, or a cap (steps, output, depth, range, dim, merges)`,
        name.line,
        name.col,
      );
    }
    return { type: "permit", name: name.lexeme, amount: null, line: tok.line, col: tok.col };
  }

  private block(bound: string[] = []): Stmt[] {
    this.consume("{", "expected '{'");
    this.nest += 1;
    this.scopes.push(new Set(bound));
    this.prebind(true);
    const stmts: Stmt[] = [];
    while (true) {
      this.skipNl();
      if (this.check("}") || this.check("eof")) break;
      stmts.push(this.statementBody());
      this.endStmt();
    }
    this.nest -= 1;
    this.scopes.pop();
    this.consume("}", "expected '}'");
    return stmts;
  }

  private prebind(stopBrace: boolean) {
    const scope = this.scopes[this.scopes.length - 1];
    let depth = 0;
    for (let i = this.i; i < this.tokens.length; i++) {
      const tok = this.tokens[i];
      if (tok.type === "{") depth++;
      else if (tok.type === "}") {
        if (depth === 0 && stopBrace) break;
        depth--;
      } else if (depth === 0 && tok.type === "let" && this.tokens[i + 1]?.type === "ident") {
        scope.add(this.tokens[i + 1].lexeme);
      }
    }
  }

  private known(name: string): boolean {
    return this.scopes.some((scope) => scope.has(name));
  }

  private bind(name: string) {
    this.scopes[this.scopes.length - 1]?.add(name);
  }

  private looksLikeFn(): boolean {
    if (this.peek().type !== "ident" || this.lookahead(1).type !== "(") return false;
    let depth = 0;
    for (let i = 1; ; i++) {
      const tok = this.lookahead(i);
      if (tok.type === "eof") return false;
      if (tok.type === "(") depth++;
      else if (tok.type === ")") {
        depth--;
        if (depth === 0) {
          let j = i + 1;
          while (this.lookahead(j).type === "newline" || this.lookahead(j).type === "semi") j++;
          return this.lookahead(j).type === "{";
        }
      }
    }
  }

  private paramList(): string[] {
    this.consume("(", "expected '('");
    const names: string[] = [];
    const seen = new Set<string>();
    if (!this.check(")")) {
      const first = this.consume("ident", "expected a parameter name");
      this.rememberParam(names, seen, first);
      while (this.match(",")) {
        if (this.check(")")) break;
        const next = this.consume("ident", "expected a parameter name");
        this.rememberParam(names, seen, next);
      }
    }
    this.consume(")", "expected ')'");
    return names;
  }

  private rememberParam(names: string[], seen: Set<string>, tok: Token) {
    if (seen.has(tok.lexeme)) {
      throw new XaeError(`duplicate parameter '${tok.lexeme}'`, tok.line, tok.col);
    }
    seen.add(tok.lexeme);
    names.push(tok.lexeme);
  }

  private anonFn(): Expr {
    const tok = this.advance();
    const params = this.paramList();
    this.fnDepth += 1;
    const body = this.block();
    this.fnDepth -= 1;
    return { type: "fn", params, body, line: tok.line, col: tok.col };
  }

  private expression(): Expr {
    return this.parseOr();
  }

  private parseOr(): Expr {
    let left = this.parseAnd();
    while (this.check("or")) {
      const op = this.advance();
      const right = this.parseAnd();
      left = { type: "binary", op: "or", left, right, line: op.line, col: op.col };
    }
    return left;
  }

  private parseAnd(): Expr {
    let left = this.parseNot();
    while (this.check("and")) {
      const op = this.advance();
      const right = this.parseNot();
      left = { type: "binary", op: "and", left, right, line: op.line, col: op.col };
    }
    return left;
  }

  private parseNot(): Expr {
    if (this.check("not")) {
      const op = this.advance();
      const expr = this.parseNot();
      return { type: "unary", op: "not", expr, line: op.line, col: op.col };
    }
    return this.parseComparison();
  }

  private parseComparison(): Expr {
    const left = this.parseAdd();
    const opType = this.peek().type;
    if (
      opType === "==" ||
      opType === "!=" ||
      opType === "<" ||
      opType === "<=" ||
      opType === ">" ||
      opType === ">=" ||
      opType === "is"
    ) {
      const op = this.advance();
      if (op.type === "is") {
        const typeName = this.typeName();
        const right: Expr = { type: "ident", name: typeName, line: op.line, col: op.col };
        return { type: "binary", op: "is", left, right, line: op.line, col: op.col };
      }
      const right = this.parseAdd();
      return {
        type: "binary",
        op: op.type as Expr extends { op: infer O } ? O : never,
        left,
        right,
        line: op.line,
        col: op.col,
      };
    }
    return left;
  }

  private parseAdd(): Expr {
    let left = this.parseMul();
    while (this.check("+") || this.check("-")) {
      const op = this.advance();
      const right = this.parseMul();
      left = {
        type: "binary",
        op: op.type === "+" ? "+" : "-",
        left,
        right,
        line: op.line,
        col: op.col,
      };
    }
    return left;
  }

  private parseMul(): Expr {
    let left = this.parseUnary();
    while (this.check("*") || this.check("/") || this.check("%")) {
      const op = this.advance();
      const right = this.parseUnary();
      const kind = op.type === "*" ? "*" : op.type === "/" ? "/" : "%";
      left = { type: "binary", op: kind, left, right, line: op.line, col: op.col };
    }
    return left;
  }

  private parseUnary(): Expr {
    if (this.check("-")) {
      const op = this.advance();
      const expr = this.parseUnary();
      return { type: "unary", op: "-", expr, line: op.line, col: op.col };
    }
    return this.parsePostfix();
  }

  private parsePostfix(): Expr {
    let expr = this.parsePrimary();
    while (true) {
      if (this.match("(")) {
        const args: Expr[] = [];
        if (!this.check(")")) {
          args.push(this.expression());
          while (this.match(",")) {
            if (this.check(")")) break;
            args.push(this.expression());
          }
        }
        this.consume(")", "expected ')'");
        expr = { type: "call", callee: expr, args, line: expr.line, col: expr.col };
        continue;
      }
      if (this.match("[")) {
        const index = this.expression();
        this.consume("]", "expected ']'");
        expr = { type: "index", target: expr, index, line: expr.line, col: expr.col };
        continue;
      }
      if (this.match(".")) {
        const name = this.consume("ident", "expected a field name");
        expr = { type: "member", target: expr, name: name.lexeme, line: expr.line, col: expr.col };
        continue;
      }
      break;
    }
    return expr;
  }

  private parsePrimary(): Expr {
    const tok = this.peek();
    if (tok.type === "number") {
      this.advance();
      return { type: "number", value: tok.value as number, line: tok.line, col: tok.col };
    }
    if (tok.type === "string") {
      this.advance();
      return { type: "string", value: tok.value as string, line: tok.line, col: tok.col };
    }
    if (tok.type === "true" || tok.type === "false") {
      this.advance();
      return { type: "bool", value: tok.type === "true", line: tok.line, col: tok.col };
    }
    if (tok.type === "null") {
      this.advance();
      return { type: "null", line: tok.line, col: tok.col };
    }
    if (tok.type === "ident") {
      this.advance();
      return { type: "ident", name: tok.lexeme, line: tok.line, col: tok.col };
    }
    if (this.match("(")) {
      const expr = this.expression();
      this.consume(")", "expected ')'");
      return expr;
    }
    if (tok.type === "[") {
      const mark = this.advance();
      const items: Expr[] = [];
      if (!this.check("]")) {
        items.push(this.expression());
        while (this.match(",")) {
          if (this.check("]")) break;
          items.push(this.expression());
        }
      }
      this.consume("]", "expected ']'");
      return { type: "list", items, line: mark.line, col: mark.col };
    }
    if (tok.type === "fn") return this.anonFn();
    if (tok.type === "seal") return this.sealExpr();
    if (tok.type === "vec") return this.vecExpr();
    throw new XaeError("expected an expression", tok.line, tok.col);
  }

  private vecExpr(): Expr {
    const tok = this.advance();
    this.consume("[", "expected '['");
    const items: Expr[] = [];
    this.skipNl();
    while (!this.check("]") && !this.check("eof")) {
      items.push(this.expression());
      this.match(",");
      this.skipNl();
    }
    this.consume("]", "expected ']'");
    return { type: "vec", items, line: tok.line, col: tok.col };
  }

  private sealExpr(): Expr {
    const tok = this.advance();
    this.consume("{", "expected '{'");
    const fields: { name: string; expr: Expr }[] = [];
    const seen = new Set<string>();
    this.skipNl();
    while (!this.check("}") && !this.check("eof")) {
      const name = this.consume("ident", "expected a field name");
      if (seen.has(name.lexeme)) {
        throw new XaeError(`duplicate field '${name.lexeme}'`, name.line, name.col);
      }
      seen.add(name.lexeme);
      this.consume(":", "expected ':'");
      fields.push({ name: name.lexeme, expr: this.expression() });
      this.match(",");
      this.skipNl();
    }
    this.consume("}", "expected '}'");
    return { type: "seal", fields, line: tok.line, col: tok.col };
  }

  private typeName(): string {
    const tok = this.peek();
    const name =
      tok.type === "ident" ||
      tok.type === "fn" ||
      tok.type === "null" ||
      tok.type === "seal" ||
      tok.type === "vec"
        ? tok.lexeme
        : "";
    if (!TYPES.has(name)) {
      throw new XaeError(
        name ? `unknown type '${name}'` : "expected a type name",
        tok.line,
        tok.col,
      );
    }
    this.advance();
    return name;
  }

  private requireFunction(word: string, tok: Token) {
    if (this.fnDepth === 0) {
      throw new XaeError(`'${word}' is only allowed inside a function`, tok.line, tok.col);
    }
  }

  private endStmt() {
    if (this.check("newline") || this.check("semi")) {
      while (this.check("newline") || this.check("semi")) this.advance();
      return;
    }
    if (this.check("}") || this.check("eof")) return;
    const tok = this.peek();
    throw new XaeError("expected a new line after the statement", tok.line, tok.col);
  }

  private skipNl() {
    while (this.check("newline") || this.check("semi")) this.advance();
  }

  private looksAhead(type: TokenType): boolean {
    let j = this.i;
    while (this.tokens[j]?.type === "newline" || this.tokens[j]?.type === "semi") j += 1;
    return this.tokens[j]?.type === type;
  }

  private peek(): Token {
    return this.tokens[this.i] ?? this.tokens[this.tokens.length - 1];
  }

  private lookahead(offset: number): Token {
    return this.tokens[this.i + offset] ?? this.tokens[this.tokens.length - 1];
  }

  private check(type: TokenType): boolean {
    return this.peek().type === type;
  }

  private match(type: TokenType): boolean {
    if (!this.check(type)) return false;
    this.i += 1;
    return true;
  }

  private advance(): Token {
    const tok = this.peek();
    if (tok.type !== "eof") this.i += 1;
    return tok;
  }

  private consume(type: TokenType, message: string): Token {
    if (this.check(type)) return this.advance();
    const tok = this.peek();
    throw new XaeError(message, tok.line, tok.col);
  }
}
