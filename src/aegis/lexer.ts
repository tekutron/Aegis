import { AegisError } from "./errors.ts";

export type TokenType =
  | "ident"
  | "number"
  | "string"
  | "comment"
  | "let"
  | "fn"
  | "if"
  | "else"
  | "while"
  | "for"
  | "in"
  | "return"
  | "guard"
  | "say"
  | "permit"
  | "seal"
  | "vec"
  | "true"
  | "false"
  | "null"
  | "and"
  | "or"
  | "not"
  | "is"
  | "("
  | ")"
  | "{"
  | "}"
  | "["
  | "]"
  | "."
  | ","
  | ":"
  | "="
  | "=="
  | "!="
  | "<"
  | "<="
  | ">"
  | ">="
  | "+"
  | "-"
  | "*"
  | "/"
  | "%"
  | "semi"
  | "newline"
  | "eof";

export interface Token {
  type: TokenType;
  lexeme: string;
  value?: string | number;
  line: number;
  col: number;
  start: number;
  end: number;
}

const KEYWORDS: Record<string, TokenType> = {
  let: "let",
  fn: "fn",
  if: "if",
  else: "else",
  while: "while",
  for: "for",
  in: "in",
  return: "return",
  guard: "guard",
  say: "say",
  permit: "permit",
  seal: "seal",
  vec: "vec",
  true: "true",
  false: "false",
  null: "null",
  and: "and",
  or: "or",
  not: "not",
  is: "is",
};

export interface LexOptions {
  comments?: boolean;
}

export function lex(source: string, options: LexOptions = {}): Token[] {
  const tokens: Token[] = [];
  let i = 0;
  let line = 1;
  let col = 1;
  let depth = 0;

  const peek = (offset = 0) => source[i + offset] ?? "";

  const advance = () => {
    const ch = source[i++] ?? "";
    if (ch === "\n") {
      line += 1;
      col = 1;
    } else {
      col += 1;
    }
    return ch;
  };

  const emit = (
    type: TokenType,
    start: number,
    startLine: number,
    startCol: number,
    value?: string | number,
  ) => {
    tokens.push({
      type,
      lexeme: source.slice(start, i),
      value,
      line: startLine,
      col: startCol,
      start,
      end: i,
    });
  };

  while (i < source.length) {
    const ch = peek();
    const start = i;
    const startLine = line;
    const startCol = col;

    if (ch === " " || ch === "\t" || ch === "\r") {
      advance();
      continue;
    }

    if (ch === "#") {
      while (i < source.length && peek() !== "\n") advance();
      if (options.comments) emit("comment", start, startLine, startCol);
      continue;
    }

    if (ch === "/" && peek(1) === "/") {
      while (i < source.length && peek() !== "\n") advance();
      if (options.comments) emit("comment", start, startLine, startCol);
      continue;
    }

    if (ch === "\n") {
      advance();
      if (depth === 0) emit("newline", start, startLine, startCol);
      continue;
    }

    if (ch === '"') {
      advance();
      let value = "";
      let closed = false;
      while (i < source.length) {
        const c = peek();
        if (c === "\n") break;
        if (c === '"') {
          advance();
          closed = true;
          break;
        }
        if (c === "\\") {
          advance();
          const n = peek();
          if (n === "n") value += "\n";
          else if (n === "t") value += "\t";
          else if (n === "\\") value += "\\";
          else if (n === '"') value += '"';
          else {
            throw new AegisError(`unknown escape '\\${n || ""}'`, line, col);
          }
          advance();
          continue;
        }
        value += advance();
      }
      if (!closed) throw new AegisError("unterminated string", startLine, startCol);
      emit("string", start, startLine, startCol, value);
      continue;
    }

    if (ch >= "0" && ch <= "9") {
      while (peek() >= "0" && peek() <= "9") advance();
      if (peek() === "." && peek(1) >= "0" && peek(1) <= "9") {
        advance();
        while (peek() >= "0" && peek() <= "9") advance();
      }
      const raw = source.slice(start, i);
      emit("number", start, startLine, startCol, Number(raw));
      continue;
    }

    if ((ch >= "a" && ch <= "z") || (ch >= "A" && ch <= "Z") || ch === "_") {
      while (
        (peek() >= "a" && peek() <= "z") ||
        (peek() >= "A" && peek() <= "Z") ||
        (peek() >= "0" && peek() <= "9") ||
        peek() === "_"
      ) {
        advance();
      }
      const word = source.slice(start, i);
      emit(KEYWORDS[word] ?? "ident", start, startLine, startCol);
      continue;
    }

    const two = ch + peek(1);
    if (two === "==" || two === "!=" || two === "<=" || two === ">=") {
      advance();
      advance();
      emit(two as TokenType, start, startLine, startCol);
      continue;
    }

    const singles: Record<string, TokenType> = {
      "(": "(",
      ")": ")",
      "{": "{",
      "}": "}",
      "[": "[",
      "]": "]",
      ".": ".",
      ",": ",",
      ":": ":",
      "=": "=",
      "<": "<",
      ">": ">",
      "+": "+",
      "-": "-",
      "*": "*",
      "/": "/",
      "%": "%",
      ";": "semi",
    };

    if (ch in singles) {
      advance();
      if (ch === "(" || ch === "[") depth += 1;
      if (ch === ")" || ch === "]") depth = Math.max(0, depth - 1);
      emit(singles[ch], start, startLine, startCol);
      continue;
    }

    throw new AegisError(`unexpected character '${ch}'`, startLine, startCol);
  }

  tokens.push({
    type: "eof",
    lexeme: "",
    line,
    col,
    start: i,
    end: i,
  });
  return tokens;
}
