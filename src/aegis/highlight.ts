import { AegisError } from "./errors.ts";
import { lex, type Token } from "./lexer.ts";

export interface Span {
  text: string;
  kind: "plain" | "keyword" | "ident" | "number" | "string" | "comment" | "op";
}

const KEYWORDS = new Set([
  "let",
  "fn",
  "if",
  "else",
  "while",
  "for",
  "in",
  "return",
  "guard",
  "say",
  "permit",
  "seal",
  "vec",
  "true",
  "false",
  "null",
  "and",
  "or",
  "not",
  "is",
]);

function kindOf(token: Token): Span["kind"] {
  if (token.type === "comment") return "comment";
  if (token.type === "ident") return "ident";
  if (token.type === "number") return "number";
  if (token.type === "string") return "string";
  if (KEYWORDS.has(token.type)) return "keyword";
  if (token.type === "newline" || token.type === "eof") return "plain";
  return "op";
}

export function highlight(source: string): Span[] {
  let tokens: Token[];
  try {
    tokens = lex(source, { comments: true });
  } catch (err) {
    if (err instanceof AegisError && err.line > 0) {
      try {
        const cut = source.split("\n").slice(0, err.line - 1).join("\n");
        const head = cut ? highlight(cut) : [];
        const rest = source.slice(cut.length);
        return [...head, { text: rest, kind: "plain" }];
      } catch {
        return [{ text: source, kind: "plain" }];
      }
    }
    return [{ text: source, kind: "plain" }];
  }

  const spans: Span[] = [];
  let cursor = 0;
  for (const token of tokens) {
    if (token.type === "eof") break;
    if (token.start > cursor) {
      spans.push({ text: source.slice(cursor, token.start), kind: "plain" });
    }
    spans.push({ text: source.slice(token.start, token.end), kind: kindOf(token) });
    cursor = token.end;
  }
  if (cursor < source.length) spans.push({ text: source.slice(cursor), kind: "plain" });
  return spans;
}
