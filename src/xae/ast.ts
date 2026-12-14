export type BinOp =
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
  | "and"
  | "or"
  | "is";

export type Expr =
  | { type: "number"; value: number; line: number; col: number }
  | { type: "string"; value: string; line: number; col: number }
  | { type: "bool"; value: boolean; line: number; col: number }
  | { type: "null"; line: number; col: number }
  | { type: "ident"; name: string; line: number; col: number }
  | { type: "list"; items: Expr[]; line: number; col: number }
  | { type: "vec"; items: Expr[]; line: number; col: number }
  | { type: "seal"; fields: { name: string; expr: Expr }[]; line: number; col: number }
  | { type: "unary"; op: "-" | "not"; expr: Expr; line: number; col: number }
  | { type: "binary"; op: BinOp; left: Expr; right: Expr; line: number; col: number }
  | { type: "call"; callee: Expr; args: Expr[]; line: number; col: number }
  | { type: "index"; target: Expr; index: Expr; line: number; col: number }
  | { type: "member"; target: Expr; name: string; line: number; col: number }
  | { type: "fn"; params: string[]; body: Stmt[]; line: number; col: number };

export type Stmt =
  | { type: "let"; name: string; expr: Expr; line: number; col: number }
  | { type: "assign"; name: string; expr: Expr; line: number; col: number }
  | {
      type: "indexAssign";
      target: Expr;
      index: Expr;
      expr: Expr;
      line: number;
      col: number;
    }
  | {
      type: "fieldAssign";
      target: Expr;
      name: string;
      expr: Expr;
      line: number;
      col: number;
    }
  | { type: "expr"; expr: Expr; line: number; col: number }
  | { type: "say"; expr: Expr; line: number; col: number }
  | { type: "return"; expr: Expr | null; line: number; col: number }
  | { type: "guard"; expr: Expr; message: Expr | null; line: number; col: number }
  | { type: "if"; cond: Expr; then: Stmt[]; else: Stmt[] | null; line: number; col: number }
  | { type: "while"; cond: Expr; body: Stmt[]; line: number; col: number }
  | { type: "for"; name: string; expr: Expr; body: Stmt[]; line: number; col: number }
  | { type: "fn"; name: string; params: string[]; body: Stmt[]; line: number; col: number }
  | { type: "extern"; name: string; params: string[]; line: number; col: number }
  | { type: "block"; body: Stmt[]; line: number; col: number }
  | { type: "permit"; name: string; amount: number | null; line: number; col: number };
