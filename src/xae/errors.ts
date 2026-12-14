export class XaeError extends Error {
  readonly line: number;
  readonly col: number;

  constructor(message: string, line: number, col: number) {
    super(message);
    this.name = "XaeError";
    this.line = line;
    this.col = col;
  }
}
