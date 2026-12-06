export class AegisError extends Error {
  readonly line: number;
  readonly col: number;

  constructor(message: string, line: number, col: number) {
    super(message);
    this.name = "AegisError";
    this.line = line;
    this.col = col;
  }
}
