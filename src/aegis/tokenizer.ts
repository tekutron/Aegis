export type Vocab = {
  kind: "vocab";
  tokens: string[];
  rules: [string, string][];
  index: Map<string, number>;
};

const MERGE_CAP = 64;

export function isVocab(value: unknown): value is Vocab {
  return typeof value === "object" && value !== null && (value as { kind?: string }).kind === "vocab";
}

export function trainVocab(text: string, merges: number): Vocab {
  if (text.length === 0) throw new Error("trainVocab() expects text");
  const count = Math.max(0, Math.min(MERGE_CAP, Math.floor(merges)));
  let symbols = [...text];
  const rules: [string, string][] = [];
  for (let m = 0; m < count; m++) {
    const pairs = new Map<string, number>();
    for (let i = 0; i < symbols.length - 1; i++) {
      const key = `${symbols[i]}\0${symbols[i + 1]}`;
      pairs.set(key, (pairs.get(key) ?? 0) + 1);
    }
    let best = "";
    let bestN = 1;
    for (const [key, n] of pairs) {
      if (n > bestN) {
        best = key;
        bestN = n;
      }
    }
    if (!best) break;
    const [left, right] = best.split("\0");
    rules.push([left, right]);
    const next: string[] = [];
    for (let i = 0; i < symbols.length; i++) {
      if (i < symbols.length - 1 && symbols[i] === left && symbols[i + 1] === right) {
        next.push(left + right);
        i += 1;
      } else {
        next.push(symbols[i]);
      }
    }
    symbols = next;
  }
  const tokens: string[] = [];
  const index = new Map<string, number>();
  const add = (token: string) => {
    if (index.has(token)) return;
    index.set(token, tokens.length);
    tokens.push(token);
  };
  for (const ch of text) add(ch);
  for (const [left, right] of rules) add(left + right);
  return { kind: "vocab", tokens, rules, index };
}

export function encode(vocab: Vocab, text: string): number[] {
  let symbols = [...text];
  for (const [left, right] of vocab.rules) {
    const next: string[] = [];
    for (let i = 0; i < symbols.length; i++) {
      if (i < symbols.length - 1 && symbols[i] === left && symbols[i + 1] === right) {
        next.push(left + right);
        i += 1;
      } else {
        next.push(symbols[i]);
      }
    }
    symbols = next;
  }
  return symbols.map((token) => {
    const id = vocab.index.get(token);
    if (id === undefined) throw new Error(`unknown symbol '${token}'`);
    return id;
  });
}

export function decode(vocab: Vocab, ids: number[]): string {
  let text = "";
  for (const id of ids) {
    const token = vocab.tokens[id];
    if (token === undefined) throw new Error("token id out of range");
    text += token;
  }
  return text;
}
