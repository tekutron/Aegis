import { coreStep } from "./core.ts";
import { allocDurableF64 } from "./machine.ts";
import type { Vocab } from "./tokenizer.ts";

export type Profile = {
  kind: "profile";
  vocab: number;
  dim: number;
  embed: Float64Array;
  out: Float64Array;
  seen: number;
  loss: number;
};

export function isProfile(value: unknown): value is Profile {
  return typeof value === "object" && value !== null && (value as { kind?: string }).kind === "profile";
}

const WEIGHTS = 8_388_608;

export function initModel(vocab: number, dim: number, dimCap = 256): Profile {
  if (!Number.isInteger(vocab) || vocab < 2) throw new Error("initModel() vocab must be at least 2");
  if (!Number.isInteger(dim) || dim < 1 || dim > dimCap) {
    throw new Error(`initModel() dim must be 1 to ${dimCap}`);
  }
  const n = vocab * dim;
  if (!Number.isSafeInteger(n) || n > WEIGHTS) throw new Error("initModel() is over the weight cap");
  const embed = allocDurableF64(n) ?? new Float64Array(n);
  const out = allocDurableF64(n) ?? new Float64Array(n);
  for (let i = 0; i < embed.length; i++) embed[i] = ((i * 17) % 100 - 50) / 500;
  for (let i = 0; i < out.length; i++) out[i] = ((i * 13) % 100 - 50) / 500;
  return { kind: "profile", vocab, dim, embed, out, seen: 0, loss: 0 };
}

export function modelFrom(value: number | Vocab, dim: number, dimCap = 256): Profile {
  const vocab = typeof value === "number" ? value : value.tokens.length;
  return initModel(vocab, dim, dimCap);
}

/** One pass of next-token training. Returns the mean loss. Weights update in place. */
export function step(model: Profile, ids: number[], lr = 0.2): number {
  const V = model.vocab;
  const D = model.dim;
  if (ids.length < 2) throw new Error("step() needs at least 2 tokens");
  if (!(lr > 0)) throw new Error("step() learning rate must be positive");
  for (let t = 0; t < ids.length; t++) {
    const id = ids[t];
    if (!Number.isInteger(id) || id < 0 || id >= V) throw new Error("step() token out of range");
  }
  const loss = coreStep(model.embed, model.out, ids, V, D, lr);
  model.seen += 1;
  model.loss = loss;
  return model.loss;
}
