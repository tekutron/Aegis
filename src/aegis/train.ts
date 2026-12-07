import { port } from "./machine.ts";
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

export function initModel(vocab: number, dim: number): Profile {
  if (!Number.isInteger(vocab) || vocab < 2) throw new Error("initModel() vocab must be at least 2");
  if (!Number.isInteger(dim) || dim < 1 || dim > 64) throw new Error("initModel() dim must be 1 to 64");
  const embed = new Float64Array(vocab * dim);
  const out = new Float64Array(dim * vocab);
  for (let i = 0; i < embed.length; i++) embed[i] = ((i * 17) % 100 - 50) / 500;
  for (let i = 0; i < out.length; i++) out[i] = ((i * 13) % 100 - 50) / 500;
  return { kind: "profile", vocab, dim, embed, out, seen: 0, loss: 0 };
}

export function modelFrom(value: number | Vocab, dim: number): Profile {
  const vocab = typeof value === "number" ? value : value.tokens.length;
  return initModel(vocab, dim);
}

/** One pass of next-token training. Returns the mean loss. Weights update in place. */
export function step(model: Profile, ids: number[], lr = 0.2): number {
  const V = model.vocab;
  const D = model.dim;
  if (ids.length < 2) throw new Error("step() needs at least 2 tokens");
  if (!(lr > 0)) throw new Error("step() learning rate must be positive");
  const gEmbed = new Float64Array(model.embed.length);
  const gOut = new Float64Array(model.out.length);
  let loss = 0;
  const rows: Float64Array[] = [];
  for (let d = 0; d < D; d++) rows.push(model.out.subarray(d * V, (d + 1) * V));
  for (let t = 0; t < ids.length - 1; t++) {
    const id = ids[t];
    const target = ids[t + 1];
    if (!Number.isInteger(id) || !Number.isInteger(target) || id < 0 || target < 0 || id >= V || target >= V) {
      throw new Error("step() token out of range");
    }
    const h = model.embed.subarray(id * D, (id + 1) * D);
    const logits = port().gemm([h], rows)[0];
    let max = logits[0];
    for (let v = 1; v < V; v++) if (logits[v] > max) max = logits[v];
    const prob = new Float64Array(V);
    let sum = 0;
    for (let v = 0; v < V; v++) {
      prob[v] = Math.exp(logits[v] - max);
      sum += prob[v];
    }
    for (let v = 0; v < V; v++) prob[v] /= sum;
    loss += -Math.log(Math.max(prob[target], 1e-12));
    const dh = new Float64Array(D);
    for (let v = 0; v < V; v++) {
      const grad = prob[v] - (v === target ? 1 : 0);
      for (let d = 0; d < D; d++) {
        gOut[d * V + v] += h[d] * grad;
        dh[d] += model.out[d * V + v] * grad;
      }
    }
    for (let d = 0; d < D; d++) gEmbed[id * D + d] += dh[d];
  }
  const n = ids.length - 1;
  const scale = lr / n;
  for (let i = 0; i < model.embed.length; i++) model.embed[i] -= scale * gEmbed[i];
  for (let i = 0; i < model.out.length; i++) model.out[i] -= scale * gOut[i];
  model.seen += 1;
  model.loss = loss / n;
  return model.loss;
}
