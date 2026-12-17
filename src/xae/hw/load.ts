import { readFileSync } from "node:fs";

export type Dtype = "f16" | "q8" | "q4";
export type MapStrategy = "full" | "partial" | "stream";
export type Backend = "metal" | "cpu";

export type LoadChoice = {
  ok: true;
  dtype: Dtype;
  strategy: MapStrategy;
  backend: Backend;
  weightBytes: bigint;
  budgetBytes: bigint;
};

export type LoadRefusal = { ok: false; reason: string };

const QUALITY: Dtype[] = ["f16", "q8", "q4"];

/** Weight bytes for a parameter count. f16 is 2 bytes. Q8 is 34/32. Q4 is 18/32. */
export function weightBytes(params: bigint, dtype: Dtype): bigint {
  if (dtype === "f16") return params * 2n;
  if (dtype === "q8") return (params * 34n) / 32n;
  return (params * 18n) / 32n;
}

/**
 * Pick a dtype and an mmap strategy so the weights fit.
 * Half of RAM is the full-map budget. A model that fits in RAM but not in
 * that budget is partial. Anything larger is streamed, and Q4 is the last resort.
 * Pass dtype or strategy to override. An override that does not fit is refused.
 */
export function chooseLoad(input: {
  ramBytes: bigint;
  params: bigint;
  metal: boolean;
  dtype?: Dtype;
  strategy?: MapStrategy;
}): LoadChoice | LoadRefusal {
  if (input.ramBytes <= 0n || input.params <= 0n) return { ok: false, reason: "could not read host memory" };
  const budget = input.ramBytes / 2n;
  const backend: Backend = input.metal ? "metal" : "cpu";
  const size = (dtype: Dtype) => weightBytes(input.params, dtype);
  let dtype: Dtype = "q4";
  let strategy: MapStrategy = "stream";
  const inBudget = QUALITY.find((item) => size(item) <= budget);
  const inRam = QUALITY.find((item) => size(item) <= input.ramBytes);
  if (inBudget) {
    dtype = inBudget;
    strategy = "full";
  } else if (inRam) {
    dtype = inRam;
    strategy = "partial";
  }
  if (input.dtype || input.strategy) {
    const want = input.dtype ?? dtype;
    const how = input.strategy ?? strategy;
    const bytes = size(want);
    if (how === "full" && bytes > budget) return { ok: false, reason: `${want} does not fit` };
    if (how === "partial" && bytes > input.ramBytes) return { ok: false, reason: `${want} does not fit` };
    if (how === "stream" && bytes > input.ramBytes * 4n) return { ok: false, reason: `${want} does not fit` };
    return { ok: true, dtype: want, strategy: how, backend, weightBytes: bytes, budgetBytes: budget };
  }
  return { ok: true, dtype, strategy, backend, weightBytes: size(dtype), budgetBytes: budget };
}

/** Physical RAM, in bytes, from the host. This process reads Linux meminfo. */
export function hostRamBytes(): bigint {
  try {
    const text = readFileSync("/proc/meminfo", "utf8");
    const line = text.split("\n").find((row) => row.startsWith("MemTotal:"));
    const kb = BigInt((line ?? "").replace(/[^\d]/g, "") || "0");
    if (kb <= 0n) throw new Error("could not read host memory");
    return kb * 1024n;
  } catch {
    throw new Error("could not read host memory");
  }
}
