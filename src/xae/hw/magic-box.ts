import { readFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import type { Insn, Proposal } from "./box.ts";

type Row = { tag: "insns"; insns: Insn[] } | { tag: "result"; value: string } | { tag: "arm"; take: 0 | 1 };

let table: Map<string, Row> | null = null;

function load(): Map<string, Row> {
  if (table) return table;
  table = new Map();
  try {
    const file = join(dirname(fileURLToPath(import.meta.url)), "magic-box.seal.json");
    const body = JSON.parse(readFileSync(file, "utf8")) as { r?: [string, Row][] };
    for (const [key, row] of body.r ?? []) table.set(key, row);
  } catch {
    table = new Map();
  }
  return table;
}

function revive(row: Row): Proposal | null {
  if (row.tag === "arm") return row;
  if (row.tag === "result") return { tag: "result", value: BigInt(row.value) };
  if (row.tag !== "insns" || !Array.isArray(row.insns)) return null;
  const insns = row.insns.map((insn) => {
    if ("value" in insn && typeof insn.value === "string") return { ...insn, value: BigInt(insn.value) };
    return insn;
  });
  return { tag: "insns", insns };
}

export function predict(kind: "expr" | "arm" | "result", key: string): Proposal | null {
  const row = load().get(`${kind}:${key}`);
  if (!row) return null;
  return revive(row);
}
