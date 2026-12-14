import { readFileSync, readdirSync, writeFileSync } from "node:fs";
import { join } from "node:path";
import { performance } from "node:perf_hooks";
import { format } from "../src/xae/format.ts";
import { parse } from "../src/xae/parser.ts";
import { compileMachine } from "../src/xae/hw/machine.ts";

function walk(dir) {
  return readdirSync(dir, { withFileTypes: true }).flatMap((ent) => {
    const path = join(dir, ent.name);
    return ent.isDirectory() ? walk(path) : ent.name.endsWith(".xae") ? [path] : [];
  });
}

const files = walk("examples").map((path) => {
  const raw = readFileSync(path, "utf8");
  const body = raw.split("\n").filter((line) => !line.startsWith("#")).join("\n");
  return { path, compact: format(body, "compact"), human: format(body, "human") };
});

function time(label, fn) {
  const n = 200;
  const start = performance.now();
  for (let i = 0; i < n; i++) fn();
  console.log(`${label} ${((performance.now() - start) / n).toFixed(3)} ms`);
}

time("parse human", () => { for (const file of files) parse(file.human); });
time("parse compact", () => { for (const file of files) parse(file.compact); });
time("compile human", () => { for (const file of files) compileMachine(file.human, { box: false }); });
time("compile compact", () => { for (const file of files) compileMachine(file.compact, { box: false }); });
writeFileSync("/tmp/xae-forms.json", JSON.stringify(files.map((file) => ({ file: file.path, compact: file.compact, human: file.human }))));
