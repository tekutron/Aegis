import { readFileSync, mkdirSync, writeFileSync } from "node:fs";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";
import { compileMachine } from "../src/aegis/hw/machine.ts";

const root = dirname(fileURLToPath(import.meta.url));
const out = join(root, "out");
mkdirSync(out, { recursive: true });
for (const name of ["sum", "primes", "fib"]) {
  const source = readFileSync(join(root, `${name}.xae`), "utf8");
  const compiled = compileMachine(source);
  if (!compiled.ok) {
    console.error(name, compiled.reason);
    process.exit(1);
  }
  writeFileSync(join(out, `${name}.s`), compiled.asm);
  const commits = compiled.trace.filter((row) => row.path === "committed").length;
  const rolled = compiled.trace.filter((row) => row.path === "rolled-back").length;
  console.log(`${name}: commits ${commits}, rollbacks ${rolled}`);
}
