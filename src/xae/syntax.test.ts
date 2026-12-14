import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { decodeAir, encodeAir } from "./air.ts";
import { format } from "./format.ts";
import { reference } from "./hw/machine.ts";
import { executeJs } from "./jsrun.ts";
import { parse } from "./parser.ts";

const oldSum = "fn sum(n) {\n  let s = 0\n  let i = 0\n  while i < n {\n    s = s + i\n    i = i + 1\n  }\n  return s\n}\nsay sum(10)\n";

describe("canonical syntax", () => {
  it("keeps the old form and the compact form on the same result", () => {
    const compact = format(oldSum, "compact");
    assert.match(compact, /^sum\(n\)/m);
    assert.doesNotMatch(compact, /\bfn /);
    assert.doesNotMatch(compact, /\blet /);
    assert.doesNotMatch(compact, /\breturn /);
    const human = format(compact, "human");
    assert.match(human, /fn sum\(n\)/);
    assert.match(human, /let s = 0/);
    assert.match(human, /return s/);
    assert.deepEqual(reference(oldSum), reference(compact));
    assert.deepEqual(reference(oldSum), { lines: ["45"] });
    const bound = executeJs("x = 1\nsay x\n", []);
    assert.equal(bound.ok, true);
    assert.deepEqual(bound.lines, ["1"]);
  });

  it("round-trips the versioned interchange bytes", () => {
    const tree = parse(format(oldSum, "compact"));
    const back = decodeAir(encodeAir(tree));
    const strip = (value: unknown): unknown => {
      if (Array.isArray(value)) return value.map(strip);
      if (value && typeof value === "object") {
        return Object.fromEntries(Object.entries(value).filter(([key]) => key !== "line" && key !== "col").map(([key, item]) => [key, strip(item)]));
      }
      return value;
    };
    assert.deepEqual(strip(back), strip(tree));
    assert.throws(() => decodeAir(Uint8Array.from([1, 2, 3, 4, 2, 0])), /not an Xae interchange file/);
  });
});
