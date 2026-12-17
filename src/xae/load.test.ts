import assert from "node:assert/strict";
import { describe, it } from "node:test";
import { chooseLoad, weightBytes, type Dtype, type MapStrategy } from "./hw/load.ts";
import { layerCount, layerInfo } from "./layers.ts";

const GiB = 1024n * 1024n * 1024n;
const params = (24n * GiB) / 2n;

const expect: Record<number, { dtype: Dtype; strategy: MapStrategy }> = {
  8: { dtype: "q4", strategy: "partial" },
  16: { dtype: "q4", strategy: "full" },
  24: { dtype: "q4", strategy: "full" },
  32: { dtype: "q8", strategy: "full" },
  64: { dtype: "f16", strategy: "full" },
  128: { dtype: "f16", strategy: "full" },
};

describe("model load", () => {
  it("picks a dtype and a map strategy for each simulated RAM size", () => {
    for (const gb of [8, 16, 24, 32, 64, 128]) {
      const choice = chooseLoad({ ramBytes: BigInt(gb) * GiB, params, metal: false });
      assert.equal(choice.ok, true, String(gb));
      if (!choice.ok) continue;
      assert.equal(choice.dtype, expect[gb].dtype, String(gb));
      assert.equal(choice.strategy, expect[gb].strategy, String(gb));
      assert.equal(choice.backend, "cpu");
      assert.equal(choice.weightBytes, weightBytes(params, choice.dtype));
    }
    const mac = chooseLoad({ ramBytes: 64n * GiB, params, metal: true });
    assert.equal(mac.ok && mac.backend, "metal");
  });

  it("lets the caller override a choice and refuses one that does not fit", () => {
    const fit = chooseLoad({ ramBytes: 128n * GiB, params, metal: true, dtype: "q4", strategy: "full" });
    assert.equal(fit.ok, true);
    if (fit.ok) {
      assert.equal(fit.dtype, "q4");
      assert.equal(fit.strategy, "full");
      assert.equal(fit.backend, "metal");
    }
    const refuse = chooseLoad({ ramBytes: 8n * GiB, params, metal: false, dtype: "f16", strategy: "full" });
    assert.equal(refuse.ok, false);
    if (!refuse.ok) assert.match(refuse.reason, /does not fit/);
  });

  it("names layers 0 through 6", () => {
    assert.equal(layerCount(), 7);
    for (let n = 0; n <= 6; n++) assert.equal(layerInfo(n)?.layer, n);
    assert.equal(layerInfo(7), null);
  });
});
