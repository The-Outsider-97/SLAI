import { describe, it } from "node:test";
import assert from "node:assert/strict";
import { picturesOrTimeout, STAGE, worldProgress } from "../src/client/startup.js";

describe("start-up screen progress", () => {
  it("fills the bar monotonically from the world stage to the loaded stage", () => {
    const steps = [0, 1, 2, 3, 4].map((done) => worldProgress(done, 4));
    assert.equal(steps[0], STAGE.world);
    assert.equal(steps[4], STAGE.loaded);
    for (let i = 1; i < steps.length; i++) assert.ok((steps[i] as number) > (steps[i - 1] as number));
    const order = [STAGE.agent, STAGE.world, STAGE.loaded, STAGE.atlas, STAGE.pictures, STAGE.done];
    assert.deepEqual([...order].sort((a, b) => a - b), order);
  });

  it("never leaves the bar's range, whatever it is told", () => {
    assert.equal(worldProgress(9, 4), STAGE.loaded);
    assert.equal(worldProgress(-1, 4), STAGE.world);
    assert.equal(worldProgress(1, 0), STAGE.world);
  });

  it("waits for the pictures, but only up to the limit", async () => {
    assert.equal(await picturesOrTimeout(Promise.resolve(), 1000), true);
    assert.equal(await picturesOrTimeout(new Promise<void>(() => undefined), 20), false);
  });
});
