import { readFileSync } from "node:fs";
import { test } from "node:test";
import assert from "node:assert/strict";

import { predictClass, predictProba, validateMeasurements } from "../lib/inference.js";

const inference = JSON.parse(
  readFileSync(new URL("../data/task01_inference.json", import.meta.url), "utf8"),
);

const params = {
  mean: inference.scaler_mean,
  scale: inference.scaler_scale,
  coef: inference.coef,
  intercept: inference.intercept,
};

test("the parity file contains real Python-generated cases", () => {
  assert.ok(inference.parity_cases.length >= 20);
  assert.equal(inference.features.length, 4);
  assert.equal(inference.classes.length, 3);
});

test("browser inference reproduces every Python prediction (label parity)", () => {
  for (const [i, c] of inference.parity_cases.entries()) {
    assert.equal(predictClass(c.input, params), c.expected_label,
      `label mismatch on parity case ${i}: input ${c.input}`);
  }
});

test("browser inference reproduces every Python probability vector", () => {
  const tolerance = 1e-9;
  for (const [i, c] of inference.parity_cases.entries()) {
    const got = predictProba(c.input, params);
    got.forEach((p, k) => {
      const expected = c.expected_proba[k];
      assert.ok(Math.abs(p - expected) <= tolerance,
        `case ${i} class ${k}: got ${p}, expected ${expected}`);
    });
  }
});

test("probabilities are a valid distribution", () => {
  const proba = predictProba([5.1, 3.5, 1.4, 0.2], params);
  assert.equal(proba.length, 3);
  assert.ok(proba.every((p) => p >= 0 && p <= 1));
  assert.ok(Math.abs(proba.reduce((a, b) => a + b, 0) - 1) < 1e-12);
});

test("the wrong number of features is rejected", () => {
  assert.throws(() => predictProba([1, 2, 3], params), /expected 4 features/);
});

test("validation mirrors the Python helper's rules", () => {
  assert.deepEqual(validateMeasurements([5.1, 3.5, 1.4, 0.2]), []);
  assert.equal(validateMeasurements([5.1, 3.5, 1.4]).length, 1);
  assert.ok(validateMeasurements([5.1, 3.5, 1.4, -0.2]).length > 0);
  assert.ok(validateMeasurements([5.1, 3.5, NaN, 0.2]).length > 0);
});
