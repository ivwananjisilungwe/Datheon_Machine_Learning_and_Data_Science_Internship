/**
 * Live browser-side inference for the Task 01 Iris classifier.
 *
 * This is the *exact* arithmetic of the trained scikit-learn pipeline:
 * StandardScaler -> multinomial LogisticRegression (softmax).
 *
 * The parameters in ../data/task01_inference.json were extracted from the
 * fitted Python model, and the parity cases in the same file were produced by
 * `model.predict` / `model.predict_proba`. `tests/inference.test.mjs` asserts
 * that this implementation reproduces those Python outputs, so the claim
 * "live inference" is verified, not assumed.
 */

/** @typedef {{mean:number[], scale:number[], coef:number[][], intercept:number[]}} LogRegParams */

/**
 * @param {number[]} features four measurements in cm
 * @param {LogRegParams} params
 * @returns {number[]} class probabilities
 */
export function predictProba(features, params) {
  if (features.length !== params.mean.length) {
    throw new Error(`expected ${params.mean.length} features, got ${features.length}`);
  }
  // 1. StandardScaler: z = (x - mean) / scale
  const z = features.map((x, i) => (x - params.mean[i]) / params.scale[i]);
  // 2. Linear scores: s_k = w_k . z + b_k
  const scores = params.coef.map((w, k) =>
    w.reduce((sum, wi, i) => sum + wi * z[i], 0) + params.intercept[k],
  );
  // 3. Softmax
  const max = Math.max(...scores);
  const exps = scores.map((s) => Math.exp(s - max));
  const total = exps.reduce((a, b) => a + b, 0);
  return exps.map((e) => e / total);
}

/**
 * @param {number[]} features
 * @param {LogRegParams} params
 * @returns {number} index of the most probable class
 */
export function predictClass(features, params) {
  const proba = predictProba(features, params);
  return proba.indexOf(Math.max(...proba));
}

/**
 * Validate a user-provided observation, mirroring the Python helper.
 * @param {unknown[]} values
 * @returns {string[]} problems, empty when the input is usable
 */
export function validateMeasurements(values) {
  const problems = [];
  if (values.length !== 4) {
    problems.push("four measurements are required");
    return problems;
  }
  values.forEach((value, i) => {
    if (typeof value !== "number" || !Number.isFinite(value)) {
      problems.push(`measurement ${i + 1} must be a finite number`);
    } else if (value <= 0) {
      problems.push(`measurement ${i + 1} must be positive`);
    }
  });
  return problems;
}
