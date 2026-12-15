"use client";

import { useMemo, useState } from "react";

import inference from "@/data/task01_inference.json";
import { predictClass, predictProba, validateMeasurements } from "@/lib/inference";

const params = {
  mean: inference.scaler_mean,
  scale: inference.scaler_scale,
  coef: inference.coef,
  intercept: inference.intercept,
};

const fields = [
  { key: 0, label: "sepal length (cm)", initial: 5.1 },
  { key: 1, label: "sepal width (cm)", initial: 3.5 },
  { key: 2, label: "petal length (cm)", initial: 1.4 },
  { key: 3, label: "petal width (cm)", initial: 0.2 },
];

/**
 * Live inference: runs the real Logistic Regression arithmetic in the browser.
 * The parity with Python is verified by tests/inference.test.mjs.
 */
export default function PredictionDemo() {
  const [values, setValues] = useState<number[]>(fields.map((f) => f.initial));
  const problems = useMemo(() => validateMeasurements(values), [values]);

  const result = useMemo(() => {
    if (problems.length) return null;
    const proba = predictProba(values, params);
    const index = predictClass(values, params);
    return { proba, index };
  }, [values, problems]);

  return (
    <div className="card">
      <h3>Live prediction (runs in your browser)</h3>
      <p>
        This is genuine client-side inference using the trained model&apos;s
        coefficients: standardise, compute class scores, apply softmax. The same
        arithmetic in Python produced the parity values this page is tested
        against.
      </p>
      <div className="demo-form">
        {fields.map((field) => (
          <label key={field.key}>
            {field.label}
            <input
              type="number"
              step="0.1"
              min="0.1"
              value={values[field.key]}
              onChange={(event) => {
                const next = [...values];
                next[field.key] = Number(event.target.value);
                setValues(next);
              }}
            />
          </label>
        ))}
      </div>

      {problems.length ? (
        <p className="error-text" role="alert">{problems.join("; ")}</p>
      ) : (
        <div className="result-panel" aria-live="polite">
          <p>
            Predicted species: <strong>{inference.classes[result!.index]}</strong>
          </p>
          {inference.classes.map((name, i) => (
            <div className="prob-row" key={name}>
              <span>{name}</span>
              <span className="prob-track">
                <span
                  className={i === result!.index ? "prob-fill" : "prob-fill dim"}
                  style={{ width: `${Math.max(result!.proba[i] * 100, 0.5)}%` }}
                />
              </span>
              <span className="mono">{(result!.proba[i] * 100).toFixed(1)}%</span>
            </div>
          ))}
          <p className="section-label">
            Probabilities are model outputs, not calibrated confidence.
          </p>
        </div>
      )}
    </div>
  );
}
