import metrics from "@/data/task03_metrics.json";
import BarChart from "@/components/BarChart";
import MetricTable from "@/components/MetricTable";
import ConfusionMatrix from "@/components/ConfusionMatrix";
import type { TaskMetrics } from "@/lib/types";

const data = metrics as unknown as TaskMetrics & {
  feature_importance?: Record<string, { feature: string; importance: number }[]>;
  target_met?: Record<string, boolean>;
};
const pending = !data.models || data.models.length === 0;

export default function Task03Page() {
  const importance = data.feature_importance
    ? Object.values(data.feature_importance)[0] ?? []
    : [];
  const firstModel = data.models?.[0]?.model;

  return (
    <>
      <p className="section-label">Task 03 · Customer Churn</p>
      <h1>Predictive Customer Churn Classifier</h1>
      <p className="lede">
        Predicting which telecom customers will leave, using Random Forest and
        XGBoost with class-imbalance handling applied only inside training folds.
      </p>

      {pending ? (
        <>
          <div className="callout warn">
            <strong>Results pending.</strong> {data.note ??
              "The Task 3 notebook has not been executed and exported yet."}
          </div>
          <h2>Approach (implemented, results pending)</h2>
          <div className="grid">
            <div className="card">
              <h3>Dataset</h3>
              <p>
                Telco Customer Churn, 7,043 customers, 26.5% churn. TotalCharges is
                coerced to numeric (11 blanks become NaN and are imputed from training
                medians).
              </p>
            </div>
            <div className="card">
              <h3>Imbalance</h3>
              <p>
                Class weighting for Random Forest and scale_pos_weight for XGBoost; SMOTE
                is demonstrated inside an imblearn pipeline so it never touches validation
                or test rows.
              </p>
            </div>
            <div className="card">
              <h3>Evaluation</h3>
              <p>
                5-fold stratified training-only CV scored by ROC-AUC, with the 0.80 target
                treated as a claim to test, not a guaranteed outcome.
              </p>
            </div>
          </div>
          <h2>Automated tests</h2>
          <p>
            31 tests cover data coercion, stratification, imputer provenance, SMOTE
            placement, model fitting, metric correctness and prediction-helper
            validation. The XGBoost-specific tests skip when the package is absent
            &mdash; a skip is reported as a skip, never as a pass.
          </p>
        </>
      ) : (
        <>
          <h2>Actual ROC-AUC</h2>
          <MetricTable
            caption="Held-out test set"
            rows={data.models}
            columns={[
              { key: "model", label: "Model" },
              { key: "roc_auc", label: "ROC-AUC" },
              { key: "accuracy", label: "Accuracy" },
              { key: "precision", label: "Precision" },
              { key: "recall", label: "Recall" },
              { key: "f1", label: "F1" },
            ]}
            highlight={{ key: "roc_auc", direction: "max" }}
          />
          <BarChart
            title="Task 03: ROC-AUC by model"
            caption="The 0.80 target is shown against what was actually measured."
            bars={data.models.map((m) => ({ label: m.model, value: m.roc_auc ?? 0 }))}
            maxValue={1}
          />
          <h2>ROC curves and confusion matrices</h2>
          <figure className="figure">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src="/figures/task03-roc-curves.png" alt="ROC curves for Random Forest and XGBoost" style={{ width: "100%", height: "auto" }} />
            <figcaption>ROC curves on the held-out test set; the diagonal is random guessing.</figcaption>
          </figure>
          <figure className="figure">
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src="/figures/task03-confusion-matrices.png" alt="Confusion matrices for Random Forest and XGBoost" style={{ width: "100%", height: "auto" }} />
            <figcaption>Confusion matrices: rows are actual, columns predicted.</figcaption>
          </figure>
          {firstModel ? (
            <ConfusionMatrix
              title={`${firstModel} confusion matrix (exported)`}
              matrix={(data as { test_metrics?: Record<string, { confusion_matrix: number[][] }> })
                .test_metrics?.[firstModel]?.confusion_matrix ?? [[]]}
              labels={["no churn", "churn"]}
            />
          ) : null}
          {importance.length ? (
            <h2>Ten most influential features</h2>
          ) : null}
          {importance.length ? (
            <BarChart
              title="Top features by importance"
              caption="Impurity/gain-based importance describes this fitted model, not a causal effect."
              bars={importance.map((row) => ({ label: row.feature, value: row.importance }))}
            />
          ) : null}
          <h2>Verified churn prediction demonstration</h2>
          <p>
            Precomputed by the trained Python models &mdash; probabilities are model outputs,
            not calibrated risk, and the 0.5 cut-off is arbitrary.
          </p>
        </>
      )}
    </>
  );
}
