import metrics from "@/data/task01_metrics.json";
import inference from "@/data/task01_inference.json";
import BarChart from "@/components/BarChart";
import MetricTable from "@/components/MetricTable";
import PredictionDemo from "@/components/PredictionDemo";
import type { TaskMetrics } from "@/lib/types";

const data = metrics as unknown as TaskMetrics;

export default function Task01Page() {
  return (
    <>
      <p className="section-label">Task 01 · Classification</p>
      <h1>Iris Multi-Class Classification</h1>
      <p className="lede">
        Predicting one of three Iris species from four measurements, with a
        stratified 80/20 split, a scaler confined to training folds, and two
        classifiers benchmarked against a majority-class baseline.
      </p>

      <h2>Approach</h2>
      <div className="grid">
        <div className="card">
          <h3>Dataset</h3>
          <p>
            Iris (Fisher, 1936), {String(data.dataset?.raw_rows)} rows,
            {" "}{String(data.dataset?.duplicates_removed)} duplicate removed &rarr;
            {" "}{String(data.dataset?.rows_after_deduplication)} analysed. Four numeric
            features in centimetres, three balanced classes.
          </p>
        </div>
        <div className="card">
          <h3>Protocol</h3>
          <p>
            Stratified {String(data.split?.test_size)} split (seed{" "}
            {String(data.split?.random_state)}): {String(data.split?.train_rows)} train /{" "}
            {String(data.split?.test_rows)} test. Hyperparameters selected by 5-fold
            training-only CV on macro F1.
          </p>
        </div>
        <div className="card">
          <h3>Models</h3>
          <p>
            <strong>Logistic Regression</strong> (linear, probabilistic, needs scaling) and
            a <strong>Decision Tree</strong> (non-linear, rule-based, scale-invariant),
            both compared with a <strong>DummyClassifier</strong> baseline.
          </p>
        </div>
      </div>

      <h2>Actual classification metrics</h2>
      <MetricTable
        caption="Held-out test set (30 rows) with cross-validation for reference"
        rows={data.models}
        columns={[
          { key: "model", label: "Model" },
          { key: "accuracy", label: "Accuracy" },
          { key: "macro_f1", label: "Macro F1" },
          { key: "cv_macro_f1_mean", label: "CV macro F1" },
        ]}
        highlight={{ key: "macro_f1", direction: "max" }}
      />
      <BarChart
        title="Task 01: macro F1 by model"
        caption="Held-out macro F1. The spread between the two classifiers is one test flower, so no winner is declared."
        bars={data.models.map((m) => ({ label: m.model, value: m.macro_f1 ?? 0 }))}
        maxValue={1}
      />

      <h2>Confusion matrices</h2>
      <p>Figure exported from the executed notebook (actual run):</p>
      <figure className="figure">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/figures/task01-confusion-matrices.png" alt="Confusion matrices for Logistic Regression and Decision Tree on the Iris test set" style={{ width: "100%", height: "auto" }} />
        <figcaption>
          Rows are the actual species, columns the predicted ones. Errors concentrate on
          the versicolor/virginica boundary, which is where the measurements overlap.
        </figcaption>
      </figure>

      <h2>Decision boundaries</h2>
      <p>
        Two-feature visualisation models trained on petal length and petal width, kept
        deliberately separate from the four-feature classifiers used for the reported
        metrics.
      </p>
      <div className="grid">
        {[
          ["task01-boundary-logreg.png", "Logistic Regression: linear boundaries (the curvature is in the probability contours, not the model)."],
          ["task01-boundary-tree.png", "Decision Tree: axis-aligned rectangular partitions from single-feature thresholds."],
        ].map(([file, caption]) => (
          <figure className="figure" key={file}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={`/figures/${file}`} alt={caption} style={{ width: "100%", height: "auto" }} />
            <figcaption>{caption}</figcaption>
          </figure>
        ))}
      </div>

      <h2>Verified prediction demonstration</h2>
      <PredictionDemo />
      <p className="section-label">
        Model parameters: {inference.model} · parity cases: {inference.parity_cases.length}
      </p>

      <h2>Honest reading</h2>
      <div className="callout">
        Decision Tree scored higher on the test set while Logistic Regression scored higher
        under cross-validation. At n=30 one error is worth 3.3 percentage points, so the
        evidence does not establish that either algorithm is better; both decisively beat
        the baseline.
      </div>
    </>
  );
}
