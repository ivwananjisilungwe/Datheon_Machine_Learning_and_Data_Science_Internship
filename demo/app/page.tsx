import Link from "next/link";

import metrics from "@/data/task01_metrics.json";
import inference from "@/data/task01_inference.json";
import task02 from "@/data/task02_metrics.json";
import task03 from "@/data/task03_metrics.json";
import task04 from "@/data/task04_metrics.json";
import manifest from "@/data/manifest.json";

import PredictionDemo from "@/components/PredictionDemo";
import BarChart from "@/components/BarChart";
import MetricTable from "@/components/MetricTable";
import type { MetricRow, TaskMetrics } from "@/lib/types";

const task01 = metrics as unknown as TaskMetrics;
const task03Data = task03 as unknown as TaskMetrics;
const statusOf = (key: string): string =>
  (manifest.tasks as Record<string, string>)[key] ?? "unknown";

export default function HomePage() {
  const tasks = [
    {
      id: "task-01",
      n: "01",
      title: "Iris Multi-Class Classification",
      blurb:
        "Logistic Regression vs Decision Tree on four flower measurements, with a leakage-proof pipeline and confusion matrices.",
      href: "/task-01",
      status: statusOf("task-01"),
      metric: `macro F1 ${Math.max(
        ...task01.models.map((m) => m.macro_f1 ?? 0),
      ).toFixed(4)} (best model, test)`,
    },
    {
      id: "task-02",
      n: "02",
      title: "California Housing Regression",
      blurb:
        "OLS, Ridge and Lasso on 20,640 census block groups, with multicollinearity diagnostics and residual analysis.",
      href: "/task-02",
      status: statusOf("task-02"),
      metric: `RMSE ${Math.min(
        ...(task02 as unknown as TaskMetrics).models
          .map((m: MetricRow) => m.rmse ?? Infinity)
          .filter((v) => Number.isFinite(v)),
      ).toLocaleString("en-US")} USD (best model, test)`,
    },
    {
      id: "task-03",
      n: "03",
      title: "Customer Churn Prediction",
      blurb:
        "Random Forest and XGBoost on telecom subscription records, with SMOTE / class weighting inside training folds.",
      href: "/task-03",
      status: statusOf("task-03"),
      metric: task03Data.models?.length
        ? `ROC-AUC ${Math.max(...task03Data.models.map((m) => m.roc_auc ?? 0)).toFixed(4)} (best model, test)`
        : "results pending",
    },
    {
      id: "task-04",
      n: "04",
      title: "NLP Sentiment Analysis",
      blurb:
        "TF-IDF text classification of 2,000 movie reviews with negation-preserving preprocessing, Naive Bayes and Logistic Regression.",
      href: "/task-04",
      status: statusOf("task-04"),
      metric: `accuracy ${Math.max(
        ...(task04 as unknown as TaskMetrics).models.map((m) => m.accuracy ?? 0),
      ).toFixed(4)} (best model, test)`,
    },
  ];

  return (
    <>
      <p className="section-label">Machine Learning &amp; Data Science Internship · Datheon</p>
      <h1>Datheon ML Studio</h1>
      <p className="lede">
        Four supervised learning projects implemented in Python, verified with executed
        notebooks and automated tests. Every metric shown on this site is exported
        directly from the official implementations &mdash; nothing here is hand-written.
      </p>

      <div className="callout">
        <strong>Author:</strong> Ivwananji Silungwe &nbsp;·&nbsp;
        <strong>Stack:</strong> Python, scikit-learn, pandas, NumPy, Matplotlib/Seaborn,
        Jupyter &nbsp;·&nbsp; <strong>Source:</strong>{" "}
        <a href="https://github.com/ivwananjisilungwe/Datheon_Machine_Learning_and_Data_Science_Internship">
          GitHub repository
        </a>
      </div>

      <h2>The four projects</h2>
      <div className="grid">
        {tasks.map((task) => (
          <article className="card" key={task.id}>
            <p className="section-label">Task {task.n}</p>
            <h3>{task.title}</h3>
            <p>{task.blurb}</p>
            <p>
              <span className={`badge ${task.status === "exported" ? "ok" : "pending"}`}>
                {task.status === "exported" ? "verified" : task.status}
              </span>{" "}
              <span className="mono" style={{ fontSize: "0.82rem" }}>{task.metric}</span>
            </p>
            <Link href={task.href}>Explore Task {task.n} →</Link>
          </article>
        ))}
      </div>

      <h2>Technologies used</h2>
      <div className="grid">
        <div className="card">
          <h3>Modelling</h3>
          <p>scikit-learn estimators and pipelines: Logistic Regression, Decision Trees,
          OLS, Ridge, Lasso, Random Forest, XGBoost, Multinomial Naive Bayes, SMOTE.</p>
        </div>
        <div className="card">
          <h3>Data &amp; evaluation</h3>
          <p>pandas and NumPy for wrangling; stratified splits, 5-fold cross-validation,
          grid search, and held-out evaluation reported honestly.</p>
        </div>
        <div className="card">
          <h3>Engineering</h3>
          <p>Executed Jupyter notebooks, pytest suites, Ruff linting, GitHub Actions CI,
          and reproducible seeds throughout.</p>
        </div>
      </div>

      <h2>Try Task 01 live</h2>
      <p>
        This demo runs the actual trained Logistic Regression in your browser &mdash;
        standardise, score, softmax &mdash; with parity against Python outputs verified
        by automated tests. Parameters come from the fitted model
        (<span className="mono">{inference.model}</span>).
      </p>
      <PredictionDemo />

      <h2>Task 01 model comparison</h2>
      <MetricTable
        caption="Held-out test metrics (source: results/metrics.csv)"
        rows={task01.models}
        columns={[
          { key: "model", label: "Model" },
          { key: "accuracy", label: "Accuracy" },
          { key: "macro_f1", label: "Macro F1" },
        ]}
        highlight={{ key: "macro_f1", direction: "max" }}
      />
      <BarChart
        title="Task 01 macro F1 by model"
        caption="Macro F1 on the 30-row held-out test set. The baseline's 0.1667 shows what a majority-class predictor earns."
        bars={task01.models.map((m) => ({ label: m.model, value: m.macro_f1 ?? 0 }))}
        maxValue={1}
      />

      <h2>Implementation status</h2>
      <div className="callout">
        Status values come from <span className="mono">manifest.json</span>, written by the
        export script. A task is marked <em>verified</em> only after its notebook has been
        executed end to end and its metrics exported.
      </div>
      <ul>
        {tasks.map((task) => (
          <li key={task.id}>
            Task {task.n} &mdash; {task.title}: <strong>{task.status}</strong>
          </li>
        ))}
      </ul>
    </>
  );
}
