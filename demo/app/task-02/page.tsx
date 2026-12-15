import metrics from "@/data/task02_metrics.json";
import examples from "@/data/task02_examples.json";
import BarChart from "@/components/BarChart";
import MetricTable from "@/components/MetricTable";
import type { TaskMetrics } from "@/lib/types";

const data = metrics as unknown as TaskMetrics;
const exampleData = examples as unknown as {
  note: string;
  examples: {
    features: Record<string, string | number>;
    actual: number;
    ols: number;
    ridge: number;
    lasso: number;
  }[];
};

const usd = (value: number) =>
  value.toLocaleString("en-US", { style: "currency", currency: "USD", maximumFractionDigits: 0 });

export default function Task02Page() {
  return (
    <>
      <p className="section-label">Task 02 · Regression</p>
      <h1>California Housing Price Prediction</h1>
      <p className="lede">
        Estimating median house value for 20,640 California census block groups,
        comparing Ordinary Least Squares, Ridge (L2) and Lasso (L1) under a
        leakage-proof preprocessing pipeline.
      </p>

      <h2>Dataset</h2>
      <div className="grid">
        <div className="card">
          <h3>Provenance</h3>
          <p>
            Datheon task starter file (StatLib California Housing, Pace &amp; Barry 1997),
            {" "}{String(data.dataset?.rows)} rows × {String(data.dataset?.columns)} columns.
            Target: median house value in raw USD, capped at 500,001 for{" "}
            {(Number(data.dataset?.target_fraction_at_max) * 100).toFixed(2)}% of rows.
          </p>
        </div>
        <div className="card">
          <h3>Preprocessing</h3>
          <p>
            Median imputation of the 207 missing <span className="mono">total_bedrooms</span>{" "}
            values, standardisation and one-hot encoding, all fitted inside the pipeline on
            training data only.
          </p>
        </div>
        <div className="card">
          <h3>Selection</h3>
          <p>
            Ridge alpha {String(data.selected?.ridge_alpha)} and Lasso alpha{" "}
            {String(data.selected?.lasso_alpha)}, chosen by 5-fold training-only CV scored on
            negative RMSE. Maximum VIF:{" "}
            {String(data.multicollinearity?.max_vif?.toFixed?.(2) ?? data.multicollinearity?.max_vif)}.
          </p>
        </div>
      </div>

      <h2>Actual RMSE, MAE and R²</h2>
      <MetricTable
        caption="Held-out test set (4,128 rows), target in USD"
        rows={data.models}
        columns={[
          { key: "model", label: "Model" },
          { key: "rmse", label: "RMSE", unit: "USD" },
          { key: "mae", label: "MAE", unit: "USD" },
          { key: "r2", label: "R²" },
        ]}
        highlight={{ key: "rmse", direction: "min" }}
      />
      <BarChart
        title="Task 02: test RMSE by model"
        caption="Lower is better. The three linear models are nearly identical; the baseline is what 'no learning' looks like."
        bars={data.models.map((m) => ({ label: m.model, value: Math.round((m.rmse ?? 0) / 1000) }))}
      />
      <p className="section-label">
        Bars show RMSE in thousands of USD. Ridge and Lasso differ from OLS by under 1%.
      </p>

      <h2>Predicted versus actual (exported from the real run)</h2>
      <figure className="figure">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/figures/task02-actual-vs-predicted.png" alt="Predicted versus actual median house value for OLS, Ridge and Lasso with a y=x reference line" style={{ width: "100%", height: "auto" }} />
        <figcaption>
          Points on the dashed line are perfect predictions. The compression at both ends is
          regression to the mean; the horizontal band at the top is the 500,001 USD cap.
        </figcaption>
      </figure>

      <h2>Residual plots</h2>
      <figure className="figure">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/figures/task02-residual-vs-predicted.png" alt="Residuals versus predicted values for OLS, Ridge and Lasso with a zero reference line" style={{ width: "100%", height: "auto" }} />
        <figcaption>
          Residual = actual − predicted. The fan shape (spread growing with predicted
          value) is heteroscedasticity: a linear model cannot capture the curvature or the
          censoring, so its errors are not uniform.
        </figcaption>
      </figure>
      <figure className="figure">
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src="/figures/task02-residual-distributions.png" alt="Histogram and box plot of OLS residuals" style={{ width: "100%", height: "auto" }} />
        <figcaption>
          Residual distribution: roughly centred on zero but left-skewed, with a tail of
          large overpredictions and outliers that are real block groups.
        </figcaption>
      </figure>

      <h2>Verified housing prediction demonstration</h2>
      <p>
        Precomputed by the trained Python pipelines (not live inference) &mdash; the browser
        does no arithmetic here:
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="metrics">
          <caption className="section-label">{exampleData.note}</caption>
          <thead>
            <tr>
              <th scope="col">block group (income / lat / lon)</th>
              <th scope="col" className="num">actual</th>
              <th scope="col" className="num">OLS</th>
              <th scope="col" className="num">Ridge</th>
              <th scope="col" className="num">Lasso</th>
            </tr>
          </thead>
          <tbody>
            {exampleData.examples.map((example, i) => (
              <tr key={i}>
                <td className="mono" style={{ fontSize: "0.8rem" }}>
                  {Number(example.features.median_income).toFixed(2)} /{" "}
                  {Number(example.features.latitude).toFixed(2)} /{" "}
                  {Number(example.features.longitude).toFixed(2)}
                </td>
                <td className="num">{usd(example.actual)}</td>
                <td className="num">{usd(example.ols)}</td>
                <td className="num">{usd(example.ridge)}</td>
                <td className="num">{usd(example.lasso)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h2>Honest reading</h2>
      <div className="callout">
        OLS had the lowest test RMSE while cross-validation preferred Lasso and Ridge by a
        margin far smaller than the fold standard deviation. Regularisation did not
        measurably improve generalisation on this dataset &mdash; with 16,512 training rows
        and 18 features, OLS is not variance-limited. The residuals still show structure,
        which is the real reason a non-linear model would be the next step.
      </div>
    </>
  );
}
