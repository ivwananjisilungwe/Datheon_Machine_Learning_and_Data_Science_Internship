export type MetricRow = {
  model: string;
  accuracy?: number | null;
  macro_f1?: number | null;
  rmse?: number | null;
  mae?: number | null;
  r2?: number | null;
  roc_auc?: number | null;
  f1?: number | null;
  precision?: number | null;
  recall?: number | null;
  cv_rmse_mean?: number | null;
  cv_mae_mean?: number | null;
  cv_r2_mean?: number | null;
  cv_macro_f1_mean?: number | null;
  cv_macro_f1_std?: number | null;
  cv_roc_auc_mean?: number | null;
};

export type TaskMetrics = {
  status?: string;
  note?: string;
  models: MetricRow[];
  dataset?: Record<string, unknown>;
  split?: Record<string, unknown>;
  selected?: Record<string, unknown>;
  multicollinearity?: {
    max_correlation?: number | null;
    max_vif?: number;
    condition_number?: number;
  };
};
