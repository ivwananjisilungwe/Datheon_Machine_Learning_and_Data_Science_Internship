"""Export verified experiment results for the Datheon ML Studio demo site.

Every number written here is read from the official experiment artifacts or
produced by the actually trained Python models - nothing is hand-written.
Run from the repository root:

    ~/anaconda3/bin/python demo/scripts/export_results.py

Tasks whose artifacts do not exist yet are skipped and listed in
``manifest.json`` so the site can show an honest status instead of a blank.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "demo" / "data"
OUT.mkdir(parents=True, exist_ok=True)

manifest: dict = {"generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                  "tasks": {}}


def read_csv(task: str, name: str) -> pd.DataFrame | None:
    path = REPO / task / "results" / name
    return pd.read_csv(path) if path.exists() else None


def read_json(task: str, name: str) -> dict | None:
    path = REPO / task / "results" / name
    return json.loads(path.read_text()) if path.exists() else None


def write(name: str, payload) -> None:
    path = OUT / name
    # allow_nan=False makes invalid JSON (NaN/Infinity) impossible to write;
    # sanitise() converts non-finite floats to null first.
    path.write_text(json.dumps(_sanitise(payload), indent=1, allow_nan=False), encoding="utf-8")
    print(f"  wrote {name} ({path.stat().st_size:,} bytes)")


def _sanitise(value):
    """Recursively replace NaN/Infinity with None so the JSON stays valid."""
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _sanitise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitise(v) for v in value]
    if isinstance(value, (np.floating, np.integer)):
        return _sanitise(float(value)) if isinstance(value, np.floating) else int(value)
    return value


# --------------------------------------------------------------------------- #
# Task 01 - Iris classification
# --------------------------------------------------------------------------- #
def export_task01() -> None:
    task = "task-01-classification"
    metrics = read_csv(task, "metrics.csv")
    metadata = read_json(task, "experiment_metadata.json")
    if metrics is None or metadata is None:
        manifest["tasks"]["task-01"] = "missing artifacts"
        print("  task-01: artifacts missing, skipped")
        return

    rows = []
    for _, r in metrics.iterrows():
        rows.append({k: (None if pd.isna(r[k]) else (float(r[k]) if k != "model" else r[k]))
                     for k, _ in r.items()})
    write("task01_metrics.json", {"models": rows, "selected": metadata["selection"],
                                  "split": metadata["split"], "dataset": metadata["dataset"]})

    # Real live-inference parameters for the Logistic Regression pipeline,
    # extracted from the trained model so browser inference can be verified
    # against Python outputs.
    sys.path.insert(0, str(REPO / task / "src"))
    import classification as clf  # noqa: E402

    frame = clf.load_iris_frame()
    clean, _ = clf.drop_duplicates(frame)
    X_train, X_test, y_train, y_test = clf.split_dataset(clean)
    search = clf.tune_logistic_regression(X_train, y_train)
    model = search.best_estimator_
    scaler = model.named_steps["scaler"]
    clf_model = model.named_steps["clf"]

    rng = np.random.default_rng(7)
    probes = np.vstack([
        X_test.to_numpy()[:12],
        rng.uniform(low=[4.0, 2.0, 1.0, 0.1], high=[8.0, 4.4, 6.9, 2.5], size=(8, 4)),
    ])
    expected_labels = model.predict(pd.DataFrame(probes, columns=list(clf.FEATURE_NAMES)))
    expected_proba = model.predict_proba(pd.DataFrame(probes, columns=list(clf.FEATURE_NAMES)))

    write("task01_inference.json", {
        "features": list(clf.FEATURE_NAMES),
        "classes": list(clf.TARGET_NAMES),
        "model": "LogisticRegression(C=%.4g) + StandardScaler" % search.best_params_["clf__C"],
        "scaler_mean": scaler.mean_.tolist(),
        "scaler_scale": scaler.scale_.tolist(),
        "coef": clf_model.coef_.tolist(),
        "intercept": clf_model.intercept_.tolist(),
        "parity_cases": [{"input": probes[i].tolist(),
                          "expected_label": int(expected_labels[i]),
                          "expected_proba": expected_proba[i].tolist()}
                         for i in range(len(probes))],
    })
    manifest["tasks"]["task-01"] = "exported"


# --------------------------------------------------------------------------- #
# Task 02 - Housing regression
# --------------------------------------------------------------------------- #
def export_task02() -> None:
    task = "task-02-regression"
    metrics = read_csv(task, "metrics.csv")
    metadata = read_json(task, "experiment_metadata.json")
    if metrics is None or metadata is None:
        manifest["tasks"]["task-02"] = "missing artifacts"
        print("  task-02: artifacts missing, skipped")
        return

    rows = []
    for _, r in metrics.iterrows():
        rows.append({k: (None if pd.isna(r[k]) else (float(r[k]) if k != "model" else r[k]))
                     for k, _ in r.items()})
    write("task02_metrics.json", {"models": rows, "selected": metadata["selection"],
                                  "split": metadata["split"], "dataset": metadata["dataset"],
                                  "multicollinearity": metadata["multicollinearity"]})

    # Real precomputed predictions from the trained OLS/Ridge/Lasso pipelines.
    sys.path.insert(0, str(REPO / task / "src"))
    import regression as reg  # noqa: E402

    frame = reg.load_housing_dataframe(REPO / "datasets" / "housing.csv")
    X_train, X_test, y_train, y_test = reg.split_dataset(frame)
    ols = reg.build_ols().fit(X_train, y_train)
    ridge = reg.search_alpha(reg.RIDGE_NAME, X_train, y_train).best_estimator_
    lasso = reg.search_alpha(reg.LASSO_NAME, X_train, y_train).best_estimator_

    sample = X_test.head(8)
    truth = y_test.head(8)

    def as_json(value):
        return float(value) if isinstance(value, (int, float, np.integer, np.floating)) else str(value)

    write("task02_examples.json", {
        "note": "precomputed by the trained Python pipelines",
        "examples": [
            {"features": {k: as_json(v) for k, v in row.items()},
             "actual": float(a),
             "ols": float(ols.predict(pd.DataFrame([row]))[0]),
             "ridge": float(ridge.predict(pd.DataFrame([row]))[0]),
             "lasso": float(lasso.predict(pd.DataFrame([row]))[0])}
            for (_, row), a in zip(sample.iterrows(), truth, strict=True)
        ],
    })
    manifest["tasks"]["task-02"] = "exported"


# --------------------------------------------------------------------------- #
# Task 03 - Churn
# --------------------------------------------------------------------------- #
def export_task03() -> None:
    task = "task-03-customer-churn"
    metrics = read_csv(task, "metrics.csv")
    metadata = read_json(task, "experiment_metadata.json")
    if metrics is None or metadata is None:
        manifest["tasks"]["task-03"] = "missing artifacts"
        print("  task-03: artifacts missing, skipped")
        return
    rows = []
    for _, r in metrics.iterrows():
        rows.append({k: (None if pd.isna(r[k]) else (float(r[k]) if k != "model" else r[k]))
                     for k, _ in r.items()})
    importance = {}
    for path in sorted((REPO / task / "results").glob("feature_importance_*.csv")):
        importance[path.stem.replace("feature_importance_", "")] = pd.read_csv(path).to_dict("records")
    write("task03_metrics.json", {"models": rows, "selected": metadata["selection"],
                                  "test_metrics": metadata["test_metrics"],
                                  "target_met": metadata.get("target_met"),
                                  "dataset": metadata["dataset"], "split": metadata["split"],
                                  "feature_importance": importance})
    manifest["tasks"]["task-03"] = "exported"


# --------------------------------------------------------------------------- #
# Task 04 - Sentiment
# --------------------------------------------------------------------------- #
def export_task04() -> None:
    task = "task-04-sentiment-analysis"
    metrics = read_csv(task, "metrics.csv")
    metadata = read_json(task, "experiment_metadata.json")
    if metrics is None or metadata is None:
        manifest["tasks"]["task-04"] = "missing artifacts"
        print("  task-04: artifacts missing, skipped")
        return
    rows = []
    for _, r in metrics.iterrows():
        rows.append({k: (None if pd.isna(r[k]) else (float(r[k]) if k != "model" else r[k]))
                     for k, _ in r.items()})

    sys.path.insert(0, str(REPO / task / "src"))
    import sentiment  # noqa: E402
    from sklearn.linear_model import LogisticRegression as LR  # noqa: F401
    from sklearn.naive_bayes import MultinomialNB as NB  # noqa: F401

    corpus = sentiment.load_corpus()
    X_train, X_test, y_train, y_test = sentiment.split_corpus(corpus)
    lr_search = sentiment.tune_model(sentiment.LR_NAME, X_train, y_train, n_jobs=1)
    nb_search = sentiment.tune_model(sentiment.NB_NAME, X_train, y_train, n_jobs=1)
    lr_model = lr_search.best_estimator_
    nb_model = nb_search.best_estimator_

    reviews = [
        "This is the best film I have seen all year, absolutely wonderful",
        "Terrible acting and a boring plot, I want my money back",
        "Not bad at all, actually quite enjoyable",
        "The movie was not good and I regret watching it",
        "A masterpiece of storytelling with incredible performances",
        "Waste of time, the script was awful and the ending made no sense",
    ]
    examples = []
    for text in reviews:
        lr_out = sentiment.predict_sentiment(lr_model, text, "LogisticRegression")
        nb_out = sentiment.predict_sentiment(nb_model, text, "MultinomialNB")
        examples.append({"review": text, "preprocessed": lr_out["preprocessed_text"],
                         "logistic": {"label": lr_out["label"],
                                      "probabilities": lr_out["probabilities"]},
                         "naive_bayes": {"label": nb_out["label"],
                                         "probabilities": nb_out["probabilities"]}})

    top = sentiment.top_features(lr_model, top_n=10)
    write("task04_metrics.json", {"models": rows, "corpus": metadata["corpus"],
                                  "split": metadata["split"], "selected": metadata["selection"],
                                  "examples": examples,
                                  "top_terms": top.round(5).to_dict("records")})
    manifest["tasks"]["task-04"] = "exported"


if __name__ == "__main__":
    print("exporting verified results for the demo site...")
    for exporter in (export_task01, export_task02, export_task03, export_task04):
        try:
            exporter()
        except Exception as exc:  # noqa: BLE001 - report and continue
            print(f"  {exporter.__name__} failed: {type(exc).__name__}: {exc}")
            manifest["tasks"][exporter.__name__] = f"error: {type(exc).__name__}"
    write("manifest.json", manifest)
    print("done.")
