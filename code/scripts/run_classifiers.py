"""Build the repurchase ARFF files and run the Weka classifiers (10-fold CV, timing, method-named models).

    .venv/bin/python scripts/run_classifiers.py                # all methods, both feature sets
    .venv/bin/python scripts/run_classifiers.py --data-only    # only write the ARFF files

Inputs:  data/processed/baskets.csv, basket_items.csv.gz, and the K=2 train segment assignments
         (official results/tables/models/cluster_assignments_train.csv if present, else the B1 local rebuild).
Outputs: data/classification/repurchase_<features>_<train|later>.arff
         results/classification/<features>/<METHOD>.model, reports, metrics.csv, test predictions
         results/tables/classification/classification_metrics.csv and data_summary.json
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.repurchase_data import (CLASSIFICATION, FEATURE_SETS, assign_segments, rfm_scaler, segment_centroids,  # noqa: E402
                                 snapshot, write_arff)
from src.weka_local import compile_java, java_command  # noqa: E402

METHODS = ["BASELINE", "DECISIONTREE", "NAIVEBAYES", "RANDOMFOREST"]
DATA = ROOT / "data/classification"
OUT = ROOT / "results/classification"
TABLES = ROOT / "results/tables/classification"
ASSIGNMENTS = [ROOT / "results/tables/models/cluster_assignments_train.csv", ROOT / "build/rebuilt/cluster_assignments_train.csv"]
# Documented train RFM population (docs/data_preparation_report.md); the train snapshot must match it.
EXPECTED_TRAIN_CUSTOMERS = 3145


def build_data() -> dict:
    baskets = pd.read_csv(ROOT / "data/processed/baskets.csv", dtype={"CustomerID": str, "InvoiceNo": str})
    items = pd.read_csv(ROOT / "data/processed/basket_items.csv.gz", usecols=["InvoiceNo", "StockCode"], dtype=str)
    c = CLASSIFICATION
    train = snapshot(baskets, items, c["train_cutoff"], c["horizon_days"], c["data_end_exclusive"])
    later = snapshot(baskets, items, c["later_cutoff"], c["horizon_days"], c["data_end_exclusive"])
    if len(train) != EXPECTED_TRAIN_CUSTOMERS:
        raise SystemExit(f"Train snapshot has {len(train)} customers, expected {EXPECTED_TRAIN_CUSTOMERS}.")

    source = next((path for path in ASSIGNMENTS if path.is_file()), None)
    if source is None:
        raise SystemExit("No K=2 segment assignments found. Run scripts/analysis_rebuild_clusters.py first (B1).")
    assignments = pd.read_csv(source, dtype={"CustomerID": str})
    scaler = rfm_scaler(train)
    centroids = segment_centroids(train, assignments, scaler)
    train["segment"] = assign_segments(train, centroids, scaler)
    later["segment"] = assign_segments(later, centroids, scaler)
    agreement = float((train.set_index("CustomerID")["segment"]
                       == assignments.set_index("CustomerID")["Segment"].reindex(train["CustomerID"]).to_numpy()).mean())
    if agreement < 0.999:
        raise SystemExit(f"Nearest-centroid segments agree with K-means on only {agreement:.2%} of train customers.")

    summary = {"config": c, "segment_source": str(source.relative_to(ROOT)), "segment_agreement_train": agreement,
               "snapshots": {}}
    for name, frame, cutoff in [("train", train, c["train_cutoff"]), ("later", later, c["later_cutoff"])]:
        end = (pd.Timestamp(cutoff) + pd.Timedelta(days=c["horizon_days"])).date().isoformat()
        summary["snapshots"][name] = {"cutoff": cutoff, "label_window": [cutoff, end + " (exclusive)"],
                                      "customers": len(frame), "positives": int(frame["repurchase"].eq("yes").sum()),
                                      "positive_share": round(float(frame["repurchase"].eq("yes").mean()), 4)}
        for feature_set, columns in FEATURE_SETS.items():
            write_arff(frame, columns, DATA / f"repurchase_{feature_set}_{name}.arff", f"repurchase_{feature_set}_{name}", [
                f"Customers with identified purchases before {cutoff}; features use only that history.",
                f"Class repurchase = yes if the customer buys again in [{cutoff}, {end}).",
                "Built by scripts/run_classifiers.py from data/processed (UCI Online Retail, CC BY 4.0)."])
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "data_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_models() -> pd.DataFrame:
    compile_java("WekaClassifierRunner.java", "SegmentedClassifier.java")
    frames = []
    for feature_set in FEATURE_SETS:
        out = OUT / feature_set
        if out.exists():
            shutil.rmtree(out)
        for method in METHODS:
            command = java_command("WekaClassifierRunner", "--method", method,
                                   "--train", DATA / f"repurchase_{feature_set}_train.arff",
                                   "--test", DATA / f"repurchase_{feature_set}_later.arff",
                                   "--out", out, "--folds", CLASSIFICATION["folds"], "--seed", CLASSIFICATION["seed"],
                                   "--positive", CLASSIFICATION["positive_class"], "--label", feature_set)
            subprocess.run(command, check=True, cwd=ROOT)
        frames.append(pd.read_csv(out / "metrics.csv"))
    metrics = pd.concat(frames, ignore_index=True).rename(columns={"label": "features"})
    for column in ["train_file", "test_file"]:  # keep the table machine-independent
        metrics[column] = metrics[column].map(lambda p: Path(p).relative_to(ROOT).as_posix() if isinstance(p, str) and p else p)
    TABLES.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(TABLES / "classification_metrics.csv", index=False)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-only", action="store_true", help="write the ARFF files and stop")
    arguments = parser.parse_args()
    summary = build_data()
    print(json.dumps(summary["snapshots"], indent=2))
    print(f"Segments: {summary['segment_source']}, agreement with K-means on train {summary['segment_agreement_train']:.2%}")
    if arguments.data_only:
        return
    metrics = run_models()
    view = metrics[["features", "method", "phase", "accuracy", "precision", "recall", "f1", "auc", "build_ms", "predict_ms"]]
    with pd.option_context("display.width", 160, "display.float_format", "{:.4f}".format):
        print(view.to_string(index=False))


if __name__ == "__main__":
    main()
