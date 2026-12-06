"""Step 1 in one command: raw Online Retail workbook -> clean data -> ARFF files for the framework.

    python scripts/step1_prepare.py                 # from the repository root or from the submission's code/ folder

Reads   data/raw/Online Retail.xlsx (+ source_metadata.json: the file's SHA-256 is verified), configs/cleaning_policy.json
Runs    1. scripts/prepare_data.py       cleaning, baskets, RFM  -> data/processed/, results/tables/ (audit tables)
        2. classification ARFF           data/classification/repurchase_{rfm,full}_{train,later}.arff
        3. sequence ARFF                 data/sequences/customer_sequences_train.arff
No Weka is needed for this step; the models are built later with framework.jar.

K-means segment labels (the `segment` attribute of the "full" feature set) come from Weka SimpleKMeans (K=2) run in the
original pipeline, and are read from results/tables/models/cluster_assignments_train.csv or, in the submission,
data/reference/cluster_assignments_train.csv. This script checks that nearest-centroid assignment reproduces them (>= 99.9%).
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import prepare_data  # noqa: E402
import run_classifiers  # noqa: E402
from src.sequence_data import SEQUENCES, customer_sequences, restrict, top_products, write_sequence_arff  # noqa: E402


def sequence_arff() -> Path:
    baskets = pd.read_csv(ROOT / "data/processed/baskets.csv", dtype={"CustomerID": str, "InvoiceNo": str})
    items = pd.read_csv(ROOT / "data/processed/basket_items.csv.gz", usecols=["InvoiceNo", "StockCode"], dtype=str)
    history = customer_sequences(baskets, items, SEQUENCES["start"], SEQUENCES["train_end"])
    vocabulary = top_products(history, SEQUENCES["top_products"])
    sequences = restrict(history, vocabulary)
    target = ROOT / "data/sequences/customer_sequences_train.arff"
    target.parent.mkdir(parents=True, exist_ok=True)
    write_sequence_arff(sequences, vocabulary, target, "customer_sequences_train", [
        f"One row per invoice of each identified customer before {SEQUENCES['train_end']}, in time order.",
        f"Items: the {len(vocabulary)} products bought by the most of these customers; '?' = not on the invoice.",
        "Built by scripts/run_sequence_mining.py from data/processed (UCI Online Retail, CC BY 4.0)."])
    return target


def main() -> None:
    (ROOT / "results/tables").mkdir(parents=True, exist_ok=True)
    print("== 1/3 cleaning, baskets, RFM", flush=True)
    prepare_data.main()
    print("== 2/3 classification ARFF", flush=True)
    run_classifiers.ASSIGNMENTS.insert(0, ROOT / "data/reference/cluster_assignments_train.csv")
    run_classifiers.ASSIGNMENTS[:] = [p for p in run_classifiers.ASSIGNMENTS if p.is_file()] or run_classifiers.ASSIGNMENTS
    run_classifiers.build_data()
    print("== 3/3 sequence ARFF", flush=True)
    print("Wrote", sequence_arff())
    print("Done. Next: java -jar framework.jar classify --train data/classification/repurchase_rfm_train.arff --test data/classification/repurchase_rfm_later.arff")


if __name__ == "__main__":
    main()
