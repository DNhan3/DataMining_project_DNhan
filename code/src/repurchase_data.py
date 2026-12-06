"""Customer repurchase classification data: features at a cutoff, label from the following window.

Target: does an identified customer with purchase history before the cutoff place at least one valid invoice in
[cutoff, cutoff + horizon)? Features use only invoices strictly before the cutoff, so no label information leaks in.

Two snapshots:
  train  cutoff 2011-08-01 (the project's train cutoff): 10-fold CV, model building.
  later  cutoff 2011-09-10: a chronological check; its 90-day window ends on the last day of the data.
This task is separate from the frozen basket-completion evaluation and does not touch its files.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd

CLASSIFICATION = {
    "horizon_days": 90,
    "train_cutoff": "2011-08-01",
    "later_cutoff": "2011-09-10",
    "data_end_exclusive": "2011-12-10",
    "positive_class": "yes",
    "folds": 10,
    "seed": 42,
}

RFM = ["recency_days", "frequency", "monetary_gbp"]
# Basket-level history, country, and the K-means segment (applied as nearest train centroid).
EXTRA = ["tenure_days", "invoices_last_90d", "avg_basket_value_gbp", "avg_basket_products", "distinct_products",
         "mean_days_between_invoices", "is_uk", "segment"]
FEATURE_SETS = {"rfm": RFM, "full": RFM + EXTRA}
NOMINAL = {"is_uk": ["no", "yes"], "segment": ["Segment_1", "Segment_2"], "repurchase": ["no", "yes"]}


def identified(baskets: pd.DataFrame) -> pd.DataFrame:
    frame = baskets.loc[baskets["FullyIdentified"].astype(bool) & baskets["CustomerID"].notna()].copy()
    # Read as float when the column has gaps (17850.0); identifiers are compared as integer strings.
    frame["CustomerID"] = frame["CustomerID"].map(lambda v: str(int(v)) if isinstance(v, float) else str(v))
    frame["InvoiceTimestamp"] = pd.to_datetime(frame["InvoiceTimestamp"])
    return frame


def snapshot(baskets: pd.DataFrame, items: pd.DataFrame | None, cutoff: str, horizon_days: int,
             data_end_exclusive: str | None = None) -> pd.DataFrame:
    """One row per customer with history before cutoff: features (history only) and the repurchase label."""
    cut = pd.Timestamp(cutoff)
    end = cut + pd.Timedelta(days=horizon_days)
    if data_end_exclusive is not None and end > pd.Timestamp(data_end_exclusive):
        raise ValueError(f"Label window ends {end.date()}, after the data ends.")
    frame = identified(baskets)
    history = frame.loc[frame["InvoiceTimestamp"].lt(cut)]
    if history.empty:
        raise ValueError("No customer history before the cutoff.")
    grouped = history.groupby("CustomerID", sort=True)
    out = grouped.agg(first=("InvoiceTimestamp", "min"), last=("InvoiceTimestamp", "max"),
                      frequency=("InvoiceNo", "nunique"), value_micro=("PurchaseValueMicroGBP", "sum"),
                      avg_basket_products=("UniqueProducts", "mean"))
    # Calendar-day recency, as in preprocessing.make_rfm.
    out["recency_days"] = (cut.normalize() - out["last"].dt.normalize()).dt.days
    out["tenure_days"] = (cut.normalize() - out["first"].dt.normalize()).dt.days
    out["monetary_gbp"] = out["value_micro"] / 1_000_000
    out["avg_basket_value_gbp"] = out["monetary_gbp"] / out["frequency"]
    recent = history.loc[history["InvoiceTimestamp"].ge(cut - pd.Timedelta(days=90))]
    out["invoices_last_90d"] = recent.groupby("CustomerID")["InvoiceNo"].nunique().reindex(out.index, fill_value=0)
    span = (out["last"] - out["first"]).dt.total_seconds() / 86400
    out["mean_days_between_invoices"] = (span / (out["frequency"] - 1)).where(out["frequency"] > 1)  # missing if one invoice
    country = history.sort_values("InvoiceTimestamp").groupby("CustomerID")["Country"].last()
    out["is_uk"] = np.where(country.reindex(out.index).eq("United Kingdom"), "yes", "no")
    if items is not None:
        owners = history[["InvoiceNo", "CustomerID"]].astype({"InvoiceNo": str})
        pairs = items[["InvoiceNo", "StockCode"]].astype(str).merge(owners, on="InvoiceNo")
        out["distinct_products"] = pairs.groupby("CustomerID")["StockCode"].nunique().reindex(out.index, fill_value=0)
    future = frame.loc[frame["InvoiceTimestamp"].ge(cut) & frame["InvoiceTimestamp"].lt(end), "CustomerID"].unique()
    out["repurchase"] = np.where(out.index.isin(future), "yes", "no")
    return out.drop(columns=["first", "last", "value_micro"]).reset_index()


def rfm_scaler(train: pd.DataFrame) -> dict:
    """log1p then z-score with population std, fitted on the train snapshot, as in preprocessing.make_rfm."""
    logged = np.log1p(train[RFM].astype(float))
    return {"mean": logged.mean().to_numpy(), "std": logged.std(ddof=0).replace(0, 1.0).to_numpy()}


def standardize(frame: pd.DataFrame, scaler: dict) -> np.ndarray:
    return (np.log1p(frame[RFM].astype(float)).to_numpy() - scaler["mean"]) / scaler["std"]


def segment_centroids(train: pd.DataFrame, assignments: pd.DataFrame, scaler: dict) -> pd.DataFrame:
    """Mean standardized RFM per segment of the K-means train assignments (= the K-means centroids)."""
    labels = assignments.astype({"CustomerID": str}).set_index("CustomerID")["Segment"]
    missing = set(train["CustomerID"]) - set(labels.index)
    if missing:
        raise ValueError(f"{len(missing)} train customers have no segment assignment.")
    z = pd.DataFrame(standardize(train, scaler), columns=RFM)
    z["Segment"] = labels.reindex(train["CustomerID"]).to_numpy()
    return z.groupby("Segment")[RFM].mean()


def assign_segments(frame: pd.DataFrame, centroids: pd.DataFrame, scaler: dict) -> np.ndarray:
    """K-means assignment rule: nearest centroid in the train-standardized RFM space."""
    z = standardize(frame, scaler)
    distance = ((z[:, None, :] - centroids.to_numpy()[None, :, :]) ** 2).sum(axis=2)
    return centroids.index.to_numpy()[distance.argmin(axis=1)]


def _arff_value(value, name: str) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "?"
    if name in NOMINAL:
        if value not in NOMINAL[name]:
            raise ValueError(f"{name}={value!r} is not one of {NOMINAL[name]}")
        return str(value)
    return repr(float(value)) if isinstance(value, float) else str(int(value))


def write_arff(frame: pd.DataFrame, columns: list[str], path: Path, relation: str, comments: list[str] = ()) -> Path:
    """Weka ARFF with the class attribute `repurchase` last. CustomerID is left out (it is an identifier)."""
    columns = list(columns) + ["repurchase"]
    lines = [f"% {line}" for line in comments]
    lines.append(f"@relation {relation}")
    lines.append("")
    for name in columns:
        kind = "{" + ",".join(NOMINAL[name]) + "}" if name in NOMINAL else "numeric"
        lines.append(f"@attribute {name} {kind}")
    lines.append("")
    lines.append("@data")
    for row in frame[columns].itertuples(index=False):
        lines.append(",".join(_arff_value(value, name) for value, name in zip(row, columns)))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
