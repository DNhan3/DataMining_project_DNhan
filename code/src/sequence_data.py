"""Customer purchase sequences for sequential pattern mining (Weka GeneralizedSequentialPatterns), and an independent
Python support counter used to verify every pattern Weka reports.

A sequence is one identified customer's invoices in time order; each element is the set of products on one invoice.
A pattern <{A}{B,C}> is contained in a sequence if some invoice contains A and a strictly later invoice contains B and C
(GSP semantics without time constraints). Support = number of customers whose sequence contains the pattern.
"""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd

SEQUENCES = {
    "start": "2010-12-01",
    "train_end": "2011-08-01",       # sequences for mining: train invoices only
    "later_end": "2011-12-10",       # check: whole customer histories to the end of the data
    "top_products": 100,             # items: the products bought by the most train customers
    "min_support": 0.02,             # share of train customers (sequences)
}

Sequence = list[frozenset]
Pattern = tuple[frozenset, ...]


def customer_sequences(baskets: pd.DataFrame, items: pd.DataFrame, start: str, end: str) -> dict[str, Sequence]:
    """Identified customers' invoices in [start, end), in time order, as product sets (invoice number breaks ties)."""
    frame = baskets.loc[baskets["FullyIdentified"].astype(bool) & baskets["CustomerID"].notna()].copy()
    frame["CustomerID"] = frame["CustomerID"].map(lambda v: str(int(v)) if isinstance(v, float) else str(v))
    frame["InvoiceNo"] = frame["InvoiceNo"].astype(str)
    frame["InvoiceTimestamp"] = pd.to_datetime(frame["InvoiceTimestamp"])
    frame = frame.loc[frame["InvoiceTimestamp"].ge(pd.Timestamp(start)) & frame["InvoiceTimestamp"].lt(pd.Timestamp(end))]
    products = items.astype({"InvoiceNo": str, "StockCode": str}).groupby("InvoiceNo")["StockCode"].agg(frozenset)
    frame = frame.sort_values(["CustomerID", "InvoiceTimestamp", "InvoiceNo"])
    out: dict[str, Sequence] = {}
    for customer, invoice in zip(frame["CustomerID"], frame["InvoiceNo"]):
        out.setdefault(customer, []).append(products.get(invoice, frozenset()))
    return out


def top_products(sequences: dict[str, Sequence], n: int) -> list[str]:
    """Products bought by the most customers (ties: product code), the item vocabulary for mining."""
    counts = Counter(code for sequence in sequences.values() for code in set().union(*sequence))
    return [code for code, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:n]]


def restrict(sequences: dict[str, Sequence], vocabulary: list[str]) -> dict[str, Sequence]:
    """Keep only vocabulary items; drop invoices left empty. Customers stay (they count in the support denominator)."""
    keep = set(vocabulary)
    return {customer: [element & keep for element in sequence if element & keep] for customer, sequence in sequences.items()}


def contains(sequence: Sequence, pattern: Pattern) -> bool:
    """Greedy left-to-right matching is exact for containment without time constraints."""
    position = 0
    for element in pattern:
        while position < len(sequence) and not element <= sequence[position]:
            position += 1
        if position == len(sequence):
            return False
        position += 1
    return True


def support(sequences: dict[str, Sequence], pattern: Pattern) -> int:
    return sum(contains(sequence, pattern) for sequence in sequences.values())


def write_sequence_arff(sequences: dict[str, Sequence], vocabulary: list[str], path: Path, relation: str,
                        comments: list[str] = ()) -> Path:
    """One row per invoice: customer (sequence ID, nominal) then one single-valued nominal attribute per product whose
    value is the product code, '?' if absent.

    Rows are grouped by customer and in time order, as GeneralizedSequentialPatterns requires. Customers with no
    vocabulary item still need a row to count in the support denominator; they get one all-missing row.
    """
    customers = sorted(sequences)
    lines = [f"% {line}" for line in comments]
    lines += [f"@relation {relation}", "", "@attribute customer {" + ",".join(customers) + "}"]
    lines += [f"@attribute p{code} {{{code}}}" for code in vocabulary]  # value = code, so Weka's output names items
    lines += ["", "@data"]
    index = {code: i for i, code in enumerate(vocabulary)}
    for customer in customers:
        elements = sequences[customer] or [frozenset()]
        for element in elements:
            row = ["?"] * len(vocabulary)
            for code in element:
                row[index[code]] = code
            lines.append(customer + "," + ",".join(row))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# --- Weka output, rules, and the forward check ------------------------------------------------------------------
def parse_gsp(text: str) -> list[tuple[Pattern, int]]:
    """Patterns from GeneralizedSequentialPatterns.toString(), e.g. '[3] <{85123A}{22423,47566}> (120)'."""
    import re
    out = []
    for match in re.finditer(r"^\[\d+\] <((?:\{[^}]*\})+)> \((\d+)\)\s*$", text, flags=re.M):
        elements = tuple(frozenset(part.split(",")) for part in re.findall(r"\{([^}]*)\}", match.group(1)))
        out.append((elements, int(match.group(2))))
    return out


def sequential_rules(patterns: list[tuple[Pattern, int]], n_sequences: int) -> pd.DataFrame:
    """Rules 'prefix, then later the last element' from every pattern with at least two elements.

    confidence = support(pattern) / support(prefix); both supports come from the same mining run.
    """
    counts = {pattern: count for pattern, count in patterns}
    rows = []
    for pattern, count in patterns:
        if len(pattern) < 2:
            continue
        prefix, consequent = pattern[:-1], pattern[-1]
        if prefix not in counts:
            raise ValueError(f"Prefix {prefix} of a frequent pattern is missing from the output.")
        rows.append({"antecedent": format_pattern(prefix), "consequent": format_pattern((consequent,)),
                     "pattern": format_pattern(pattern), "elements": len(pattern),
                     "items": sum(len(element) for element in pattern),
                     "repeat": len(pattern) == 2 and pattern[0] == pattern[1],
                     "support_count": count, "support": count / n_sequences,
                     "antecedent_count": counts[prefix], "confidence": count / counts[prefix]})
    return pd.DataFrame(rows)


def format_pattern(pattern: Pattern) -> str:
    return "<" + "".join("{" + ",".join(sorted(element)) + "}" for element in pattern) + ">"


def forward_check(history: dict[str, Sequence], future: dict[str, Sequence], antecedent: Pattern,
                  consequent: frozenset, new_only: bool = False) -> dict:
    """Does 'antecedent before the cutoff' predict buying the consequent after it?

    Among customers with history before the cutoff and at least one invoice after it:
      hit rate  = share of those whose history contains the antecedent that buy the consequent after the cutoff
      base rate = share of all of them that buy the consequent after the cutoff
    new_only: only customers who never bought the consequent before the cutoff (the cross-selling case: does the
    antecedent predict a first purchase?).
    """
    active = [customer for customer in history if future.get(customer)]
    if new_only:
        active = [c for c in active if not any(consequent <= element for element in history[c])]
    buys = {customer: any(consequent <= element for element in future[customer]) for customer in active}
    matched = [customer for customer in active if contains(history[customer], antecedent)]
    base = sum(buys.values()) / len(active) if active else float("nan")
    hits = sum(buys[customer] for customer in matched)
    rate = hits / len(matched) if matched else float("nan")
    return {"active_customers": len(active), "antecedent_customers": len(matched), "forward_hits": hits,
            "forward_rate": rate, "base_rate": base, "forward_lift": rate / base if base else float("nan")}
