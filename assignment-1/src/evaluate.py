"""Per-field recall as defined in the assignment.

True  = extracted value exactly matches the label
False = mismatch or not extracted
Recall = True / (True + False)
"""
from __future__ import annotations

import pandas as pd

from .normalize import FIELDS, is_blank


def _canonical(value, lenient: bool) -> str:
    if is_blank(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0") and text[:-2].isdigit():  # pandas reads 6500 as 6500.0
        text = text[:-2]
    if lenient:
        text = " ".join(text.replace(".", ". ").replace(",", ", ").split()).casefold()
    return text


def field_matches(predicted, expected, lenient: bool = False) -> bool:
    return _canonical(predicted, lenient) == _canonical(expected, lenient)


def per_field_recall(predictions: pd.DataFrame, labels: pd.DataFrame, lenient: bool = False) -> pd.Series:
    merged = labels.merge(predictions, on="File Name", suffixes=("_true", "_pred"), how="left")
    scores = {}
    for field in FIELDS:
        hits = [field_matches(p, t, lenient) for p, t in zip(merged[f"{field}_pred"], merged[f"{field}_true"])]
        scores[field] = sum(hits) / len(hits) if hits else float("nan")
    return pd.Series(scores, name="recall")


def recall_table(predictions: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    table = pd.DataFrame(
        {
            "strict": per_field_recall(predictions, labels, lenient=False),
            "lenient (case/space-insensitive)": per_field_recall(predictions, labels, lenient=True),
        }
    )
    table.loc["Overall (mean)"] = table.mean()
    return table.round(3)
