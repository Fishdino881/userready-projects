"""Run metadata extraction over a data split and score it.

    python predict.py --split test --method llm
    python predict.py --split train --method qa
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from src.evaluate import recall_table
from src.extractors import FewShotExample, LLMExtractor, QAExtractor
from src.loaders import find_document, load_text
from src.normalize import FIELDS

ROOT = Path(__file__).parent
DATA = ROOT / "data"
OUTPUTS = ROOT / "outputs"

# Training documents shown to the LLM as worked examples (one .docx, one scanned .png).
# They are excluded when scoring the train split, and never come from the test set.
FEW_SHOT_DOCS = ["50070534-RENTAL-AGREEMENT", "36199312-Rental-Agreement"]


def read_labels(split: str) -> pd.DataFrame:
    labels = pd.read_csv(DATA / f"{split}.csv", dtype=str)
    labels["File Name"] = labels["File Name"].str.strip()
    return labels


def locate(stem: str, split: str) -> Path:
    # 24158401 is listed in train.csv but its file only exists in test/.
    for folder in (DATA / split, DATA / "train", DATA / "test"):
        try:
            return find_document(folder, stem)
        except FileNotFoundError:
            continue
    raise FileNotFoundError(stem)


def few_shot_examples() -> list[FewShotExample]:
    train = read_labels("train").set_index("File Name")
    return [FewShotExample(load_text(locate(stem, "train")), train.loc[stem].to_dict()) for stem in FEW_SHOT_DOCS]


def build_extractor(method: str):
    if method == "llm":
        return LLMExtractor(examples=few_shot_examples())
    if method == "qa":
        return QAExtractor()
    raise ValueError(method)


def run(split: str, method: str, extractor=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    labels = read_labels(split)
    if split == "train":
        labels = labels[~labels["File Name"].isin(FEW_SHOT_DOCS)].reset_index(drop=True)
    extractor = extractor or build_extractor(method)

    rows = []
    for stem in labels["File Name"]:
        started = time.time()
        fields = extractor.extract(load_text(locate(stem, split)))
        rows.append({"File Name": stem, **fields})
        print(f"  {stem:<65} {time.time() - started:5.1f}s")
    predictions = pd.DataFrame(rows, columns=["File Name", *FIELDS])

    OUTPUTS.mkdir(exist_ok=True)
    predictions.to_csv(OUTPUTS / f"predictions_{split}_{method}.csv", index=False)
    table = recall_table(predictions, labels)
    table.to_csv(OUTPUTS / f"recall_{split}_{method}.csv")
    return predictions, table


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=["train", "test"], default="test")
    parser.add_argument("--method", choices=["llm", "qa"], default="llm")
    args = parser.parse_args()

    predictions, table = run(args.split, args.method)
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_colwidth", 40):
        print("\nPredictions:\n", predictions.to_string(index=False))
        print(f"\nPer-field recall ({args.split}, {args.method}):\n", table.to_string())


if __name__ == "__main__":
    main()
