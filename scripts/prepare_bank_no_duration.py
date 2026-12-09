"""Create a separate Bank dataset copy that excludes post-call duration."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "bank"
TARGET = ROOT / "data" / "bank_no_duration"
FEATURE = "duration"


def main() -> None:
    if not (SOURCE / "info.json").is_file():
        raise FileNotFoundError("Prepare the standard Bank dataset first.")
    TARGET.mkdir(parents=True, exist_ok=True)
    info = json.loads((SOURCE / "info.json").read_text(encoding="utf-8"))
    old_columns = list(info["column_names"])
    if FEATURE not in old_columns:
        raise ValueError(f"Bank metadata has no {FEATURE!r} feature to exclude.")
    drop_index = old_columns.index(FEATURE)

    num_indices = list(info["num_col_idx"])
    if drop_index not in num_indices:
        raise ValueError(f"{FEATURE!r} is not registered as numerical.")
    num_position = num_indices.index(drop_index)
    columns = [column for column in old_columns if column != FEATURE]
    info["name"] = TARGET.name
    info["column_names"] = columns
    # Keep the standard Bank raw input path as provenance for this processed copy.
    info["column_info"].pop(FEATURE)
    info["column_domain"].pop(FEATURE, None)
    info["num_min"].pop(FEATURE, None)
    info["num_max"].pop(FEATURE, None)
    info["input_col_order"] = [
        column for column in info["input_col_order"] if column != FEATURE
    ]
    info["num_col_idx"] = [columns.index(info["idx_name_mapping"][str(index)])
                           for index in num_indices if index != drop_index]
    info["cat_col_idx"] = [
        columns.index(info["idx_name_mapping"][str(index)])
        for index in info["cat_col_idx"]
    ]
    info["target_col_idx"] = [columns.index(info["target_col"])]

    info["idx_name_mapping"] = {str(index): column for index, column in enumerate(columns)}

    metadata = {}
    for index in info["num_col_idx"]:
        metadata[str(index)] = {
            "sdtype": "numerical",
            "computer_representation": "Float",
        }
    for index in info["cat_col_idx"] + info["target_col_idx"]:
        metadata[str(index)] = {"sdtype": "categorical"}
    info["metadata"] = {"columns": metadata}
    # The processed table has numerical columns first, categorical columns
    # next, and the target last. Rebuild the original-to-encoded index map.
    info["idx_mapping"] = {
        str(original_index): encoded_index
        for encoded_index, original_index in enumerate(
            info["num_col_idx"] + info["cat_col_idx"] + info["target_col_idx"]
        )
    }
    info["inverse_idx_mapping"] = {
        str(encoded_index): int(original_index)
        for original_index, encoded_index in info["idx_mapping"].items()
    }

    for split in ("train", "test"):
        table = pd.read_csv(SOURCE / f"{split}.csv").drop(columns=[FEATURE])
        table.to_csv(TARGET / f"{split}.csv", index=False)
        numerical = np.load(SOURCE / f"X_num_{split}.npy")
        np.save(
            TARGET / f"X_num_{split}.npy",
            np.delete(numerical, num_position, axis=1),
        )
        for prefix in ("X_cat", "y"):
            array = np.load(SOURCE / f"{prefix}_{split}.npy", allow_pickle=True)
            np.save(TARGET / f"{prefix}_{split}.npy", array)

    info["train_num"] = len(pd.read_csv(TARGET / "train.csv"))
    info["test_num"] = len(pd.read_csv(TARGET / "test.csv"))
    (TARGET / "info.json").write_text(
        json.dumps(info, indent=2), encoding="utf-8"
    )
    print(
        f"Prepared {info['train_num']} train and {info['test_num']} test rows; "
        f"{len(info['num_col_idx'])} numerical and {len(info['cat_col_idx'])} categorical features."
    )


if __name__ == "__main__":
    main()
