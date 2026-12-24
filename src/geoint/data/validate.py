"""Remove unusable images, split without geographic leakage, and report on data quality."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from geoint.data.common import (
    INTERIM,
    METADATA_SCHEMA,
    RAW,
    SPLITS,
    load_params,
    read_csv,
    write_csv,
)


def image_problem(path: Path, min_side: int) -> str | None:
    if not path.exists():
        return "missing_file"
    try:
        with Image.open(path) as image:
            image.load()
            if min(image.size) < min_side:
                return "too_small"
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        return "corrupted"
    return None


def label_problems(table: pd.DataFrame) -> pd.Series:
    """The first problem found in each row's labels, or None."""
    problems = pd.Series(None, index=table.index, dtype=object)
    problems[~table["country"].str.fullmatch(r"[A-Z]{2}")] = "invalid_country"
    on_earth = table["latitude"].between(-90, 90) & table["longitude"].between(-180, 180)
    # (0, 0) is in the Atlantic: it's what a missing GPS fix looks like.
    null_island = (table["latitude"] == 0) & (table["longitude"] == 0)
    problems[~on_earth | null_island] = "invalid_coordinates"
    return problems


def duplicated_content(table: pd.DataFrame, images: Path) -> pd.Series:
    """True for repeated files. The test copy is kept, so a test image is never trained on."""
    hashes = table["image_id"].map(
        lambda i: hashlib.sha256((images / f"{i}.jpg").read_bytes()).hexdigest()
    )
    test_first = table["official_split"].ne("test").sort_values(kind="stable").index
    return hashes.loc[test_first].duplicated().reindex(table.index)


def assign_splits(table: pd.DataFrame, share: float, cell_degrees: float, seed: int) -> pd.Series:
    """Keep the official test set, and move whole map cells from training to validation."""
    splits = table["official_split"].copy()
    training = table[splits == "train"]
    cells = (
        np.floor(training["latitude"] / cell_degrees).astype(int).astype(str)
        + "_"
        + np.floor(training["longitude"] / cell_degrees).astype(int).astype(str)
    )
    rng = np.random.default_rng(seed)
    validation_cells: set[str] = set()
    for _, country_cells in cells.groupby(training["country"]):
        target = share * len(country_cells)
        sizes = country_cells.value_counts().sort_index()
        # Cells on a border may already have been taken by the neighbouring country.
        taken = sum(size for cell, size in sizes.items() if cell in validation_cells)
        for cell in rng.permutation(sizes.index.to_numpy(dtype=object)):
            if cell in validation_cells:
                continue
            # Skip a cell that would overshoot by more than it helps.
            if taken + sizes[cell] / 2 <= target:
                validation_cells.add(cell)
                taken += sizes[cell]
    splits[cells.index[cells.isin(validation_cells)]] = "val"
    return splits


def shared_sequences(table: pd.DataFrame, splits: pd.Series) -> pd.Series:
    """True for training images from a drive that also appears in validation or test."""
    held_out = set(table.loc[splits != "train", "sequence"]) - {""}
    return (splits == "train") & table["sequence"].isin(held_out)


def main() -> None:
    params = load_params("validate")
    images = RAW / "images"
    table = read_csv(RAW / "metadata.csv")
    received = len(table)
    removed: dict[str, int] = {}

    def drop(problems: pd.Series) -> None:
        nonlocal table
        for reason, count in problems.value_counts().items():
            removed[reason] = removed.get(reason, 0) + int(count)
        table = table[problems.isna()]

    drop(label_problems(table))
    drop(
        table["image_id"].map(
            lambda i: image_problem(images / f"{i}.jpg", params["min_image_side"])
        )
    )
    drop(duplicated_content(table, images).map({True: "duplicate", False: None}))

    splits = assign_splits(
        table, params["validation_share"], params["cell_degrees"], params["seed"]
    )
    drop(shared_sequences(table, splits).map({True: "sequence_in_held_out_split", False: None}))

    metadata = METADATA_SCHEMA.validate(
        pd.DataFrame(
            {
                "image_id": table["image_id"],
                "image_path": "data/processed/images/" + table["image_id"] + ".jpg",
                "country": table["country"],
                "latitude": table["latitude"],
                "longitude": table["longitude"],
                "source": "osv5m",
                "license": "CC-BY-SA-4.0",
                "split": splits.loc[table.index],
            }
        )
    )
    INTERIM.mkdir(parents=True, exist_ok=True)
    write_csv(metadata, INTERIM / "metadata.csv")

    report = {
        "images_received": received,
        "images_kept": len(metadata),
        "removed": dict(sorted(removed.items())),
        "countries": int(metadata["country"].nunique()),
        "images_per_split": {s: int((metadata["split"] == s).sum()) for s in SPLITS},
    }
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    by_country = pd.crosstab(metadata["country"], metadata["split"])
    by_country = by_country.reindex(columns=SPLITS, fill_value=0).reset_index()
    write_csv(by_country, reports / "images_per_country.csv")
    (reports / "data_quality.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(f"Kept {len(metadata)} of {received} images, removed {removed or 'none'}")


if __name__ == "__main__":
    main()
