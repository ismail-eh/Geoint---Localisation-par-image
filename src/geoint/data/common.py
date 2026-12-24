"""Paths, the metadata contract, and file helpers shared by the data stages."""

from pathlib import Path

import pandas as pd
import pandera.pandas as pa
import yaml

RAW = Path("data/raw")
INTERIM = Path("data/interim")
PROCESSED = Path("data/processed")

SPLITS = ["train", "val", "test"]

# The columns agreed between the data and serving sides of the project.
METADATA_SCHEMA = pa.DataFrameSchema(
    {
        "image_id": pa.Column(str, unique=True),
        "image_path": pa.Column(str, unique=True),
        "country": pa.Column(str, pa.Check.str_matches(r"^[A-Z]{2}$")),
        "latitude": pa.Column(float, pa.Check.in_range(-90, 90)),
        "longitude": pa.Column(float, pa.Check.in_range(-180, 180)),
        "source": pa.Column(str),
        "license": pa.Column(str),
        "split": pa.Column(str, pa.Check.isin(SPLITS)),
    },
    strict=True,
)


def load_params(stage: str) -> dict:
    return yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))[stage]


def read_csv(path: Path) -> pd.DataFrame:
    # keep_default_na: otherwise pandas reads Namibia's code, "NA", as a missing value.
    text = {"image_id": str, "country": str, "sequence": str, "creator": str}
    return pd.read_csv(
        path, dtype=text, keep_default_na=False, na_values={"latitude": [""], "longitude": [""]}
    )


def write_csv(table: pd.DataFrame, path: Path) -> None:
    # Fixed line endings, so Windows and Linux produce the same DVC hash.
    table.to_csv(path, index=False, lineterminator="\n")
