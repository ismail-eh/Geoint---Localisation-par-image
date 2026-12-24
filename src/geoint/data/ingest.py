"""Download a country-balanced subset of OpenStreetView-5M into data/raw."""

import zipfile
from pathlib import Path, PurePosixPath

import pandas as pd
from huggingface_hub import hf_hub_download

from geoint.data.common import RAW, load_params, write_csv

SOURCE_COLUMNS = {
    "id": "image_id",
    "country": "country",
    "latitude": "latitude",
    "longitude": "longitude",
    "sequence": "sequence",
    "creator_username": "creator",
}


def index_images(archives: list[Path]) -> dict[str, tuple[Path, str]]:
    """Map each image id to the archive and member that hold it."""
    index = {}
    for archive in archives:
        with zipfile.ZipFile(archive) as z:
            for name in z.namelist():
                if name.lower().endswith((".jpg", ".jpeg", ".png")):
                    index[PurePosixPath(name).stem] = (archive, name)
    return index


def read_metadata(csv: Path, ids: set[str]) -> pd.DataFrame:
    """Read the rows for `ids`. The full training table has millions of rows, so go in chunks."""
    chunks = pd.read_csv(
        csv,
        usecols=list(SOURCE_COLUMNS),
        dtype={"id": str, "country": str, "sequence": str, "creator_username": str},
        keep_default_na=False,
        na_values={"latitude": [""], "longitude": [""]},
        chunksize=500_000,
    )
    table = pd.concat([chunk[chunk["id"].isin(ids)] for chunk in chunks], ignore_index=True)
    return table.rename(columns=SOURCE_COLUMNS)[list(SOURCE_COLUMNS.values())]


def choose_countries(train: pd.DataFrame, test: pd.DataFrame, params: dict) -> list[str]:
    """The required countries, then those with the most training images.

    Every country needs enough images for both training and testing.
    """
    train_counts = train["country"].value_counts()
    test_counts = test["country"].value_counts()
    enough_train = train_counts[train_counts >= params["train_images_per_country"]].index
    enough_test = test_counts[test_counts >= params["test_images_per_country"]].index
    eligible = train_counts[enough_train.intersection(enough_test)].drop("", errors="ignore")
    required = params["required_countries"]
    if missing := sorted(set(required) - set(eligible.index)):
        raise SystemExit(
            f"Not enough images for {', '.join(missing)}. "
            "Add shards or lower the counts in params.yaml."
        )
    ranked = sorted(
        eligible.index,
        key=lambda country: (country not in required, -eligible[country], country),
    )
    if len(ranked) < params["countries"]:
        raise SystemExit(
            f"Only {len(ranked)} countries have enough images, {params['countries']} wanted. "
            "Add shards or lower the counts in params.yaml."
        )
    return sorted(ranked[: params["countries"]])


def sample_per_country(
    table: pd.DataFrame, countries: list[str], count: int, seed: int
) -> pd.DataFrame:
    chosen = table[table["country"].isin(countries)].sort_values("image_id")
    return chosen.groupby("country").sample(n=count, random_state=seed)


def extract(table: pd.DataFrame, index: dict[str, tuple[Path, str]], folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    members: dict[Path, list[tuple[str, str]]] = {}
    for image_id in table["image_id"]:
        archive, name = index[image_id]
        members.setdefault(archive, []).append((image_id, name))
    for archive, wanted in members.items():
        with zipfile.ZipFile(archive) as z:
            for image_id, name in wanted:
                (folder / f"{image_id}.jpg").write_bytes(z.read(name))


def main() -> None:
    params = load_params("ingest")

    def download(filename: str) -> Path:
        print(f"Downloading {filename}", flush=True)
        return Path(
            hf_hub_download(
                params["repo"], filename, repo_type="dataset", revision=params["revision"]
            )
        )

    tables, indexes = {}, {}
    for split in ("train", "test"):
        archives = [download(f"images/{split}/{s}.zip") for s in params[f"{split}_shards"]]
        indexes[split] = index_images(archives)
        tables[split] = read_metadata(download(f"{split}.csv"), set(indexes[split]))
        print(f"{split}: {len(tables[split])} images available", flush=True)

    countries = choose_countries(tables["train"], tables["test"], params)
    selected = []
    for split, table in tables.items():
        count = params[f"{split}_images_per_country"]
        sample = sample_per_country(table, countries, count, params["seed"])
        extract(sample, indexes[split], RAW / "images")
        selected.append(sample.assign(official_split=split))

    metadata = pd.concat(selected).sort_values("image_id")
    write_csv(metadata, RAW / "metadata.csv")
    print(f"Saved {len(metadata)} images from {len(countries)} countries")


if __name__ == "__main__":
    main()
