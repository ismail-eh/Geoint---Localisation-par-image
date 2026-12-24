"""Runs the three data stages on a small synthetic dataset, without any download."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from geoint.data import ingest, preprocess, validate
from geoint.data.common import METADATA_SCHEMA, read_csv

# "NA" is Namibia: pandas reads it as a missing value unless told otherwise.
CENTRES = {"FR": (46.0, 2.0), "MA": (32.0, -6.0), "NA": (-22.0, 17.0)}
PARAMS = {
    "ingest": {
        "repo": "fake",
        "revision": "main",
        "train_shards": ["00"],
        "test_shards": ["00"],
        "countries": 3,
        "required_countries": ["MA"],
        "train_images_per_country": 40,
        "test_images_per_country": 8,
        "seed": 1,
    },
    "validate": {
        "min_image_side": 50,
        "validation_share": 0.2,
        "cell_degrees": 0.5,
        "seed": 1,
    },
    "preprocess": {"max_side": 64, "jpeg_quality": 90},
}


def make_source(folder, split, per_country, rng):
    """Write one shard and its table in the layout of OpenStreetView-5M."""
    rows = []
    (folder / "images" / split).mkdir(parents=True)
    with zipfile.ZipFile(folder / "images" / split / "00.zip", "w") as archive:
        for country, (lat, lon) in CENTRES.items():
            for n in range(per_country):
                image_id = f"{split}{country}{n}"
                picture = folder / "picture.jpg"
                pixels = rng.integers(0, 255, (80, 120, 3), dtype=np.uint8)
                exif = Image.Exif()
                exif[0x8825] = {1: "N", 2: (46.0, 0.0, 0.0)}
                Image.fromarray(pixels).save(picture, exif=exif)
                archive.write(picture, f"00/{image_id}.jpg")
                rows.append(
                    {
                        "id": image_id,
                        "country": country,
                        "latitude": lat + rng.uniform(-3, 3),
                        "longitude": lon + rng.uniform(-3, 3),
                        "sequence": f"{split}{country}{n // 2}",
                        "creator_username": "someone",
                        "city": "not needed",
                    }
                )
    pd.DataFrame(rows).to_csv(folder / f"{split}.csv", index=False)


@pytest.fixture
def project(tmp_path, monkeypatch):
    source = tmp_path / "source"
    rng = np.random.default_rng(0)
    make_source(source, "train", 45, rng)
    make_source(source, "test", 10, rng)
    monkeypatch.setattr(ingest, "hf_hub_download", lambda repo, name, **_: str(source / name))
    monkeypatch.chdir(tmp_path)
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(PARAMS))
    ingest.main()
    return tmp_path


def test_ingest_balances_countries(project):
    raw = read_csv(project / "data/raw/metadata.csv")
    counts = raw.groupby(["country", "official_split"]).size().unstack()
    assert set(counts.index) == {"FR", "MA", "NA"}
    assert (counts["train"] == 40).all()
    assert (counts["test"] == 8).all()
    assert len(list((project / "data/raw/images").iterdir())) == len(raw)


def test_ingest_explains_when_countries_run_out(project):
    params = PARAMS["ingest"] | {"countries": 4}
    raw = read_csv(project / "data/raw/metadata.csv")
    with pytest.raises(SystemExit, match="Only 3 countries"):
        ingest.choose_countries(raw, raw, params | {"test_images_per_country": 1})


def test_required_countries_come_first():
    train = pd.DataFrame({"country": ["FR"] * 9 + ["ES"] * 8 + ["MA"] * 5 + ["PT"] * 2})
    params = {"train_images_per_country": 4, "test_images_per_country": 4, "countries": 2}
    choose = ingest.choose_countries
    assert choose(train, train, params | {"required_countries": ["MA"]}) == ["FR", "MA"]
    with pytest.raises(SystemExit, match="Not enough images for PT"):
        choose(train, train, params | {"required_countries": ["PT"]})


def test_validate_removes_bad_rows(project):
    raw = read_csv(project / "data/raw/metadata.csv")
    images = project / "data/raw/images"
    train = raw.index[raw["official_split"] == "train"]
    test_id = raw.loc[raw["official_split"] == "test", "image_id"].iloc[0]
    corrupted, copy, tiny, missing = raw.loc[train[:4], "image_id"]
    (images / f"{corrupted}.jpg").write_bytes(b"not an image")
    (images / f"{copy}.jpg").write_bytes((images / f"{test_id}.jpg").read_bytes())
    Image.new("RGB", (10, 10)).save(images / f"{tiny}.jpg")
    (images / f"{missing}.jpg").unlink()
    raw.loc[train[4], "latitude"] = 95.0
    raw.loc[train[5], "country"] = ""
    raw.to_csv(project / "data/raw/metadata.csv", index=False)

    validate.main()

    report = json.loads((project / "reports/data_quality.json").read_text())
    expected = {
        "corrupted": 1,
        "duplicate": 1,
        "too_small": 1,
        "missing_file": 1,
        "invalid_coordinates": 1,
        "invalid_country": 1,
    }
    assert expected.items() <= report["removed"].items()
    kept = read_csv(project / "data/interim/metadata.csv")
    assert report["images_kept"] == len(kept) == len(raw) - sum(report["removed"].values())
    assert test_id in set(kept["image_id"])
    assert not {corrupted, copy, tiny, missing} & set(kept["image_id"])


def test_splits_do_not_leak(project):
    validate.main()
    raw = read_csv(project / "data/raw/metadata.csv").set_index("image_id")
    kept = METADATA_SCHEMA.validate(read_csv(project / "data/interim/metadata.csv"))
    kept = kept.assign(sequence=raw.loc[kept["image_id"], "sequence"].to_numpy())

    official = raw.loc[kept["image_id"], "official_split"].to_numpy()
    assert ((kept["split"] == "test") == (official == "test")).all()

    cells = np.floor(kept[["latitude", "longitude"]] / 0.5).apply(tuple, axis=1)
    train, val = kept["split"] == "train", kept["split"] == "val"
    assert val.sum() > 0
    assert not set(cells[train]) & set(cells[val])
    assert not set(kept.loc[train, "sequence"]) & set(kept.loc[~train, "sequence"])


def test_preprocess_limits_size_and_strips_exif(project):
    validate.main()
    preprocess.main()
    metadata = read_csv(project / "data/processed/metadata.csv")
    assert len(metadata) > 0
    for path in metadata["image_path"]:
        with Image.open(project / path) as image:
            assert image.size == (64, 43)
            assert image.mode == "RGB"
            assert not image.getexif()
