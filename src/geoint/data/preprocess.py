"""Write model-ready images: upright RGB JPEGs of limited size, without embedded metadata."""

from pathlib import Path

from PIL import Image, ImageOps

from geoint.data.common import INTERIM, PROCESSED, RAW, load_params, read_csv, write_csv


def preprocess_image(source: Path, target: Path, max_side: int, quality: int) -> None:
    with Image.open(source) as image:
        # Copying only the pixels drops EXIF, so GPS tags can't leak the answer to a model.
        upright = ImageOps.exif_transpose(image).convert("RGB")
    upright.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    clean = Image.new("RGB", upright.size)
    clean.paste(upright)
    clean.save(target, "JPEG", quality=quality)


def main() -> None:
    params = load_params("preprocess")
    metadata = read_csv(INTERIM / "metadata.csv")
    (PROCESSED / "images").mkdir(parents=True, exist_ok=True)
    for image_id, image_path in zip(metadata["image_id"], metadata["image_path"], strict=True):
        preprocess_image(
            RAW / "images" / f"{image_id}.jpg",
            Path(image_path),
            params["max_side"],
            params["jpeg_quality"],
        )
    write_csv(metadata, PROCESSED / "metadata.csv")
    print(f"Processed {len(metadata)} images")


if __name__ == "__main__":
    main()
