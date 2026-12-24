# GeoINT: AI-powered image geolocation

GeoINT estimates where a photo was taken from what is visible in it. It is a university
MLOps project by Ismail (data and machine learning) and Ilyass (MLOps, DevOps and application).

## Status

| Part | State |
|---|---|
| Python environment (uv, Ruff, Pytest) | Working |
| Object storage (MinIO API, Docker Compose) | Working |
| Data versioning (DVC, stored in MinIO) | Working |
| Data pipeline: ingest, validate, preprocess | Working |
| Feature extraction, training, evaluation | Planned |
| MLflow, FastAPI, Streamlit, CI/CD, monitoring | Planned |

## How data versioning works

```text
   Git  ------------------>  GitHub       code + small .dvc pointer files
   DVC  ------------------>  MinIO        images, datasets, models
```

`dvc add` replaces a large file with a small pointer that Git can track. `dvc push` sends the
real data to MinIO, and `dvc pull` brings back the version that the current Git commit points to.

For an interactive introduction, download the two pages in `docs/` and open them in a browser.

## Setup

You need [Git](https://git-scm.com/downloads), [uv](https://docs.astral.sh/uv/getting-started/installation/)
and, on the computer that hosts the storage, [Docker Desktop](https://docs.docker.com/desktop/).
The commands below are for PowerShell, from the root of the repository.

### 1. Install the Python environment

```powershell
uv sync
```

uv installs the right Python version and the exact package versions from `uv.lock`.

### 2. Start the storage (host only)

```powershell
Copy-Item .env.example .env
notepad .env          # replace both "change-me" passwords
docker compose up -d
docker compose logs minio-init
```

The last line of the log should start with `MinIO is ready`. The web console is at
http://localhost:9001; sign in with `MINIO_ROOT_USER` and `MINIO_ROOT_PASSWORD`.

### 3. Give DVC its credentials (everyone)

Use the `DVC_ACCESS_KEY_ID` and `DVC_SECRET_ACCESS_KEY` values from the host's `.env`:

```powershell
uv run dvc remote modify --local minio access_key_id "<DVC_ACCESS_KEY_ID>"
uv run dvc remote modify --local minio secret_access_key "<DVC_SECRET_ACCESS_KEY>"
```

`--local` writes to `.dvc/config.local`, which Git ignores. Never run these without `--local`.

### 4. Check that it works

```powershell
uv run pytest
```

One test pushes a small random file to the storage, moves the local copy away, pulls it back and
compares the two. It is skipped if step 3 has not been done. The others run the data pipeline on
small synthetic images.

### 5. Get the data

If someone has already pushed the data to the storage you use, download it:

```powershell
uv run dvc pull
```

If the storage is new and empty, build the data yourself, then push it:

```powershell
uv run dvc repro
uv run dvc push
```

Building downloads about 10 GB from Hugging Face, once, and keeps it in your user cache.

## Data pipeline

`uv run dvc repro` runs the stages in `dvc.yaml`, and skips those whose inputs haven't changed.
The settings are in `params.yaml`.

| Stage | What it does | Output |
|---|---|---|
| `ingest` | Takes the same number of images for each country from part of OpenStreetView-5M | `data/raw` |
| `validate` | Removes corrupted, tiny and duplicate images and bad labels, then makes the splits | `data/interim`, `reports/` |
| `preprocess` | Resizes the images, converts them to RGB and removes EXIF, including GPS tags | `data/processed` |

The current dataset has 12,993 images from 26 countries: 9,073 for training, 1,970 for validation
and 1,950 for testing.

- The test images come from the dataset's own test set.
- Validation is cut from the training images by map cells of 0.5 degrees, so nearby photos stay
  on the same side. Training images from a drive that also appears in validation or test are removed.
- Morocco is always included. The other countries are the ones with the most images in the
  downloaded part of the dataset. To cover more countries, add shards in `params.yaml`; each is
  about 2.5 GB.

`data/processed/metadata.csv` has one row per image: `image_id`, `image_path`, `country`,
`latitude`, `longitude`, `source`, `license` and `split`. The coordinates are labels, so don't give
them to a model as inputs.

The images come from [OpenStreetView-5M](https://huggingface.co/datasets/osv5m/osv5m), licensed
CC BY-SA 4.0. `data/raw/metadata.csv` keeps the name of each photo's author for attribution.

## Sharing the storage between two computers

One person hosts MinIO and the other connects to it. Two separate local MinIO servers would not
share any data. The traffic is plain HTTP, so use a private VPN such as
[Tailscale](https://tailscale.com/download), and don't open the port on your router.

1. Both people install the VPN and join the same private network.
2. The host sets `MINIO_BIND_ADDRESS` in `.env` to their VPN address, then runs `docker compose up -d`.
3. Both people, the host included, point DVC at that address:

   ```powershell
   uv run dvc remote modify --local minio endpointurl http://<host VPN address>:9000
   ```

4. The host sends the two `DVC_` values privately, never through GitHub.

The host's computer must be on, with Docker running, whenever someone pushes or pulls.

## Daily use

Change a setting or a script, then save the new version of the data:

```powershell
uv run dvc repro
git add dvc.lock params.yaml reports
git commit -m "data: describe the change"
uv run dvc push
git push
```

On Windows, Git may show `dvc.lock` as modified after `dvc repro` even if the data is the same,
because DVC writes Windows line endings. `git add dvc.lock` clears it.

Get the data that matches the current commit:

```powershell
git pull
uv run dvc pull
```

Stop the storage with `docker compose down`. The data stays in a Docker volume.
`docker compose down -v` deletes that volume, and with it everything pushed so far.

## Code checks

```powershell
uv run ruff check .
uv run ruff format .
```
