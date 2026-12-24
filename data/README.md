# Data

Everything here except this file is versioned by DVC, not Git.

| Folder | Content |
|---|---|
| `raw/` | Sampled images and their labels, as downloaded |
| `interim/` | Table of the images that passed validation, with their split |
| `processed/` | Resized images and the final `metadata.csv`, ready for training |

`dvc repro` or `dvc pull` creates the folders. Don't put a `.gitkeep` in them:
DVC refuses to track a folder that already contains files tracked by Git.
