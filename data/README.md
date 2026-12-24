# Data

Everything here except this file is versioned by DVC, not Git.

| Folder | Content |
|---|---|
| `raw/` | Images and labels as downloaded, never edited |
| `interim/` | Intermediate results between pipeline stages |
| `processed/` | Cleaned data, ready for feature extraction and training |
| `metadata/` | Tables that describe the images |

The folders appear when data is added or pulled. Don't put a `.gitkeep` in them:
DVC refuses to track a folder that already contains files tracked by Git.
