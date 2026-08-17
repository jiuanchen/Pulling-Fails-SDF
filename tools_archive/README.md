# Tools Archive

This directory preserves legacy experiment scripts, evaluation utilities, and
visualization tools used for the paper.

These files are not part of the minimal runnable pipeline. They may require
adjustments for local data paths, external baseline implementations, and experiment
naming conventions.

The recommended pipeline entry points are located in `../scripts/`:

- `slice_mesh.py`
- `reconstruct_points.py`
- `downsample_cfps.py`
- `train_sdf.py`

## Directory Layout

- `batch_scripts/`: Compatibility entry points migrated from `Mycmd/*.sh` and
  adapted to the current layout:
  - `slice.sh DATASET_ROOT`
  - `train.sh DATASET_ROOT`
  - `reslice.sh DATASET_ROOT [METHOD ...]`
  - `evalue.sh DATASET_ROOT`
  - `compare.sh` requires `EXTERNAL_METHODS_DIR` to be configured first.
- `mycmd_tools/`: Utilities migrated from `Mycmd/tools/*.py`. Cleaned versions
  of the main pipeline tools are available in `../scripts/`.
- `evaluation/`: Batch metric computation and statistical summaries.
- `visualization/`: Paper figures and slice-interval experiment visualizations.
- `experiments/`: Temporary experiments, format conversion, and older
  reconstruction utilities.
- `legacy/`: Reserved for older scripts.
