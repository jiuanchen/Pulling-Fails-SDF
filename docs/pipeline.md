# Reconstruction Pipeline

## 1. Generate Slices

```bash
python scripts/slice_mesh.py --inputpath data/demo_case/object.stl
```

Outputs:

- `slices/images/*.png`
- `slices/meta.json`
- `slice2pointclouds/vertices.ply`
- `slice2pointclouds/vertices_sample.ply`

## 2. Reconstruct the Point Cloud

```bash
python scripts/reconstruct_points.py \
  --inputpath data/demo_case \
  --interval 8 \
  --jitter 0
```

Outputs:

- `slice2pointclouds/full.ply`
- `slice2pointclouds/edge_recons.ply`
- `slice2pointclouds/edge_recons_norm.ply`
- `slice2pointclouds/train_pos.ply`
- `slice2pointclouds/train_neg.ply`
- `slice2pointclouds/test_pos.ply`
- `slice2pointclouds/test_neg.ply`
- `slice2pointclouds/recons_params.json`

## 3. Sample Key Points

```bash
python scripts/downsample_cfps.py \
  --in_path data/demo_case/slice2pointclouds/full.ply \
  --out data/demo_case/slice2pointclouds/full_fa.ply
```

When `--injectlayer` is enabled, `full_fa.ply` is used as the key-point input.

## 4. Train the SDF Model

```bash
python scripts/train_sdf.py \
  --inputpath data/demo_case \
  --epoch 2000 \
  --useedge 0 \
  --ellipse 1 \
  --usesign 0 \
  --sdfjudge 1 \
  --usenegative 1 \
  --injectlayer 3 \
  --keyopt 1
```

The output directory name is derived automatically from the arguments. For
example:

```text
data/demo_case/out/sdf_e_io_j_n_full/
├── train_sdf.txt
└── visualresults/
    ├── sdf_e_io_j_n_full_00001000_0.ply
    └── ...
```

## Troubleshooting

- The current training implementation requires an NVIDIA GPU and does not
  support CPU-only execution.
- If the CUDA extension fails to compile, verify that
  `torch.cuda.is_available()` returns `True` and that the CUDA Toolkit and
  `ninja` are installed.
- If `reconstruct_points.py` reports `no masks found`, verify that
  `slices/images/` exists and contains `slice_*.png`.
- If too few valid slices remain, decrease `--interval`. The recommended demo
  settings are `--interval 8 --jitter 0`.
- If training cannot find `full.ply`, run `reconstruct_points.py` first.
