# Data Format

## Starting from a Mesh

Use a separate directory for each sample:

```text
data/demo_case/
└── object.ply
```

Run:

```bash
python scripts/slice_mesh.py --inputpath data/demo_case/object.ply
```

This generates:

```text
data/demo_case/
├── slices/
│   ├── images/
│   │   ├── slice_000.png
│   │   └── ...
│   └── meta.json
└── slice2pointclouds/
    ├── vertices.ply
    └── vertices_sample.ply
```

## Starting from Existing Slices

If mask slices are already available, prepare:

```text
data/my_case/
└── slices/
    ├── images/
    │   ├── slice_000.png
    │   ├── slice_001.png
    │   └── ...
    └── meta.json
```

Masks in `images/` use nonzero pixels for the foreground.

## `meta.json` Fields

`scripts/reconstruct_points.py --posetype meta` requires the following fields:

```json
{
  "pixel_spacing": 0.01,
  "slice_spacing": 0.01,
  "image_size": [512, 512],
  "bbox_min": [-1.0, -1.0, -1.0],
  "long_axis": 2,
  "plane_axis": [0, 1]
}
```

- `pixel_spacing`: Physical distance represented by one pixel in the slice
  plane.
- `slice_spacing`: Distance between adjacent slices.
- `image_size`: Mask dimensions as `[height, width]`.
- `bbox_min`: Minimum point of the original 3D bounding box.
- `long_axis`: Slice-normal axis; one of `0`, `1`, or `2`.
- `plane_axis`: The two coordinate axes spanning the slice plane.

When slices are generated from a mesh with `scripts/slice_mesh.py`, these fields
are written automatically.
