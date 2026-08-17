#!/usr/bin/env python3
"""
Compute Dice coefficients between GT masks (``slices/images``) and **existing**
predicted masks (``new_slices/<stem>/images``).

Selective frame modes
---------------------
* ``all``           – use every slice (default)
* ``skip_first``     – ignore **index 0** slice, use 1…end
* ``nonempty``       – start from the first slice **after index 0** that is *not both empty*,
                       then include all remaining slices (even if later ones are empty)
* ``manual``         – start from a user‑specified frame index ``--start N``

Outputs per stem
----------------
* ``evalue/<stem>/dice.txt``      – per‑slice Dice list (after selection)
* ``evalue/<stem>/dice_std.txt``  – mean & std of selected slices

Example
-------
```bash
python dice_only.py \
    /path/to/dataset \
    --mode nonempty
```
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import imageio.v2 as imageio
import numpy as np

################################################################################
# Dice computation #############################################################
################################################################################

def _select_indices(total: int, mode: str, start_manual: int | None, nonempty_mask: List[bool]):
    if mode == "all":
        return list(range(total))
    if mode == "skip_first":
        return list(range(1, total))
    if mode == "nonempty":
        try:
            first = nonempty_mask.index(True, 1)  # start search from index 1
        except ValueError:
            return []  # all empty → return empty list
        return list(range(first, total))
    if mode == "manual":
        if start_manual is None or start_manual < 0 or start_manual >= total:
            raise ValueError("--start must be within [0, num_slices) for manual mode")
        return list(range(start_manual, total))
    raise ValueError(f"Unknown mode {mode}")


def compute_dice_folder(
    gt_dir: Path,
    pred_dir: Path,
    out_dir: Path,
    mode: str = "all",
    start_manual: int | None = None,
    interval: int = 1,
):
    if not pred_dir.is_dir():
        print(f"[WARN] {pred_dir} not found – skipped")
        return

    exts = (".png", ".jpg", ".bmp", ".tif")
    gts = sorted(f for f in os.listdir(gt_dir) if f.lower().endswith(exts))
    preds = sorted(f for f in os.listdir(pred_dir) if f.lower().endswith(exts))
    if len(gts) != len(preds):
        print(f"[WARN] GT={len(gts)} Pred={len(preds)} mismatch – skipped {pred_dir}")
        return

    dices: List[float] = []
    nonempty_flags: List[bool] = []  # True if not both empty

    # pre-compute dice/all flags so we can decide selection for modes
    for fg, fp in zip(gts, preds):
        m1 = imageio.imread(gt_dir / fg) > 0
        m2 = imageio.imread(pred_dir / fp) > 0
        both_empty = (not m1.any()) and (not m2.any())
        nonempty_flags.append(not both_empty)
        if both_empty:
            d = 1.0
        elif not m1.any() or not m2.any():
            d = 0.0
        else:
            d = 2 * np.logical_and(m1, m2).sum() / (m1.sum() + m2.sum())
        dices.append(float(d))

    total = len(dices)
    selected_idx = _select_indices(total, mode, start_manual, nonempty_flags)
    selected_idx = [i for i in selected_idx if i % interval == 0]
    if not selected_idx:
        print(f"[WARN] no slices selected for {pred_dir} (mode={mode})")
        return

    arr = np.asarray([dices[i] for i in selected_idx], float)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "dice.txt").write_text(
        "\n".join(f"{dices[i]:.6f}" for i in selected_idx), encoding="utf-8"
    )
    (out_dir / "dice_std.txt").write_text(
        f"mean={arr.mean():.6f}\nstd={arr.std():.6f}\n", encoding="utf-8"
    )
    print(
        f"[DICE] {pred_dir.parent.name}: slices={len(arr)} mean={arr.mean():.4f} std={arr.std():.4f}"
    )

################################################################################
# Helpers to find stems #########################################################
################################################################################

def latest_ply(vis_dir: Path):
    plys = sorted(vis_dir.glob("*.ply"))
    return plys[-1] if plys else None


def collect_stems(root: Path):
    stems = []
    for run in sorted((root / "out").iterdir()):
        vis = run / "visualresults"
        if not vis.is_dir():
            continue
        ply = latest_ply(vis)
        if ply:
            stems.append(ply.stem)
    return stems

################################################################################
# Main #########################################################################
################################################################################

def main():
    parser = argparse.ArgumentParser(description="Compute Dice for existing slices")
    parser.add_argument("--root", default='./data/longspine', help="dataset root directory")
    parser.add_argument(
        "--mode",
        choices=["all", "skip_first", "nonempty", "manual"],
        default="all",
        help="slice selection mode",
    )
    parser.add_argument("--start", type=int, default=28, help="manual start index when --mode manual")
    parser.add_argument("--interval", type=int, default=1, help="sub‑sampling interval")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    gt_dir = root / "slices" / "images"
    if not gt_dir.is_dir():
        raise FileNotFoundError(f"GT directory {gt_dir} not found")

    stems = collect_stems(root)
    if not stems:
        print("[INFO] No .ply found under out/ – nothing to do")
        return

    for stem in stems:
        pred_dir = root / "new_slices" / stem / "images"
        eval_dir = root / "evalue" / stem
        compute_dice_folder(gt_dir, pred_dir, eval_dir, args.mode, args.start, args.interval)

if __name__ == "__main__":
    main()
