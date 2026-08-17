
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Iterable, List, Tuple

import imageio.v2 as imageio
import numpy as np
import trimesh
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union, polygonize
from skimage import draw

from shapely.geometry import Polygon, MultiPolygon, LineString
from shapely.ops import polygonize, unary_union


def load_mesh(path: Path | str) -> trimesh.Trimesh:
    """Load a mesh and ensure it is a triangular surface."""
    mesh = trimesh.load_mesh(str(path), process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError(f"{path} 不是单一三角面片 (Trimesh) 对象")
    return mesh



def extract_polygons(section,
                     plane_axes,
                     pixel_spacing,
                     buffer_ratio=0.0):

    # 修改这里：to_planar() -> to_2D()
    sec2d, T = section.to_2D()          # Path2D 及 4×4 变换矩阵
    polys2d  = sec2d.polygons_full      # list[Polygon] with holes

    # 如果没有闭合环且要求粘合，再走一次 buffer + polygonize
    if not polys2d and buffer_ratio > 0:
        lines = [LineString(seg[:, plane_axes]) for seg in section.discrete]
        geom  = unary_union(lines).buffer(buffer_ratio * pixel_spacing,
                                          join_style=2, cap_style=2)
        polys2d = list(polygonize(geom))

    if not polys2d:
        return None

    def planar2world(coords_uv):
        n   = coords_uv.shape[0]
        hom = np.column_stack([coords_uv, np.zeros((n,1)), np.ones((n,1))])
        return (T @ hom.T).T[:, :3]                # (N,3)

    polys_world = []
    for poly in polys2d:
        # 外环
        shell_w = planar2world(np.asarray(poly.exterior.coords))[:, plane_axes]
        # 内洞
        holes_w = [planar2world(np.asarray(h.coords))[:, plane_axes]
                   for h in poly.interiors]
        polys_world.append(Polygon(shell_w, holes_w))

    return MultiPolygon(polys_world)


def rasterise_polygon(
    poly,
    mask: np.ndarray,
    plane_min: np.ndarray,
    pixel_spacing: float,
):
    """Fill *poly* (already on slice plane) into 2‑D *mask*."""

    def world_to_pixel(xy: np.ndarray) -> np.ndarray:
        return np.column_stack(
            [
                (xy[:, 0] - plane_min[0]) / pixel_spacing,
                (xy[:, 1] - plane_min[1]) / pixel_spacing,
            ]
        )

    geoms: Iterable[Polygon] = [poly] if isinstance(poly, Polygon) else poly.geoms
    for p in geoms:
        if p.is_empty:
            continue
        # exterior
        ext = world_to_pixel(np.asarray(p.exterior.coords))
        rr, cc = draw.polygon(ext[:, 1], ext[:, 0], mask.shape)
        mask[rr, cc] = 1
        # holes
        for interior in p.interiors:
            hole = world_to_pixel(np.asarray(interior.coords))
            rr, cc = draw.polygon(hole[:, 1], hole[:, 0], mask.shape)
            mask[rr, cc] = 0


def process_slices(
    mesh: trimesh.Trimesh,
    long_axis: int,
    plane_axes: Tuple[int, int],
    bbox_min: np.ndarray,
    slice_positions: np.ndarray,
    res: Tuple[int, int],
    pixel_spacing: float,
    output_dir: Path,
):
    res_h, res_w = res
    out_img_dir = output_dir / "images"
    out_img_dir.mkdir(parents=True, exist_ok=True)

    plane_min_subset = bbox_min[list(plane_axes)]
    for idx, pos in enumerate(slice_positions):
        mask = np.zeros((res_h, res_w), dtype=np.uint8)

        origin = np.zeros(3, dtype=float)
        origin[long_axis] = pos
        normal = np.zeros(3, dtype=float)
        normal[long_axis] = 1.0

        section = mesh.section(plane_origin=origin, plane_normal=normal)
        if section:
            uni = extract_polygons(section, plane_axes, pixel_spacing)
            if uni:
                rasterise_polygon(uni, mask, plane_min_subset, pixel_spacing)

        imageio.imwrite(out_img_dir / f"slice_{idx:03d}.png", mask * 255)



def slice_by_meta(mesh: trimesh.Trimesh, meta_cfg: dict, out_dir: Path):
    long_axis: int = meta_cfg["long_axis"]
    plane_axes: Tuple[int, int] = tuple(meta_cfg["plane_axis"])
    pixel_spacing: float = meta_cfg["pixel_spacing"]
    res_h, res_w = meta_cfg["image_size"]
    slice_spacing: float = meta_cfg["slice_spacing"]
    num_slices: int = meta_cfg["actual_num_slices"]
    bbox_min = np.asarray(meta_cfg["bbox_min"], dtype=float)

    start = bbox_min[long_axis]
    positions = start + slice_spacing * np.arange(num_slices)

    process_slices(
        mesh,
        long_axis,
        plane_axes,
        bbox_min,
        positions,
        (res_h, res_w),
        pixel_spacing,
        out_dir,
    )



def find_latest_ply(visual_dir: Path) -> Path | None:
    """Return the lexicographically *last* .ply file or *None* if not found."""
    plys = sorted(visual_dir.glob("*.ply"))
    return plys[-1] if plys else None


def collect_targets(root_dir, whitelist = None):
    targets = []
    allow = set(whitelist) if whitelist else None

    for sub in sorted((root_dir / "out").iterdir()):
        if not sub.is_dir():
            continue

        if allow is not None and sub.name not in allow:
            continue

        vis = sub / "visualresults"
        if not vis.is_dir():
            continue
        ply = find_latest_ply(vis)
        if ply is None:
            print(f"[WARN] {vis} 无 .ply, 跳过")
            continue
        out_dir = root_dir / "new_slices" / ply.stem
        targets.append((ply, out_dir))
    return targets


def main():
    ap = argparse.ArgumentParser(description="批量按 meta.json 切片最新 .ply")
    ap.add_argument("--root", default='./data/longspine', help="数据集根目录，如 ./a")
    ap.add_argument( "--whitelist", nargs="+", default=['StEiK'],  help="只处理 root/out 下这些子目录名（空则处理全部）"
)
    args = ap.parse_args()
    # whitelist = ['DiGS', 'StEiK', 'neuralpull_edge', 'sdf_full','sdf_e_full', 'sdf_e_j_n_full', 'sdf_e_n_full', 'sdf_e_io_j_n_full']
    # ['sdf_e_edge', 'sdf_e_full', 'sdf_e_io_edge', 'sdf_e_io_full', 'sdf_e_io_j_n_full', 'sdf_e_io_n_full',  'sdf_e_j_n_full', 'sdf_e_n_full', 'sdf_edge', 'sdf_full', 'sdf_io_full']
    whitelist = args.whitelist
    root = Path(args.root).expanduser().resolve()
    assert root.is_dir(), f"{root} 不是目录"

    meta_path = root / "slices" / "meta.json"
    recons_path = root / "slice2pointclouds" / "recons_params.json"

    if not meta_path.exists():
        raise FileNotFoundError(f"找不到 {meta_path}")
    if not recons_path.exists():
        raise FileNotFoundError(f"找不到 {recons_path}")

    with open(meta_path, "r", encoding="utf-8") as f:
        meta_cfg = json.load(f)

    with open(recons_path, "r", encoding="utf-8") as f:
        rc = json.load(f)
        # center = np.asarray(rc["normalize_center"], dtype=float)
        # scale = float(rc["normalize_scale"])

        center = np.asarray(rc.get("normalize_center", [0.0, 0.0, 0.0]), dtype=float)
        scale = float(rc.get("normalize_scale", 1.0))

    targets = collect_targets(root, whitelist)
    if not targets:
        print("[INFO] 未找到任何待处理的 .ply 文件")
        return

    for ply_path, out_dir in targets:
        print(f"\n[INFO] 处理 {ply_path.relative_to(root)} → {out_dir.relative_to(root)}")
        mesh = load_mesh(ply_path)

        mesh.vertices = mesh.vertices * scale + center
        slice_by_meta(mesh, meta_cfg, out_dir)
        print("[OK] 切片完成")


if __name__ == "__main__":
    main()
