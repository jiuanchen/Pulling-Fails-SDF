import argparse
import os
import json
import numpy as np
import trimesh
from shapely.geometry import Polygon, LineString
from shapely.ops import unary_union, polygonize
from skimage import draw
import imageio.v2 as imageio


def load_mesh(path):
    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("输入文件必须是三角面片数据")
    return mesh

def extract_polygons(section, plane_axes):
    polys = []
    for path in section.discrete:
        coords2d = path[:, plane_axes]
        if not np.allclose(coords2d[0], coords2d[-1]):
            coords2d = np.vstack([coords2d, coords2d[0]])
        for poly in polygonize(LineString(coords2d)):
            polys.append(poly)
    return unary_union(polys) if polys else None

def rasterise_polygon(poly, mask, plane_min, pixel_spacing):
    def world_to_pixel(xy):
        return np.column_stack([
            (xy[:, 0] - plane_min[0]) / pixel_spacing,
            (xy[:, 1] - plane_min[1]) / pixel_spacing
        ])
    geoms = [poly] if isinstance(poly, Polygon) else poly.geoms
    for p in geoms:
        if p.is_empty: continue
        coords = np.asarray(p.exterior.coords)
        ext = world_to_pixel(coords)
        rr, cc = draw.polygon(ext[:, 1], ext[:, 0], mask.shape)
        mask[rr, cc] = 1
        for interior in p.interiors:
            hole = world_to_pixel(np.asarray(interior.coords))
            rr, cc = draw.polygon(hole[:, 1], hole[:, 0], mask.shape)
            mask[rr, cc] = 0


def process_slices(
    mesh,
    long_axis,
    plane_axes,
    bbox_min,
    slice_positions,
    res,
    pixel_spacing,
    output_dir
):
    res_h, res_w = res
    out_img_dir = os.path.join(output_dir, 'images')
    os.makedirs(out_img_dir, exist_ok=True)
    plane_min_subset = bbox_min[plane_axes]
    for idx, pos in enumerate(slice_positions):
        mask = np.zeros((res_h, res_w), dtype=np.uint8)
        origin = np.zeros(3); origin[long_axis] = pos
        normal = np.zeros(3); normal[long_axis] = 1.0
        section = mesh.section(plane_origin=origin, plane_normal=normal)
        if section:
            uni = extract_polygons(section, plane_axes)
            if uni:
                rasterise_polygon(uni, mask, plane_min_subset, pixel_spacing)
        out_path = os.path.join(out_img_dir, f"slice_{idx:03d}.png")
        imageio.imwrite(out_path, mask * 255)


def slice_by_meta(mesh, meta, output_dir):
    long_axis    = meta['long_axis']
    plane_axes   = meta['plane_axis']
    pixel_spacing= meta['pixel_spacing']
    RES_H, RES_W = meta['image_size']
    slice_spacing= meta['slice_spacing']
    num_slices   = meta['actual_num_slices']
    bbox_min     = np.array(meta['bbox_min'], dtype=float)

    start = bbox_min[long_axis]
    slice_positions = start + slice_spacing * np.arange(num_slices)

    process_slices(
        mesh,
        long_axis,
        plane_axes,
        bbox_min,
        slice_positions,
        (RES_H, RES_W),
        pixel_spacing,
        output_dir
    )

def denormalize_mesh(mesh, json_path):
    with open(json_path, 'r', encoding='utf-8') as f:
        cfg = json.load(f)
    center = np.array(cfg['normalize_center'], dtype=float)
    scale  = float(cfg['normalize_scale'])
    inv_s  = 1.0 / scale
    mesh.apply_scale(inv_s)
    mesh.apply_translation(-center)
    print(f"Mesh denormalized: applied scale={inv_s:.6f}, translation={center}")
    return mesh


if __name__ == "__main__":
    p = argparse.ArgumentParser(
      description="按已有 meta.json 切片新模型"
    )
    p.add_argument("--dataset", "-d", default="liver1", help="数据集名称（对应 data/ 下的子目录）")
    p.add_argument("--mode", "-m", default="sdf_edge", help="处理模式或边缘类型，如 sdf_e_s_edge")
    p.add_argument("--idx", "-n", type=int, default=1000, help="切片索引编号，用于拼文件名和输出目录")
    args = p.parse_args()

    root = "."
    inputpath = os.path.join(root, "data", args.dataset, "out", args.mode, "visualresults", f"{args.mode}_{args.idx:08d}_0.ply")
    meta = os.path.join(root, "data", args.dataset, "slices", "meta.json")
    outputdir = os.path.join(root, "data", args.dataset, "new_slices", args.mode, str(args.idx))
    recons = os.path.join(root, "data", args.dataset, "slice2pointclouds", "recons_params.json")
    
    mesh = load_mesh(inputpath)
    if recons:
        with open(recons, "r", encoding="utf-8") as f:
            rc = json.load(f)
        center   = np.asarray(rc["normalize_center"])
        scale    = rc["normalize_scale"]
    mesh.vertices = mesh.vertices * scale + center

    with open(meta, 'r', encoding='utf-8') as f:
        meta = json.load(f)
    slice_by_meta(mesh, meta, outputdir)

    print("按 meta 切片完成 →", os.path.abspath(outputdir))
