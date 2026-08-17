import argparse
import os
import json
import numpy as np
import trimesh
from skimage import draw
import imageio.v2 as imageio
import open3d as o3d

import numpy as np
from shapely.geometry import Polygon, MultiPolygon, LineString
from shapely.ops import polygonize, unary_union
import glob

def _write_ply(points, ply_path, ascii = False):
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    os.makedirs(os.path.dirname(ply_path), exist_ok=True)
    o3d.io.write_point_cloud(ply_path, pc, write_ascii=ascii)

def save_mesh_vertices(mesh, ply_path, ascii = False):
    _write_ply(mesh.vertices, ply_path, ascii=ascii)


def sample_mesh_uniform(mesh, num_pts, ply_path, ascii = False):
    pts, _ = trimesh.sample.sample_surface(mesh, num_pts)
    _write_ply(pts, ply_path, ascii=ascii)


def load_and_normalize_mesh(path: str):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Mesh file not found: {path}")
    ext = os.path.splitext(path)[1].lower()
    if ext not in {".ply", ".stl"}:
        raise ValueError("Only .ply / .stl supported")

    mesh = trimesh.load_mesh(path, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("The input must contain a single triangular mesh.")

    trimesh.repair.fill_holes(mesh)
    trimesh.repair.fix_winding(mesh)
    mesh.update_faces(mesh.nondegenerate_faces())
    mesh.update_faces(mesh.unique_faces())
    mesh.remove_unreferenced_vertices()
    mesh.merge_vertices()
    trimesh.repair.fix_normals(mesh)

    bbox_min, bbox_max = mesh.bounds
    # if (bbox_min < -1.0).any() or (bbox_max > 1.0).any():
    
    center = (bbox_min + bbox_max) / 2.0
    half   = (bbox_max - bbox_min) / 2.0
    scale  = 1.0 / half.max()
    mesh.apply_translation(-center)
    mesh.apply_scale(scale)
    norm_path = os.path.splitext(path)[0] + "_normalized" + ext
    mesh.export(norm_path)
    print(f"[Info] Mesh normalized → {norm_path}")
    return mesh, norm_path

    # return mesh, path


def compute_plane_axes_and_bbox(mesh: trimesh.Trimesh):
    bbox_min, bbox_max = mesh.bounds
    sizes      = bbox_max - bbox_min
    long_axis  = int(np.argmax(sizes))
    plane_axes = [i for i in range(3) if i != long_axis]
    return long_axis, plane_axes, bbox_min, bbox_max


def compute_pixel_spacing(plane_min, plane_max, target_short_px: int):
    plane_size     = plane_max - plane_min
    short_len      = float(plane_size.min())
    spacing        = float(f"{short_len / target_short_px:.3g}")  # 保留 3 有效数字
    res_w = int(np.ceil(plane_size[0] / spacing))
    res_h = int(np.ceil(plane_size[1] / spacing))
    return spacing, (res_h, res_w)


def compute_slice_positions(bbox_min, bbox_max, axis: int, spacing: float):
    num = int(np.floor((bbox_max[axis] - bbox_min[axis]) / spacing)) + 1
    positions = np.linspace(bbox_min[axis], bbox_max[axis], num, endpoint=True)
    return positions, spacing, num


# def extract_polygons(section,
#                      plane_axes,
#                      pixel_spacing,
#                      buffer_ratio = 0.0):
#     lines = [LineString(seg[:, plane_axes]) for seg in section.discrete]
#     geom  = unary_union(lines)
#     polys = list(polygonize(geom))

#     if not polys and buffer_ratio > 0:
#         buf = geom.buffer(buffer_ratio * pixel_spacing,
#                           join_style=2, cap_style=2)
#         polys = list(polygonize(buf))

#     if not polys:
#         return None
#     return MultiPolygon(polys) 


# def extract_polygons(section, plane_axes, pixel_spacing, buffer_ratio=0.0):
#     # section 是 Path3D；转成 2D，并得到 shapely 多边形（含洞）
#     section2d, _ = section.to_planar()          # Path2D
#     polys = section2d.polygons_full             # list[shapely.Polygon]，内含 holes
    
#     if not polys and buffer_ratio > 0:
#         # 有些 slice 会碎成线段，用 buffer 粘合
#         lines  = [LineString(seg[:, plane_axes]) for seg in section.discrete]
#         geom   = unary_union(lines).buffer(buffer_ratio * pixel_spacing,
#                                            join_style=2, cap_style=2)
#         polys  = list(polygonize(geom))
    
#     if not polys:
#         return None
#     return MultiPolygon(polys)



def extract_polygons(section,
                     plane_axes,
                     pixel_spacing,
                     buffer_ratio=0.0):
    """
    section      : trimesh.path.Path3D     — mesh.section 返回
    plane_axes   : [A1, A2]                — 与 rasterise_polygon 一致
    pixel_spacing: float                   — 像素间距
    buffer_ratio : float                   — 缝隙修补比例
    """
    # --------------------------------------------------
    # 1) 先拿到带洞截面（u,v 坐标系）
    # --------------------------------------------------
    sec2d, T = section.to_2D()                     # Path2D 及 4×4 变换矩阵
    polys2d  = sec2d.polygons_full                # list[Polygon] with holes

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




def rasterise_polygon(poly, mask, plane_min, spacing):
    def world2pix(xy):
        return np.column_stack([(xy[:, 0] - plane_min[0]) / spacing,
                                (xy[:, 1] - plane_min[1]) / spacing])

    polys = [poly] if isinstance(poly, Polygon) else poly.geoms
    for p in polys:
        if p.is_empty:
            continue
        ext = world2pix(np.asarray(p.exterior.coords))
        rr, cc = draw.polygon(ext[:, 1], ext[:, 0], mask.shape)
        mask[rr, cc] = 1
        for hole in p.interiors:
            hh = world2pix(np.asarray(hole.coords))
            rr, cc = draw.polygon(hh[:, 1], hh[:, 0], mask.shape)
            mask[rr, cc] = 0


def process_slices(mesh, long_axis, plane_axes,
                   bbox_min, 
                   slice_pos, res_hw, spacing,
                   output_dir, buffer_ratio):
    res_h, res_w = res_hw
    os.makedirs(os.path.join(output_dir, "images"), exist_ok=True)

    plane_min = bbox_min[plane_axes]
    normal    = np.zeros(3); normal[long_axis] = 1.0

    for i, pos in enumerate(slice_pos):
        origin = np.zeros(3); origin[long_axis] = pos
        mask   = np.zeros((res_h, res_w), dtype=np.uint8)

        section = mesh.section(plane_origin=origin, plane_normal=normal)

        if section is not None:
            union_poly = extract_polygons(section,
                                          plane_axes,
                                          spacing,
                                          buffer_ratio)
            if union_poly is not None:
                rasterise_polygon(union_poly, mask, plane_min, spacing)

        out_png = os.path.join(output_dir, "images", f"slice_{i:03d}.png")
        imageio.imwrite(out_png, mask * 255)


def find_mesh_file(directory):
    """Find the first STL or PLY file in a directory."""
    patterns = ["*.stl", "*.ply"]
    for pattern in patterns:
        files = glob.glob(os.path.join(directory, pattern))
        if files:
            return files[0]
    return None


def parse_args():
    p = argparse.ArgumentParser("Mesh → 2D masks slicer")
    p.add_argument("-i", "--inputpath", type=str, required=True, help="Mesh file or directory containing a .ply/.stl mesh")
    p.add_argument("-p", "--image_short_pixels", type=int, default=512, help="Pixel count along the shorter image side")
    p.add_argument("--axis_order", type=int, nargs=3, metavar=("L", "A1", "A2"), default=None, help="Optional axis order: slice normal, plane axis 1, plane axis 2 (for example: 2 0 1)")
    p.add_argument("--buffer_ratio", type=float, default=0.0, help="Positive values enable buffer-based gap closing (for example: 0.5)")
    return p.parse_args()


def main():
    args = parse_args()

    # 检查输入路径是文件还是目录
    if os.path.isdir(args.inputpath):
        mesh_file = find_mesh_file(args.inputpath)
        if mesh_file is None:
            raise FileNotFoundError(f"No STL/PLY files found in directory: {args.inputpath}")
        args.inputpath = mesh_file


    parent_dir = os.path.dirname(args.inputpath)
    output_dir = os.path.join(parent_dir, "slices")
    vertices_save_path = os.path.join(parent_dir, "slice2pointclouds", "vertices.ply")
    vertices_sample_save_path = os.path.join(parent_dir, "slice2pointclouds", "vertices_sample.ply")

    mesh, _ = load_and_normalize_mesh(args.inputpath)
    save_mesh_vertices(mesh, vertices_save_path)
    #mesh.vertices.shape[0]
    sample_mesh_uniform(mesh, 2 * mesh.vertices.shape[0], vertices_sample_save_path)

    if args.axis_order:
        L, A1, A2 = args.axis_order
        if {L, A1, A2} != {0, 1, 2}:
            raise ValueError("axis_order must be a permutation of 0, 1, and 2.")
        long_axis, plane_axes = L, [A1, A2]
        bbox_min, bbox_max    = mesh.bounds
    else:
        long_axis, plane_axes, bbox_min, bbox_max = compute_plane_axes_and_bbox(mesh)


    plane_min = bbox_min[plane_axes]
    plane_max = bbox_max[plane_axes]
    spacing, (res_h, res_w) = compute_pixel_spacing(
        plane_min, plane_max, args.image_short_pixels)

    slice_pos, slice_spacing, num_slices = compute_slice_positions(
        bbox_min, bbox_max, long_axis, spacing)


    process_slices(mesh,
                   long_axis, plane_axes,
                   bbox_min,
                   slice_pos,
                   (res_h, res_w),
                   spacing,
                   output_dir = output_dir,
                   buffer_ratio=args.buffer_ratio)


    os.makedirs(output_dir, exist_ok=True)
    meta = {
        "3d_path":                   args.inputpath,
        "output_dir":                output_dir,
        "initial_num_slices":        num_slices,
        "actual_num_slices":         num_slices,
        "desired_short_side_pixels": args.image_short_pixels,
        "pixel_spacing":             spacing,
        "image_size":                [res_h, res_w],
        "slice_spacing":             slice_spacing,
        "bbox_min":                  bbox_min.tolist(),
        "long_axis":                 long_axis,
        "plane_axis":                plane_axes,
        "buffer_ratio":              args.buffer_ratio
    }

    with open(os.path.join(output_dir, "meta.json"), "w",
              encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    print("Done!")
    print(f"[Masks] {os.path.abspath(output_dir)}")
    print(f"[Meta ] {os.path.abspath(os.path.join(output_dir, 'meta.json'))}")


if __name__ == "__main__":
    main()


