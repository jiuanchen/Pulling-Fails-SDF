import os, json, argparse, warnings
from pathlib import Path
from datetime import timedelta

import numpy as np
import pandas as pd
import trimesh
import imageio.v2 as imageio
from shapely.geometry import LineString, Polygon
from shapely.ops import unary_union, polygonize
from skimage import draw
from scipy.spatial.transform import Rotation as R


def read_robot_data(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep="\t", engine="python")
    if not pd.api.types.is_datetime64_any_dtype(df["Timestamp"]):
        df["Timestamp"] = pd.to_datetime(
            df["Timestamp"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce"
        )
    return df


def load_probe(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        p = json.load(f)["probe"]
    U = np.asarray(p["U"], float)
    V = np.asarray(p["V"], float)
    drow, dcol = float(p["drow"]), float(p["dcol"])
    P0 = np.asarray(p["P0"], float)
    return U, V, drow, dcol, P0


def get_pose(stem: str, df: pd.DataFrame, delay_ms: int = 230):
    ts = pd.to_datetime(stem, format="%Y%m%d%H%M%S%f") - timedelta(milliseconds=delay_ms)
    idx = (df["Timestamp"] - ts).abs().idxmin()
    row = df.iloc[idx]
    return row[["x", "y", "z", "rx", "ry", "rz"]].to_numpy(float)


def build_RT(pose: np.ndarray, degrees: bool):
    t = pose[:3]
    Rm = R.from_euler("xyz", pose[3:], degrees=degrees).as_matrix()
    return t, Rm


def section_polygons(section, to_px):
    polys = []
    for path in section.discrete:
        coords_px = to_px(path)  # (N,2)  [col,row]
        if not np.allclose(coords_px[0], coords_px[-1]):
            coords_px = np.vstack([coords_px, coords_px[0]])
        for poly in polygonize(LineString(coords_px)):
            polys.append(poly)
    return unary_union(polys) if polys else None


def rasterise(poly, mask):
    def fill_one(ring, value):
        xy = np.asarray(ring.coords)
        rr, cc = draw.polygon(xy[:, 1], xy[:, 0], mask.shape)
        mask[rr, cc] = value

    if isinstance(poly, Polygon):
        fill_one(poly.exterior, 1)
        for hole in poly.interiors:
            fill_one(hole, 0)
    else:  # MultiPolygon
        for p in poly.geoms:
            rasterise(p, mask)


def main():
    ap = argparse.ArgumentParser("Fast plane-based slicing via pose.txt")
    ap.add_argument("--mesh", default='./data/spine/out/sdf_e/visualresults/00000400_0.ply', help=".ply/.stl 网格")
    ap.add_argument("--input", default= './data/spine', help="第一次数据目录（含 slices/images, slices/pose.txt, slices/probe.json）")
    ap.add_argument("--recons", default='./data/spine/slice2pointclouds/recons_params.json', help="第一次的 recons_params.json")
    ap.add_argument("--output", default='./data/spine/new_slices/sdf_e', help="输出根目录")
    ap.add_argument("--delay-ms", type=int, default=230, help="pose 时间延迟 (ms)")
    args = ap.parse_args()

    root = Path(args.input)
    imgdir = root / "slices" / "images"
    pose_df = read_robot_data(root / "slices" / "pose.txt")
    probe = load_probe(root / "slices" / "probe.json")


    with open(args.recons, "r", encoding="utf-8") as f:
        rc = json.load(f)
    interval = rc.get("interval", 1)
    degree   = rc.get("degree", False)
    center   = np.asarray(rc["normalize_center"])
    scale    = rc["normalize_scale"]
    h0 = rc.get("image_height"); w0 = rc.get("image_width")
    if h0 is None or w0 is None:
        sample_png = next(imgdir.glob("*.png"))
        img = imageio.imread(sample_png)
        h0, w0 = img.shape[:2]


    mesh = trimesh.load_mesh(args.mesh, process=False)
    if not isinstance(mesh, trimesh.Trimesh):
        raise TypeError("需要单一三角网格 (Trimesh)")
    mesh.vertices = mesh.vertices * scale + center


    stems = sorted(p.stem for p in imgdir.glob("*.png"))
    stems = [s for i, s in enumerate(stems) if i % interval == 0]
    out_dir = Path(args.output) / "images"
    out_dir.mkdir(parents=True, exist_ok=True)

    U, V, drow, dcol, P0 = probe
    half_w = w0 / 2.0
    print(f"总切片: {len(stems)}  分辨率: {h0}×{w0}")

    for k, stem in enumerate(stems, 1):
        pose = get_pose(stem, pose_df, args.delay_ms)
        t, Rm = build_RT(pose, degree)


        e_u = Rm @ U                    # 行方向 (下)
        e_v = Rm @ V                    # 列方向 (右)
        n   = np.cross(e_v, e_u)        # 法向量
        O   = t + Rm @ P0               # 平面上一点


        section = mesh.section(plane_origin=O, plane_normal=n)
        mask = np.zeros((h0, w0), np.uint8)
        if section is not None:

            def to_px(pts3d: np.ndarray):
                delta = pts3d - O
                u = delta @ e_u
                v = delta @ e_v
                col = v / dcol + half_w
                row = u / drow
                return np.column_stack([col, row])

            poly = section_polygons(section, to_px)
            if poly is not None:
                rasterise(poly, mask)


        imageio.imwrite(out_dir / f"{stem}.png", mask * 255)
        if k % 50 == 0 or k == len(stems):
            print(f"  → {k}/{len(stems)}")

    print("完成！结果在:", out_dir.resolve())



if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    main()


