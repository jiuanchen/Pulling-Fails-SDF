import os, re, ast, json, random, argparse, warnings, sys
from pathlib import Path
from datetime import timedelta
from typing import Sequence, Tuple, Dict, List, Optional

import cv2
import numpy as np
import open3d as o3d
import pandas as pd
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation as R
import trimesh



def load_probe_from_json(path):
    with open(path, 'r') as f:
        cfg = json.load(f)
    p = cfg.get("probe")

    U    = np.array(p["U"], dtype=float)
    V    = np.array(p["V"], dtype=float)
    drow = float(p["drow"])
    dcol = float(p["dcol"])
    P0   = np.array(p["P0"], dtype=float)

    if U.shape != (3,) or V.shape != (3,) or P0.shape != (3,):
        raise ValueError("U, V, and P0 must each contain exactly three values.")
    return U, V, drow, dcol, P0


def read_robot_data(txt_path):
    df = pd.read_csv(txt_path, sep="\t", header=0, engine="python")
    if not pd.api.types.is_datetime64_any_dtype(df["Timestamp"]):
        df["Timestamp"] = pd.to_datetime(
            df["Timestamp"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce"
        )
    return df


def get_pose_for_stem(stem, robot_df, delay_ms):
    ts = pd.to_datetime(stem, format="%Y%m%d%H%M%S%f") - timedelta(milliseconds=delay_ms)
    idx = (robot_df["Timestamp"] - ts).abs().idxmin()
    row = robot_df.iloc[idx]
    return row[["x", "y", "z", "rx", "ry", "rz"]].to_numpy(float)


def build_transform(pose, degrees=True):
    t = np.asarray(pose[:3], float)
    Rm = R.from_euler("xyz", pose[3:], degrees=degrees).as_matrix()
    return t, Rm


def pixel_to_ee(rows, cols, h, w, probe):
    U, V, drow, dcol, P0 = probe
    v = (cols - w/2) * dcol
    u = rows * drow
    return (np.outer(v, V) + np.outer(u, U) + P0)


def write_ply_np(points, path):
    if points.size == 0:
        warnings.warn(f"{path} empty, skipped.")
        return
    pc = trimesh.points.PointCloud(points)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    pc.export(path)


def write_ply_with_normals(points, path, ascii = False, knn = 30):

    if points.size == 0:
        warnings.warn(f"{path} empty, skipped.")
        return 0
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=max(3, int(knn))))
    # 如需更一致方向，可启用以下一行（较慢）：
    # pcd.orient_normals_consistent_tangent_plane(max(10, int(knn)))
    ok = o3d.io.write_point_cloud(str(path), pcd, write_ascii=ascii)
    if not ok:
        raise RuntimeError(f"Failed to write point cloud: {path}")
    return np.asarray(pcd.points).shape[0]


def masks_from_png(img_dir, posetype = 'meta'):
    masks = []
    if posetype == 'meta':
        for p in sorted(img_dir.glob("slice_*.png")):
            mask = imageio.imread(p)
            masks.append((p.stem, mask))
    else:
        for p in sorted(img_dir.glob("*.png")):
            mask = imageio.imread(p)
            masks.append((p.stem, mask))
    return masks


def canny_edges(mask, th1=50, th2=150):
    return cv2.Canny((mask > 0).astype(np.uint8) * 255, th1, th2) > 0


def sample_pos_neg(mask, edge_th, pos_ratio, pos_max, neg_ratio,
                   neg_margin=50, margin_ratio=0.6):
    pos_r, pos_c = np.nonzero(mask > 0)
    if pos_r.size == 0:
        return None
    # 正样本采样
    if pos_ratio is not None:
        keep = max(1, int(round(pos_r.size * pos_ratio)))
        sel = np.random.choice(pos_r.size, keep, replace=False)
        pos_r, pos_c = pos_r[sel], pos_c[sel]
    elif pos_max is not None and pos_r.size > pos_max:
        sel = np.random.choice(pos_r.size, pos_max, replace=False)
        pos_r, pos_c = pos_r[sel], pos_c[sel]

    # 边缘 & 距离变换
    edge_r, edge_c = np.nonzero(canny_edges(mask, *edge_th))
    bg = (mask == 0).astype(np.uint8)
    dist = cv2.distanceTransform(bg, cv2.DIST_L2, 3)

    margin_r, margin_c   = np.nonzero((dist > 0) & (dist <= neg_margin))
    extended_r, extended_c = np.nonzero(dist > neg_margin)

    if margin_r.size == 0 and extended_r.size == 0:
        return None

    total_neg = max(1, int(pos_r.size * neg_ratio))
    margin_neg = int(total_neg * margin_ratio)
    ext_neg    = total_neg - margin_neg

    # margin 区域负样本
    if margin_r.size > 0:
        if margin_r.size <= margin_neg:
            sel = np.arange(margin_r.size)
        else:
            sel = np.random.choice(margin_r.size, margin_neg, replace=False)
        neg_r_margin, neg_c_margin = margin_r[sel], margin_c[sel]
    else:
        neg_r_margin = np.array([]); neg_c_margin = np.array([])

    # extended 区域负样本
    if extended_r.size > 0:
        if extended_r.size <= ext_neg:
            sel = np.arange(extended_r.size)
        else:
            sel = np.random.choice(extended_r.size, ext_neg, replace=False)
        neg_r_ext, neg_c_ext = extended_r[sel], extended_c[sel]
    else:
        neg_r_ext = np.array([]); neg_c_ext = np.array([])

    # 合并最终负样本
    neg_r = np.concatenate((neg_r_margin, neg_r_ext))
    neg_c = np.concatenate((neg_c_margin, neg_c_ext))

    # 不足时补齐
    if neg_r.size < total_neg:
        cand_r, cand_c = np.nonzero(dist > 0)
        remaining = total_neg - neg_r.size
        if cand_r.size > remaining:
            sel = np.random.choice(cand_r.size, remaining, replace=False)
            add_r, add_c = cand_r[sel], cand_c[sel]
            neg_r = np.concatenate((neg_r, add_r))
            neg_c = np.concatenate((neg_c, add_c))
        else:
            neg_r = np.concatenate((neg_r, cand_r))
            neg_c = np.concatenate((neg_c, cand_c))

    return pos_r, pos_c, neg_r, neg_c, neg_r_margin, neg_c_margin


def random_sampling(points, target):
    m = points.shape[0]
    if m <= target:
        return points
    idx = np.random.choice(m, target, replace=False)
    return points[idx]


def voxel_down(points, voxel):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    down = pcd.voxel_down_sample(voxel)
    return np.asarray(down.points)


def fps(points, target):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    down = pcd.farthest_point_down_sample(num_samples=target)
    return np.asarray(down.points)


def curvature_based(points, target, nb=30):
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=nb))
    dists = pcd.compute_nearest_neighbor_distance()
    idx = np.argsort(-np.asarray(dists))[:target]
    return points[idx]


def downsample_points(pts, cfg):
    if cfg is None:
        return pts
    method = cfg.get("method", "voxel")
    tgt   = cfg.get("target_num")
    if tgt is None:
        return pts
    if method == "random":
        return random_sampling(pts, tgt)
    if method == "voxel":
        voxel = cfg.get("voxel_size", None)
        if voxel is None:
            bb = pts.max(0) - pts.min(0)
            voxel = (bb.prod() / tgt) ** (1 / 3)
        return voxel_down(pts, voxel)
    if method == "fps":
        return fps(pts, tgt)
    if method == "curvature":
        return curvature_based(pts, tgt, nb=cfg.get("nb_neighbors", 30))
    raise ValueError(f"Unknown method {method}")


def normalize_sets(arrs: List[np.ndarray]):
    all_pts = np.vstack(arrs)
    c = (all_pts.max(0) + all_pts.min(0)) / 2
    s = (all_pts.max(0) - all_pts.min(0)).max() / 2 or 1.0
    for a in arrs:
        a -= c
        a /= s
    return c, s


def compute_sampled_indices_v1(n_frames, interval, jitter):

    if n_frames <= 0:
        return set()
    idx = 1 if n_frames > 1 else 0
    sampled = [idx]
    while True:
        step = interval + random.randint(-jitter, jitter)
        step = max(1, step)
        idx += step
        if idx >= n_frames:
            break
        sampled.append(idx)
    return set(sampled)



def main():
    ap = argparse.ArgumentParser(
        description="Reconstruct training point clouds from slice masks."
    )
    ap.add_argument("--posetype", choices=["pose", "meta"], default='meta')
    ap.add_argument("--inputpath", type=str, required=True, help="Dataset directory containing slices/images and slices/meta.json")

    ap.add_argument("--interval", type=int, default= 25)
    ap.add_argument("--jitter", type=int, default=5, help="Random ± offset added to the slice interval")

    ap.add_argument("--recth", type=float, default=1.0)
    ap.add_argument("--rectw", type=float, default=1.0)

    ap.add_argument("--probe", type=str, default='probe.json', help="Probe configuration filename under inputpath/slices")
    ap.add_argument("--degree", action='store_true')
    ap.add_argument("--margin-ratio", type=float, default=1.0)
    ap.add_argument("--train-ratio", type=float, default=0.8)
    ap.add_argument("--neg-ratio", type=float, default=1.0)
    ap.add_argument("--pos-ratio", type=float, default=0.01)
    ap.add_argument("--pos-max", type=int, default=100)
    ap.add_argument("--edge-th", type=int, nargs=2, default=(50, 150))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--downsample", type=str, default=None, help='JSON configuration, for example {"method":"voxel","target_num":30000}')

    ap.add_argument("--norm-knn", type=int, default=30, help="Number of kNN neighbors used to estimate normals")
    ap.add_argument("--norm-ascii", action="store_true", help="Write the point cloud with normals in ASCII format")

    args = ap.parse_args()

    if args.interval < 1:
        ap.error("--interval must be at least 1")
    if args.jitter < 0:
        ap.error("--jitter must be non-negative")
    if not 0 < args.recth <= 1 or not 0 < args.rectw <= 1:
        ap.error("--recth and --rectw must be in (0, 1]")

    random.seed(args.seed)
    np.random.seed(args.seed)
    output = Path(os.path.join(args.inputpath, 'slice2pointclouds'))
    output.mkdir(parents=True, exist_ok=True)

    img_dir = Path(os.path.join(args.inputpath, 'slices', 'images'))
    masks_info = masks_from_png(img_dir, args.posetype)
    if not masks_info:
        raise RuntimeError("no masks found")
    
    sampled_set = compute_sampled_indices_v1(len(masks_info), args.interval, args.jitter)
    nonempty_indices = {
        idx for idx, (_, mask) in enumerate(masks_info) if np.any(mask > 0)
    }
    if not nonempty_indices:
        raise RuntimeError("all input masks are empty")

    sampled_set &= nonempty_indices
    if not sampled_set:
        sampled_set = {min(nonempty_indices)}
    print(f"Selected slice indices: {sorted(sampled_set)}")

    if args.posetype == "pose":
        robot_df = read_robot_data(os.path.join(args.inputpath, 'slices', 'pose.txt'))
        probe = load_probe_from_json(os.path.join(args.inputpath, 'slices', args.probe))
    else:
        with open(os.path.join(args.inputpath, 'slices', 'meta.json'), "r") as f:
            meta = json.load(f)

    pos_sets, neg_sets, all_sets, edge_all_sets, edge_recons_sets, margin_neg_sets = [], [], [], [], [], []

    for idx, (stem, mask) in enumerate(masks_info):
        h, w = mask.shape
        if args.posetype == "pose":
            pose = get_pose_for_stem(stem, robot_df, delay_ms=230)
            t, Rm = build_transform(pose, degrees=args.degree)
            def to_world(rows, cols):
                pts = pixel_to_ee(rows, cols, h, w, probe)
                return (Rm @ pts.T).T + t
        else:
            pix = meta["pixel_spacing"]
            sp = meta["slice_spacing"]
            long_ax = meta["long_axis"]
            plane_ax = meta["plane_axis"]
            bbox_min = np.array(meta["bbox_min"], float)
            def to_world(rows, cols):
                rows, cols = rows.astype(float), cols.astype(float)
                pts = [None, None, None]
                for i_ax, ax in enumerate(plane_ax):
                    pts[ax] = bbox_min[ax] + (cols if i_ax == 0 else rows) * pix
                l_val = bbox_min[long_ax] + int(stem.split("_")[-1]) * sp
                pts[long_ax] = np.full_like(rows, l_val)
                return np.stack(pts, axis=1)

        edge_all_row, edge_all_col = np.nonzero(canny_edges(mask, *args.edge_th))
        if edge_all_row.size > 0:
            edge_all_sets.append(to_world(edge_all_row, edge_all_col))
        else:
            print(f"[WARN] No edge pixels found in slice {idx}.")

        if idx not in sampled_set:
            continue

        full_r, full_c = np.nonzero(mask > 0)
        if full_r.size > 0:
            all_sets.append(to_world(full_r, full_c))

        sample = sample_pos_neg(mask, args.edge_th,
                                args.pos_ratio, args.pos_max,
                                args.neg_ratio, neg_margin=50,
                                margin_ratio=args.margin_ratio)
        if sample is None:
            continue

        pos_r, pos_c, neg_r, neg_c, neg_margin_r, neg_margin_c = sample
        pos_sets.append(to_world(pos_r, pos_c))
        neg_sets.append(to_world(neg_r, neg_c))
        margin_neg_sets.append(to_world(neg_margin_r, neg_margin_c))

        h, w = mask.shape
        rect_h = int(args.recth * h)
        rect_w = int(args.rectw * w)
        y0 = random.randint(0, h - rect_h)
        x0 = random.randint(0, w - rect_w)
        rect_mask = np.zeros_like(mask, dtype=bool)
        rect_mask[y0:y0+rect_h, x0:x0+rect_w] = True
        mask = (mask > 0) & rect_mask
        if not mask.any():
            continue

        raw_edge = canny_edges(mask, *args.edge_th)
        rect_edge = canny_edges(rect_mask, *args.edge_th)
        raw_edge  &= ~rect_edge

        edge_recons_row, edge_recons_col = np.nonzero(raw_edge)
        if edge_recons_row.size > 0:
            edge_recons_sets.append(to_world(edge_recons_row, edge_recons_col))

    if not pos_sets:
        raise RuntimeError("no valid masks after sampling")

    # 允许为空的集合安全堆叠
    full_recons = np.vstack(all_sets) if all_sets else np.empty((0,3))
    edge_recons = np.vstack(edge_recons_sets) if edge_recons_sets else np.empty((0,3))
    edge_all = np.vstack(edge_all_sets) if edge_all_sets else np.empty((0,3))
    pos_all = np.vstack(pos_sets)
    neg_all = np.vstack(neg_sets) if neg_sets else np.empty((0,3))

    n = len(pos_sets)
    if args.train_ratio >= 1.0:
        train_idx, test_idx = list(range(n)), []
    else:
        total_test = max(1, int(round(n * (1 - args.train_ratio))))
        cand = list(range(n)); random.shuffle(cand)
        test_idx = sorted(cand[:total_test])
        train_idx = [i for i in range(n) if i not in test_idx]

    cat = lambda arrs, ids: np.vstack([arrs[i] for i in ids]) if ids else np.empty((0,3))
    datasets = {
        "train_pos": cat(pos_sets, train_idx),
        "test_pos" : cat(pos_sets, test_idx),
        "train_neg": cat(neg_sets, train_idx) if neg_sets else np.empty((0,3)),
        "test_neg" : cat(neg_sets, test_idx)  if neg_sets else np.empty((0,3)),
        "full"     : full_recons,
        "edge_all" : edge_all,
        "edge_recons": edge_recons,
    }

    normalize_center, normalize_scale = normalize_sets(list(datasets.values()))

    output = Path(os.path.join(args.inputpath, 'slice2pointclouds'))
    recons_json = output / 'recons_params.json'
    cfg = vars(args).copy()
    cfg["normalize_center"] = normalize_center.tolist()
    cfg["normalize_scale"]  = float(normalize_scale)
    if recons_json.exists():
        with open(recons_json, "r", encoding="utf-8") as f:
            old = json.load(f)
        old.update(cfg)
        cfg = old
    with open(recons_json, "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=4)

    ds_cfg = json.loads(args.downsample) if args.downsample else None
    for name, pts in datasets.items():
        out = downsample_points(pts, ds_cfg)
        out_path = output / f"{name}.ply"
        write_ply_np(out, str(out_path))
        print(f"{name:10s}: {out.shape[0]} pts")

        # —— 在生成 edge_recons.ply 时，同时生成带法向的 edge_recons_norm.ply —— #
        if name == "edge_recons":
            norm_path = output / "edge_recons_norm.ply"
            npts = write_ply_with_normals(out, str(norm_path), ascii=args.norm_ascii, knn=args.norm_knn)
            print(f"{'edge_recons_norm':16s}: {npts} pts (with normals, kNN={args.norm_knn})")

    # 仅 margin 负样本
    if margin_neg_sets:
        neg_margin_all = np.vstack(margin_neg_sets)
        neg_margin_all = downsample_points(neg_margin_all, ds_cfg)
        write_ply_np(neg_margin_all, str(output / "negative.ply"))
        print(f"{'negative':10s}: {neg_margin_all.shape[0]} pts")
    
    if neg_sets:
        neg_all = np.vstack(neg_sets)
        neg_all = downsample_points(neg_all, ds_cfg)
        write_ply_np(neg_all, str(output / "negative_all.ply"))
        print(f"{'negative_all':10s}: {neg_all.shape[0]} pts")


if __name__ == "__main__":
    main()
