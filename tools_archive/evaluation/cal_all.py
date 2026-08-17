#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations

import argparse, os, json, re
from typing import Optional, Tuple, Dict, List
import numpy as np
import trimesh
import open3d as o3d
from scipy.spatial import cKDTree

# ============ 小工具 ============

def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]

def load_mesh_if_possible(path: str) -> Optional[trimesh.Trimesh]:
    try:
        mesh = trimesh.load_mesh(path, process=False)
    except Exception:
        return None
    if isinstance(mesh, trimesh.Scene):
        geos = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geos: return None
        mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh): return None
    if mesh.vertices is None or len(mesh.vertices) == 0: return None
    if mesh.faces is None or len(mesh.faces) == 0: return None
    return mesh

def save_points(points: np.ndarray, path: str, ascii: bool=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points.astype(np.float64)))
    ok = o3d.io.write_point_cloud(path, pc, write_ascii=ascii)
    if not ok:
        raise RuntimeError(f"Failed to save point cloud: {path}")

# ============ 采样（mesh→均匀点云） ============

def sample_mesh_uniform(mesh: trimesh.Trimesh, n: int, seed: int = 0, even: bool=True) -> np.ndarray:
    if mesh.faces is None or len(mesh.faces) == 0:
        v = np.asarray(mesh.vertices, dtype=np.float64)
        if len(v) <= n: return v
        rng = np.random.default_rng(seed)
        sel = [int(rng.integers(0, len(v)))]
        d2 = np.full(len(v), np.inf)
        for _ in range(n - 1):
            last = v[sel[-1]]
            diff = v - last
            d2 = np.minimum(d2, np.einsum('ij,ij->i', diff, diff))
            sel.append(int(np.argmax(d2)))
        return v[sel]
    try:
        rng = np.random.default_rng(seed)
        if even:
            pts, _ = trimesh.sample.sample_surface_even(mesh, n, random_state=rng)
        else:
            pts, _ = trimesh.sample.sample_surface(mesh, n)
    except Exception:
        pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float64, copy=False)

# ============ KDTree & 距离指标 ============

def _query1(tree: cKDTree, X: np.ndarray, workers: int):
    try:
        return tree.query(X, k=1, workers=workers)  # SciPy ≥1.6 支持 workers
    except TypeError:
        return tree.query(X, k=1)

def pairwise_nn(a: np.ndarray, b: np.ndarray, workers: int = -1):
    tb = cKDTree(b); ta = cKDTree(a)
    d_a2b, idx_a2b = _query1(tb, a, workers)
    d_b2a, idx_b2a = _query1(ta, b, workers)
    return d_a2b, idx_a2b, d_b2a, idx_b2a

def metrics_from_dists(d_ab: np.ndarray, d_ba: np.ndarray) -> Dict[str, float]:
    return {
        "cd_l2": float((d_ab**2).mean() + (d_ba**2).mean()),
        "cd_l1": float(d_ab.mean() + d_ba.mean()),
        "hd95":  float(max(np.percentile(d_ab, 95.0), np.percentile(d_ba, 95.0))),
        "hd":    float(max(d_ab.max(), d_ba.max())),
    }

# ============ 法向一致性 ============

def _o3d_estimate_normals(points: np.ndarray, knn: int = 30) -> Optional[np.ndarray]:
    N = points.shape[0]
    k = int(min(max(knn, 3), max(N - 1, 0)))
    if N < 3 or k < 3: return None
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k))
    nrms = np.asarray(pcd.normals, dtype=np.float64)
    nrm = np.linalg.norm(nrms, axis=1, keepdims=True) + 1e-12
    return nrms / nrm

def nc_from_indices_both(R: np.ndarray, P: np.ndarray,
                         nR: Optional[np.ndarray], nP: Optional[np.ndarray],
                         idxR_for_P: np.ndarray, idxP_for_R: np.ndarray,
                         want_signed: bool) -> Tuple[Optional[float], Optional[float]]:
    if nR is None or nP is None: return None, None
    if len(nR) != len(R) or len(nP) != len(P): return None, None
    dot1 = np.sum(nP * nR[idxR_for_P], axis=1)
    dot2 = np.sum(nR * nP[idxP_for_R], axis=1)
    nc_abs    = float(0.5 * (np.abs(dot1).mean() + np.abs(dot2).mean()))
    nc_signed = float(0.5 * (dot1.mean() + dot2.mean())) if want_signed else None
    return nc_abs, nc_signed

# ============ 曲率（向量化 + KDE@0 + 高斯近似） ============

EPS = 1e-12

def gaussian_curvature_with_area_vectorized(mesh: trimesh.Trimesh):
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    p0, p1, p2 = v[f[:,0]], v[f[:,1]], v[f[:,2]]
    a = np.linalg.norm(p1 - p2, axis=1)
    b = np.linalg.norm(p0 - p2, axis=1)
    c = np.linalg.norm(p0 - p1, axis=1)
    ok = (np.minimum.reduce([a,b,c]) >= EPS)
    if not np.all(ok):
        f = f[ok]; p0, p1, p2 = p0[ok], p1[ok], p2[ok]
        a, b, c = a[ok], b[ok], c[ok]
    def ang(x,y,z):
        denom = 2.0*y*z
        cosv = (y*y + z*z - x*x) / np.maximum(denom, EPS)
        cosv = np.clip(cosv, -1.0, 1.0)
        out = np.arccos(cosv)
        out[denom < EPS] = 0.0
        return out
    ang0 = ang(a,b,c); ang1 = ang(b,a,c); ang2 = ang(c,a,b)
    tri_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
    angle_sum = np.zeros(len(v), dtype=np.float64)
    vert_area = np.zeros(len(v), dtype=np.float64)
    np.add.at(angle_sum, f[:,0], ang0)
    np.add.at(angle_sum, f[:,1], ang1)
    np.add.at(angle_sum, f[:,2], ang2)
    share = tri_area / 3.0
    np.add.at(vert_area, f[:,0], share)
    np.add.at(vert_area, f[:,1], share)
    np.add.at(vert_area, f[:,2], share)
    K = (2*np.pi - angle_sum) / (vert_area + EPS)
    mask = np.isfinite(K)
    return K[mask], vert_area[mask]

def kde_at_zero_safe(x: np.ndarray, weights: Optional[np.ndarray]=None,
                     jitter_ratio: float = 1e-6, max_n: int = 200000) -> float:
    from scipy.stats import gaussian_kde
    x = np.asarray(x); x = x[np.isfinite(x)]
    if x.size < 2: return float("nan")
    if x.size > max_n:
        rng = np.random.default_rng(0)
        if weights is not None:
            w = np.asarray(weights[:x.size], dtype=float)
            w = np.maximum(w, 0.0); sw = w.sum()
            p = (w / sw) if sw > 0 else None
            idx = rng.choice(x.size, size=max_n, replace=False, p=p)
            x_use = x[idx]; w_use = None
        else:
            idx = rng.choice(x.size, size=max_n, replace=False)
            x_use = x[idx]; w_use = None
    else:
        x_use = x; w_use = weights
    s = np.median(np.abs(x_use)) + 1e-12
    xj = x_use + np.random.normal(0.0, jitter_ratio * s, size=x_use.shape)
    try:
        kde = gaussian_kde(xj, weights=w_use)
        return float(kde.evaluate([0.0])[0])
    except Exception:
        sigma = float(np.std(x))
        if sigma < 1e-12: return float(1.0 / (np.sqrt(2*np.pi) * 1e-12))
        return float(1.0 / (np.sqrt(2*np.pi) * sigma))

def curvature_smoothness_stats(mesh: trimesh.Trimesh, kde_max_n: int) -> Dict[str, float]:
    try:
        K, A = gaussian_curvature_with_area_vectorized(mesh)
        K = np.abs(K)
        kde0 = kde_at_zero_safe(K, weights=A, max_n=kde_max_n)
        return {
            "curv_kde0": float(kde0),
            "curv_mean": float(np.mean(K)) if K.size else float("nan"),
            "curv_std":  float(np.std(K))  if K.size else float("nan"),
            "curv_var":  float(np.var(K))  if K.size else float("nan"),
            "curv_gauss_mu":    float(np.mean(K)) if K.size else float("nan"),
            "curv_gauss_sigma": float(np.std(K))  if K.size else float("nan"),
        }
    except Exception:
        return {k: float("nan") for k in ["curv_kde0","curv_mean","curv_std","curv_var","curv_gauss_mu","curv_gauss_sigma"]}

# ============ 2D/3D Dice + KDE（2D） ============

try:
    import imageio.v2 as imageio
except Exception:
    imageio = None

def _read_mask_bool_imageio(path: str) -> np.ndarray:
    m = imageio.imread(path)
    if m.ndim == 3: m = m[..., 0]
    arr = m.astype(np.float32, copy=False)
    thr = 0.5 if arr.max() <= 1.0 else 127.5
    return arr > thr

def compute_dice_stats(gt_dir, pred_dir, mode="skip_first", start_manual=None, interval=1):
    if imageio is None: return None, None
    if not (os.path.isdir(gt_dir) and os.path.isdir(pred_dir)): return None, None
    exts = (".png",".jpg",".bmp",".tif",".tiff")
    gts = sorted([f for f in os.listdir(gt_dir) if f.lower().endswith(exts)], key=natural_sort_key)
    preds = sorted([f for f in os.listdir(pred_dir) if f.lower().endswith(exts)], key=natural_sort_key)
    if len(gts) != len(preds) or len(gts) == 0: return None, None
    dices, nonempty = [], []
    inter_sum = 0.0; sumA = 0.0; sumB = 0.0
    for fg, fp in zip(gts, preds):
        m1 = _read_mask_bool_imageio(os.path.join(gt_dir, fg))
        m2 = _read_mask_bool_imageio(os.path.join(pred_dir, fp))
        if m1.shape != m2.shape:
            dices.append(np.nan); nonempty.append(False); continue
        s1 = float(m1.sum()); s2 = float(m2.sum())
        if s1 == 0 and s2 == 0:
            dices.append(np.nan); nonempty.append(False); continue
        inter = float(np.logical_and(m1, m2).sum())
        d = 0.0 if (s1 == 0 or s2 == 0) else (2.0 * inter / (s1 + s2))
        dices.append(d); nonempty.append(True)
        inter_sum += inter; sumA += s1; sumB += s2
    total = len(dices)
    if mode == "all": idxs = list(range(total))
    elif mode == "skip_first": idxs = list(range(1, total))
    elif mode == "nonempty":
        try: first = nonempty.index(True, 1)
        except ValueError: idxs = []
        else: idxs = list(range(first, total))
    elif mode == "manual":
        if start_manual is None or start_manual < 0 or start_manual >= total: idxs = []
        else: idxs = list(range(start_manual, total))
    else: idxs = list(range(total))
    idxs = [i for i in idxs if i % max(1,int(interval)) == 0 and not np.isnan(dices[i])]
    dices_arr = np.asarray([dices[i] for i in idxs], dtype=float) if idxs else None
    denom = sumA + sumB
    dice3d = (2.0 * inter_sum / denom) if denom > 0 else None
    return dices_arr, (float(dice3d) if dice3d is not None else None)

def kde_1d(y: np.ndarray, grid_min: float, grid_max: float, num: int=201):
    from scipy.stats import gaussian_kde
    y = y[np.isfinite(y)]
    if y.size < 2: return None, None, None
    kde = gaussian_kde(y)
    grid = np.linspace(grid_min, grid_max, num=num)
    dens = kde(grid)
    idx = int(np.argmax(dens))
    return grid, dens, (float(grid[idx]), float(dens[idx]))

# ============ 文件发现 ============

def iter_latest_pred_meshes(search_dir: str, latest_mode: str="name", only_visual: bool=True):
    for root, _, files in os.walk(search_dir):
        if only_visual and os.path.basename(root) != "visualresults": continue
        plys = [os.path.join(root, f) for f in files if f.lower().endswith(".ply")]
        if not plys: continue
        latest = (max(plys, key=lambda p: os.path.getmtime(p))
                  if latest_mode == "mtime"
                  else max(plys, key=lambda p: os.path.basename(p)))
        yield latest

def auto_find_gt_mesh(root: str) -> Optional[str]:
    cand = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            l = fn.lower()
            if l.endswith("_normalized.ply") or l.endswith("_normalized.stl"):
                cand.append(os.path.join(dirpath, fn))
    if not cand: return None
    cand.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cand[0]

# ============ 主过程 ============

def main():
    ap = argparse.ArgumentParser("Mesh→Uniform-PC & Similarity (core metrics, no color/Profiler)")
    ap.add_argument("--root", default="./data/vertecol/vertecol01", help="数据根目录（含 out/ ...）")
    ap.add_argument("--gt_mesh", default=None, help="手动指定 GT, 留空自动搜 *_normalized.ply|stl")
    ap.add_argument("--search_out", default="out", help="预测结果子目录名（在 root 下）")
    ap.add_argument("--temp_dir", default=None, help="采样点云保存目录；None/空不保存")
    ap.add_argument("--n_samples", type=int, default=100000)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sampler", choices=["even","area"], default="even")
    ap.add_argument("--latest_mode", choices=["name","mtime"], default="name")
    ap.add_argument("--only_visualresults", type=int, default=1)
    ap.add_argument("--apply_denorm", type=int, default=0)
    ap.add_argument("--save_ascii", type=int, default=0)
    ap.add_argument("--whitelist", type=str, default=None)
    ap.add_argument("--export_csv", default=None, help="默认 root/evalue/all_results.csv")
    ap.add_argument("--dice_mode", choices=["all","skip_first","nonempty","manual"], default="skip_first")
    ap.add_argument("--dice_start", type=int, default=0)
    ap.add_argument("--dice_interval", type=int, default=1)
    ap.add_argument("--nc_knn", type=int, default=30)
    ap.add_argument("--nc_signed", type=int, default=0)
    ap.add_argument("--nn_workers", type=int, default=-1)
    ap.add_argument("--kde_max_n", type=int, default=200000)
    args = ap.parse_args()

    root = os.path.abspath(args.root)
    out_dir = os.path.join(root, args.search_out)

    # 反归一化参数
    center = None; scale = None
    if args.apply_denorm:
        rp = os.path.join(root, "slice2pointclouds", "recons_params.json")
        if os.path.exists(rp):
            with open(rp, "r", encoding="utf-8") as f:
                rc = json.load(f)
            center = np.array(rc["normalize_center"], float)
            scale  = float(rc["normalize_scale"])
        else:
            print("[WARN] 未找到 recons_params.json，忽略 --apply_denorm")
    def apply_denorm_mesh(m: trimesh.Trimesh):
        if args.apply_denorm and (center is not None) and (scale is not None):
            m.vertices = (np.asarray(m.vertices) * scale) + center

    # GT
    gt_path = args.gt_mesh or auto_find_gt_mesh(root)
    mesh_gt = load_mesh_if_possible(gt_path) if gt_path else None
    if mesh_gt is None:
        print("[ERR] 未找到 GT（*_normalized.ply|stl 或 --gt_mesh）"); return
    apply_denorm_mesh(mesh_gt)
    print(f"[INFO] 使用 GT: {gt_path}")

    # 预测集合
    cand = list(iter_latest_pred_meshes(out_dir, latest_mode=args.latest_mode, only_visual=bool(args.only_visualresults)))
    if args.whitelist:
        keep = set([s.strip() for s in args.whitelist.split(",") if s.strip()])
        def topdir(p):
            rel = os.path.relpath(os.path.dirname(p), out_dir)
            return rel.split(os.sep)[0]
        cand = [p for p in cand if topdir(p) in keep]
    if not cand:
        print(f"[WARN] {out_dir} 下未发现预测网格"); return

    # 输出 CSV
    csv_out = args.export_csv or os.path.join(root, "evalue", "all_results.csv")
    os.makedirs(os.path.dirname(csv_out), exist_ok=True)

    even_flag = (args.sampler == "even")
    rows = []

    printed_header = False
    for pi, pred_mesh_path in enumerate(cand):
        stem = os.path.splitext(os.path.basename(pred_mesh_path))[0]
        m_pred = load_mesh_if_possible(pred_mesh_path)
        if m_pred is None:
            print(f"[skip] 非网格或异常：{pred_mesh_path}")
            continue
        apply_denorm_mesh(m_pred)

        # 曲率平滑度（一次/mesh）
        smooth = curvature_smoothness_stats(m_pred, args.kde_max_n)

        met_each = []
        nc_abs_each  = []
        nc_sign_each = []

        for r in range(args.repeats):
            s = args.seed + r
            pts_pred = sample_mesh_uniform(m_pred,  args.n_samples, seed=s, even=even_flag)
            pts_gt   = sample_mesh_uniform(mesh_gt, args.n_samples, seed=s, even=even_flag)

            # 可选保存采样点云
            if args.temp_dir and str(args.temp_dir).strip().lower() not in {"none","", "null"}:
                save_dir = os.path.join(os.path.abspath(args.temp_dir), stem)
                os.makedirs(save_dir, exist_ok=True)
                save_points(pts_pred, os.path.join(save_dir, f"pred_r{r:02d}.ply"), ascii=bool(args.save_ascii))
                save_points(pts_gt,   os.path.join(save_dir, f"gt_r{r:02d}.ply"),   ascii=bool(args.save_ascii))

            # 最近邻 + 距离指标
            d_gt2pred, idx_gt2pred, d_pred2gt, idx_pred2gt = pairwise_nn(pts_gt, pts_pred, workers=int(args.nn_workers))
            met_each.append(metrics_from_dists(d_gt2pred, d_pred2gt))

            # NC
            n_gt   = _o3d_estimate_normals(pts_gt,  knn=int(args.nc_knn))
            n_pred = _o3d_estimate_normals(pts_pred, knn=int(args.nc_knn))
            nc_abs, nc_signed = nc_from_indices_both(
                pts_gt, pts_pred, n_gt, n_pred,
                idxR_for_P=idx_pred2gt,   # P->R = pred->gt
                idxP_for_R=idx_gt2pred,   # R->P = gt->pred
                want_signed=bool(args.nc_signed),
            )
            if nc_abs   is None: nc_abs   = float("nan")
            if nc_signed is None: nc_signed = float("nan")
            nc_abs_each.append(nc_abs)
            if int(args.nc_signed) == 1:
                nc_sign_each.append(nc_signed)

        # Dice（一次/mesh）
        dice2d_mean = float("nan"); dice2d_std = float("nan"); dice3d = float("nan")
        dice2d_kde_peak_x = float("nan"); dice2d_kde_peak_y = float("nan")
        dice2d_gauss_mu = float("nan"); dice2d_gauss_sigma = float("nan")
        gt_slice_dir = os.path.join(root, "slices", "images")
        pred_slice_dir = os.path.join(root, "new_slices", stem, "images")
        dices_arr, dice3d_val = compute_dice_stats(gt_slice_dir, pred_slice_dir,
                                                   mode=args.dice_mode,
                                                   start_manual=args.dice_start,
                                                   interval=args.dice_interval)
        if dices_arr is not None and dices_arr.size > 0:
            dice2d_mean = float(np.nanmean(dices_arr))
            dice2d_std  = float(np.nanstd(dices_arr))
        if dice3d_val is not None:
            dice3d = float(dice3d_val)
        if dices_arr is not None and dices_arr.size > 1:
            dice2d_gauss_mu    = float(np.nanmean(dices_arr))
            dice2d_gauss_sigma = float(np.nanstd(dices_arr))
            grid, dens, peak = kde_1d(dices_arr, 0.0, 1.0, num=201)
            if peak is not None:
                dice2d_kde_peak_x, dice2d_kde_peak_y = peak

        # 聚合一行
        row = {
            "stem": stem,
            "n": int(args.n_samples),
            "repeats": int(args.repeats),

            "cd_l1_mean": float(np.mean([m["cd_l1"] for m in met_each])),
            "cd_l1_std":  float(np.std([m["cd_l1"]  for m in met_each], ddof=0)),
            "cd_l2_mean": float(np.mean([m["cd_l2"] for m in met_each])),
            "cd_l2_std":  float(np.std([m["cd_l2"]  for m in met_each], ddof=0)),
            "hd95_mean":  float(np.mean([m["hd95"] for m in met_each])),
            "hd95_std":   float(np.std([m["hd95"]  for m in met_each], ddof=0)),
            "hd_mean":    float(np.mean([m["hd"]   for m in met_each])),
            "hd_std":     float(np.std([m["hd"]    for m in met_each], ddof=0)),

            "nc_mean": float(np.nanmean(nc_abs_each)) if nc_abs_each else float("nan"),
            "nc_std":  float(np.nanstd(nc_abs_each))  if nc_abs_each else float("nan"),
            "nc_signed_mean": float(np.nanmean(nc_sign_each)) if (nc_sign_each and int(args.nc_signed)==1) else float("nan"),
            "nc_signed_std":  float(np.nanstd(nc_sign_each))  if (nc_sign_each and int(args.nc_signed)==1) else float("nan"),

            "curv_kde0": smooth["curv_kde0"],
            "curv_mean": smooth["curv_mean"],
            "curv_std":  smooth["curv_std"],
            "curv_var":  smooth["curv_var"],
            "curv_gauss_mu":    smooth["curv_gauss_mu"],
            "curv_gauss_sigma": smooth["curv_gauss_sigma"],

            "dice2d_mean": dice2d_mean,
            "dice2d_std":  dice2d_std,
            "dice3d":      dice3d,
            "dice2d_kde_peak_x": dice2d_kde_peak_x,
            "dice2d_kde_peak_y": dice2d_kde_peak_y,
            "dice2d_gauss_mu":    dice2d_gauss_mu,
            "dice2d_gauss_sigma": dice2d_gauss_sigma,
        }
        rows.append(row)

        # 终端打印（表头一次 + 每行摘要）
        if not printed_header:
            header_keys = ["stem","cd_l1_mean","cd_l2_mean","hd95_mean","hd_mean",
                           "nc_mean","dice2d_mean","dice3d","curv_kde0","curv_gauss_mu","curv_gauss_sigma"]
            print(",".join(header_keys))
            printed_header = True
        print(",".join([
            stem,
            f"{row['cd_l1_mean']:.6f}",
            f"{row['cd_l2_mean']:.6f}",
            f"{row['hd95_mean']:.6f}",
            f"{row['hd_mean']:.6f}",
            f"{row['nc_mean']:.6f}",
            f"{row['dice2d_mean']:.6f}" if not np.isnan(row['dice2d_mean']) else "nan",
            f"{row['dice3d']:.6f}" if not np.isnan(row['dice3d']) else "nan",
            f"{row['curv_kde0']:.6f}",
            f"{row['curv_gauss_mu']:.6f}",
            f"{row['curv_gauss_sigma']:.6f}",
        ]))

    # 写 CSV
    if rows:
        try:
            import pandas as pd
            df = pd.DataFrame(rows)
            lead = [
                "stem","n","repeats",
                "cd_l1_mean","cd_l1_std","cd_l2_mean","cd_l2_std",
                "hd95_mean","hd95_std","hd_mean","hd_std",
                "nc_mean","nc_std","nc_signed_mean","nc_signed_std",
                "curv_kde0","curv_mean","curv_std","curv_var",
                "curv_gauss_mu","curv_gauss_sigma",
                "dice2d_mean","dice2d_std","dice3d",
                "dice2d_kde_peak_x","dice2d_kde_peak_y",
                "dice2d_gauss_mu","dice2d_gauss_sigma",
            ]
            cols = [c for c in lead if c in df.columns] + [c for c in df.columns if c not in lead]
            df = df[cols]
            os.makedirs(os.path.dirname(csv_out), exist_ok=True)
            df.to_csv(csv_out, index=False, encoding="utf-8-sig")
            print(f"[DONE] 写入 {csv_out}（{len(rows)} 条）")
        except ImportError:
            tsv_out = os.path.splitext(csv_out)[0] + ".txt"
            cols = list(rows[0].keys())
            os.makedirs(os.path.dirname(tsv_out), exist_ok=True)
            with open(tsv_out, "w", encoding="utf-8") as f:
                f.write("\t".join(cols)+"\n")
                for r in rows:
                    f.write("\t".join(str(r.get(c,"")) for c in cols)+"\n")
            print(f"[DONE] 写入 {tsv_out}（{len(rows)} 条，缺少 pandas 退回 TSV）")

if __name__ == "__main__":
    main()
