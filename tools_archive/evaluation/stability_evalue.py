#!/usr/bin/env python3
# -*- coding: utf-8 -*-
from __future__ import annotations
"""
Epoch-wise stability evaluation for SDF-fitted meshes.
- Auto path resolution from --root and --model
- Selectively compute metric groups via --only
- Optional normalization of distance-like metrics by bbox diag D
- Exports CSV + per-metric plots + a stability_summary.json (slopes / CV / topology flips)
- NEW: multi-model overlay plots (read each model's metrics.csv)
- NEW: tick/label/title/legend font sizes & tick density controls

Requirements: numpy, pandas, scipy, trimesh, open3d, matplotlib
"""

import argparse, os, re, json, math
from typing import Optional, Tuple, Dict, List
import numpy as np
import pandas as pd
import trimesh
import open3d as o3d
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, MaxNLocator
from scipy.spatial import cKDTree
from scipy.stats import wasserstein_distance

EPS = 1e-12

# ----------------- 基础工具 -----------------

def natural_sort_key(s: str):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def load_mesh_if_possible(path: str) -> Optional[trimesh.Trimesh]:
    try:
        mesh = trimesh.load_mesh(path, process=False)
    except Exception:
        return None
    if isinstance(mesh, trimesh.Scene):
        geos = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if not geos:
            return None
        mesh = trimesh.util.concatenate(geos)
    if not isinstance(mesh, trimesh.Trimesh):
        return None
    if mesh.vertices is None or len(mesh.vertices) == 0:
        return None
    if mesh.faces is None or len(mesh.faces) == 0:
        return None
    return mesh


def bbox_diag(pts_or_mesh) -> float:
    if isinstance(pts_or_mesh, trimesh.Trimesh):
        v = np.asarray(pts_or_mesh.vertices, dtype=np.float64)
    else:
        v = np.asarray(pts_or_mesh, dtype=np.float64)
    lo, hi = v.min(0), v.max(0)
    return float(np.linalg.norm(hi - lo))


def area_weighted_sample(mesh: trimesh.Trimesh, n: int, seed=0, even=True) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    rng = np.random.default_rng(seed)
    if even:
        pts, face_idx = trimesh.sample.sample_surface_even(mesh, n)
    else:
        pts, face_idx = trimesh.sample.sample_surface(mesh, n)
    pts = pts.astype(np.float64, copy=False)
    if face_idx is None:
        return pts, None
    fn = mesh.face_normals[face_idx] if (mesh.face_normals is not None and len(mesh.face_normals) == len(mesh.faces)) else None
    return pts, fn


def _o3d_estimate_normals(points: np.ndarray, knn: int = 30) -> Optional[np.ndarray]:
    N = points.shape[0]
    k = int(min(max(knn, 3), max(N - 1, 0)))
    if N < 3 or k < 3:
        return None
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k))
    nrms = np.asarray(pcd.normals, dtype=np.float64)
    nrm = np.linalg.norm(nrms, axis=1, keepdims=True) + 1e-12
    return nrms / nrm


def pairwise_nn(a: np.ndarray, b: np.ndarray, workers: int = -1):
    ta, tb = cKDTree(a), cKDTree(b)
    try:
        d_a2b, idx_a2b = tb.query(a, k=1, workers=workers)
        d_b2a, idx_b2a = ta.query(b, k=1, workers=workers)
    except TypeError:
        d_a2b, idx_a2b = tb.query(a, k=1)
        d_b2a, idx_b2a = ta.query(b, k=1)
    return d_a2b, idx_a2b, d_b2a, idx_b2a


def metrics_from_dists(d_ab: np.ndarray, d_ba: np.ndarray) -> Dict[str, float]:
    return {
        "cd_l2": float((d_ab**2).mean() + (d_ba**2).mean()),
        "cd_l1": float(d_ab.mean() + d_ba.mean()),
        "hd95":  float(max(np.percentile(d_ab, 95.0), np.percentile(d_ba, 95.0))),
        "hd":    float(max(d_ab.max(), d_ba.max())),
    }


def fscore_from_dists(d_ab: np.ndarray, d_ba: np.ndarray, tau: float) -> Dict[str, float]:
    prec = float((d_ab < tau).mean())
    rec  = float((d_ba < tau).mean())
    f = 0.0 if (prec + rec) == 0 else (2*prec*rec/(prec+rec))
    return {"prec": prec, "rec": rec, "fscore": f}


def normal_consistency(R: np.ndarray, P: np.ndarray,
                       idxR_for_P: np.ndarray, idxP_for_R: np.ndarray,
                       knn=30) -> Optional[float]:
    nR = _o3d_estimate_normals(R, knn=knn)
    nP = _o3d_estimate_normals(P, knn=knn)
    if nR is None or nP is None:
        return None
    dot1 = np.sum(nP * nR[idxR_for_P], axis=1)
    dot2 = np.sum(nR * nP[idxP_for_R], axis=1)
    return float(0.5 * (np.abs(dot1).mean() + np.abs(dot2).mean()))

# ----------------- 体素化 Dice/IoU（可固定采样） -----------------

def mc_prepare_points(gt_mesh: trimesh.Trimesh, n_pts: int, bb_expand: float = 0.02, seed: int = 0) -> np.ndarray:
    vA = gt_mesh.vertices
    lo, hi = vA.min(0), vA.max(0)
    span = hi - lo
    lo = lo - bb_expand * span
    hi = hi + bb_expand * span
    rng = np.random.default_rng(seed)
    U = rng.random((n_pts, 3))
    P = lo + U * (hi - lo)
    return P.astype(np.float64, copy=False)


def mc_contains(mesh: trimesh.Trimesh, P: np.ndarray, bs: int = 200000) -> np.ndarray:
    out = np.zeros(len(P), dtype=bool)
    for i in range(0, len(P), bs):
        out[i:i+bs] = mesh.contains(P[i:i+bs])
    return out


def dice_iou_from_masks(a: np.ndarray, b: np.ndarray) -> Tuple[float, float]:
    inter = float(np.logical_and(a, b).sum())
    sa, sb = float(a.sum()), float(b.sum())
    dice = 0.0 if (sa + sb) == 0 else (2.0 * inter / (sa + sb))
    union = float(np.logical_or(a, b).sum())
    iou  = 0.0 if union == 0 else (inter / union)
    return dice, iou


def monte_carlo_dice_iou(gt: trimesh.Trimesh, pred: trimesh.Trimesh, n_pts: int, bb_expand: float = 0.02, seed: int = 0) -> Tuple[float, float]:
    P = mc_prepare_points(gt, n_pts=n_pts, bb_expand=bb_expand, seed=seed)
    a = mc_contains(gt, P)
    b = mc_contains(pred, P)
    return dice_iou_from_masks(a, b)

# ----------------- 曲率与分布差异 -----------------

def gaussian_curvature_with_area_vectorized(mesh: trimesh.Trimesh):
    v = np.asarray(mesh.vertices, dtype=np.float64)
    f = np.asarray(mesh.faces, dtype=np.int64)
    if len(f) == 0 or len(v) == 0:
        return np.array([]), np.array([])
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


def curvature_wasserstein(K1: np.ndarray, A1: np.ndarray,
                          K2: np.ndarray, A2: np.ndarray) -> float:
    # |K| 的面积加权分布之间的 1-Wasserstein
    if K1.size < 2 or K2.size < 2:
        return float("nan")
    K1 = np.abs(K1); K2 = np.abs(K2)
    w1 = np.maximum(A1, 0.0).astype(np.float64, copy=False)
    w2 = np.maximum(A2, 0.0).astype(np.float64, copy=False)
    s1, s2 = w1.sum(), w2.sum()
    if s1 <= 0 or s2 <= 0:
        return float("nan")
    w1 = w1 / s1
    w2 = w2 / s2
    try:
        return float(wasserstein_distance(K1, K2, u_weights=w1, v_weights=w2))
    except Exception:
        return float("nan")

# ----------------- SDF 窄带 RMS（网格带符号距离近似） -----------------

def signed_distance_points_to_mesh(mesh: trimesh.Trimesh, Q: np.ndarray, batch=200000) -> np.ndarray:
    """
    Robust signed distance from points to mesh.
    1) Prefer trimesh.proximity.signed_distance (function or PQ method)
    2) Fallback: closest_point (unsigned) + mesh.contains sign
    3) Last resort: nearest-vertex KDTree + contains sign
    Note: contains/sign may be unreliable for non-watertight meshes.
    """
    sdf = np.zeros(len(Q), dtype=np.float64)

    # Try to obtain a signed_distance callable (function or PQ method)
    sd_func = getattr(trimesh.proximity, "signed_distance", None)
    pq = None
    if sd_func is None:
        try:
            pq = trimesh.proximity.ProximityQuery(mesh)
            sd_func = getattr(pq, "signed_distance", None)
        except Exception:
            pq = None

    for i in range(0, len(Q), batch):
        P = Q[i:i+batch]
        # ---- Best path: native signed_distance (vectorized) ----
        if sd_func is not None:
            try:
                sd = sd_func(P)
                sd = np.asarray(sd, dtype=np.float64).reshape(-1)
                sdf[i:i+batch] = sd
                continue
            except Exception:
                pass  # fall through to fallback

        # ---- Fallback: unsigned via closest_point + sign via contains ----
        try:
            cp, dist, tri = trimesh.proximity.closest_point(mesh, P)
            inside = mesh.contains(P)
            s = np.where(inside, -1.0, 1.0)
            sdf[i:i+batch] = dist * s
            continue
        except Exception:
            pass

        # ---- Last resort: nearest-vertex KDTree (rough) + sign ----
        try:
            from scipy.spatial import cKDTree as _KD
            V = np.asarray(mesh.vertices, dtype=np.float64)
            kd = _KD(V)
            dist, _ = kd.query(P, k=1)
            try:
                inside = mesh.contains(P)
            except Exception:
                inside = np.zeros(len(P), dtype=bool)
            s = np.where(inside, -1.0, 1.0)
            sdf[i:i+batch] = dist * s
        except Exception:
            # If everything fails, leave zeros (should not happen normally)
            pass

    return sdf


def build_narrowband_probes_from_gt(gt: trimesh.Trimesh, n_probe: int, eps_ratio: float, seed: int = 0) -> np.ndarray:
    # 在 GT 表面附近 [-eps, +eps] 的薄层中均匀采样
    D = bbox_diag(gt)
    eps = eps_ratio * D
    pts, face_n = area_weighted_sample(gt, n_probe, seed=seed, even=False)
    if face_n is None:
        n = _o3d_estimate_normals(pts, knn=30)
        face_n = n if n is not None else np.tile(np.array([[0,0,1.0]]), (len(pts),1))
    rng = np.random.default_rng(seed)
    t = rng.uniform(-eps, eps, size=(len(pts), 1))
    Q = pts + t * face_n
    return Q.astype(np.float64, copy=False)

# ----------------- 拓扑与全局量 -----------------

def global_shape_stats(mesh: trimesh.Trimesh) -> Dict[str, float]:
    v = int(len(mesh.vertices)); f = int(len(mesh.faces))
    try:
        e = int(len(mesh.edges_unique))
    except Exception:
        e = np.nan
    comps = len(mesh.split(only_watertight=False))
    area = float(mesh.area) if mesh.area is not None else np.nan
    euler = float(v - e + f) if e == e else np.nan
    watertight = bool(mesh.is_watertight)
    # 体积：仅对 watertight 可信
    try:
        vol = float(mesh.volume) if watertight else float("nan")
    except Exception:
        vol = float("nan")
    return {
        "verts": float(v), "faces": float(f), "edges": float(e),
        "components": float(comps),
        "area": area, "volume": vol, "euler": euler,
        "watertight": 1.0 if watertight else 0.0
    }

# ----------------- 文件发现与路径 -----------------

def auto_find_gt_mesh(root: str) -> Optional[str]:
    cand = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            l = fn.lower()
            if l.endswith("_normalized.ply") or l.endswith("_normalized.stl"):
                cand.append(os.path.join(dirpath, fn))
    if not cand:
        return None
    cand.sort(key=lambda p: os.path.getmtime(p), reverse=True)
    return cand[0]


def collect_pred_meshes(pred_dir: str, model: str) -> List[Tuple[str,int]]:
    """
    返回 [(path, epoch), ...]，按 epoch 升序
    支持形如 model_00002000_0.ply / model_2000_*.ply 等
    """
    files = [f for f in os.listdir(pred_dir) if f.lower().endswith(".ply")]
    out = []
    pat = re.compile(rf"^{re.escape(model)}_(\d+).*\.ply$", re.IGNORECASE)
    for fn in files:
        m = pat.match(fn)
        if not m:
            continue
        ep = int(m.group(1))
        out.append((os.path.join(pred_dir, fn), ep))
    out.sort(key=lambda x: x[1])
    return out

# ----------------- 绘图 -----------------

def save_curve(xs: List[float], ys: List[float], out_png: str,
               title: str, xlabel="Iteration", ylabel="", ylog=False,
               font=None, x_tick_step=0, y_tick_nbins=0, legend_size=None):
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.figure(figsize=(6.8, 4.0), dpi=600)
    ax = plt.gca()
    ax.plot(xs, ys, marker="o", linewidth=1.6, markersize=3)

    if ylog:
        ax.set_yscale("log")
    ax.set_xlabel(xlabel, fontsize=(font["label"] if font else None))
    ax.set_ylabel(ylabel, fontsize=(font["label"] if font else None))
    ax.set_title(title, fontsize=(font["title"] if font else None))
    ax.grid(True, alpha=0.3)

    # 刻度字号
    ax.tick_params(axis='both', which='major', labelsize=(font["tick"] if font else None))

    # 刻度密度控制
    if x_tick_step and x_tick_step > 0:
        ax.xaxis.set_major_locator(MultipleLocator(base=x_tick_step))
    if y_tick_nbins and y_tick_nbins > 0:
        ax.yaxis.set_major_locator(MaxNLocator(nbins=int(y_tick_nbins)))

    plt.tight_layout()
    plt.savefig(out_png)
    plt.close()




# ----------------- 主流程 -----------------

def main():
    ap = argparse.ArgumentParser("Epoch-wise Mesh Stability")
    ap.add_argument("--root", default='./data/liver/liver_interval25/liver06', help="实验根目录（自动推导 3 条路径）")
    ap.add_argument("--model", default='sdf_full', help="比如 sdf_e_full")
    ap.add_argument("--gt_mesh", default=None, help="可覆盖自动搜索 *_normalized.(ply|stl)")
    ap.add_argument("--pred_dir", default=None, help="可覆盖 {root}/out/{model}/visualresults")
    ap.add_argument("--out_dir",  default=None, help="可覆盖 {root}/evalue/{first_pred_stem}")
    ap.add_argument("--n_samples", type=int, default=100000, help="CD/F-score/NC 的表面采样数")
    ap.add_argument("--nn_workers", type=int, default=-1)
    ap.add_argument("--nc_knn", type=int, default=30)
    ap.add_argument("--fscore_pct", type=float, nargs="+", default=[0.5], help="F-score 阈值(%% of D)，如 0.25 0.5 1.0")
    ap.add_argument("--mc_points", type=int, default=200000, help="体素化 Dice/IoU 的蒙特卡洛点数")
    ap.add_argument("--mc_fixed", action="store_true", help="体素Dice/IoU使用固定采样点（可提高稳定性判定的可比性）")
    ap.add_argument("--nb_probe", type=int, default=80000, help="SDF窄带探针点数")
    ap.add_argument("--nb_eps", type=float, default=1.0, help="窄带厚度（%% of D）")
    ap.add_argument("--plots_subdir", default="plots", help="曲线图子目录名")
    ap.add_argument("--seed", type=int, default=0)

    # ---- 计算项选择（按组开关） ----
    ap.add_argument("--only", nargs="+",
                    default=["core", "self"],
                    choices=["core", "voxel", "curv", "sdfnb", "self", "topo", "all"],
                    help="选择要计算的组: core(对GT的CD/HD/F/NC) voxel(Dice/IoU) curv(曲率W1) sdfnb(窄带SDF RMS) self(相邻自差) topo(拓扑/全局); all=全开")
    ap.add_argument("--normalize_by_D", action="store_true",
                    help="将距离类指标按包围盒对角线 D 归一化（推荐开启便于不同case/尺度可比）")
    ap.add_argument("--stability_tail", type=int, default=10,
                    help="判稳统计使用末尾多少个epoch（若<=0则用末尾10%%，至少5个）")

    # ---- 字体与刻度密度 ----
    ap.add_argument("--tick_size", type=int, default=16, help="坐标刻度字号")
    ap.add_argument("--label_size", type=int, default=16, help="坐标轴标签字号")
    ap.add_argument("--title_size", type=int, default=12, help="图标题字号")
    ap.add_argument("--legend_size", type=int, default=16, help="图例字号（仅叠加图使用）")
    ap.add_argument("--x_tick_step", type=int, default=0, help="x轴主刻度步长（epoch）。0 表示自动")
    ap.add_argument("--y_tick_nbins", type=int, default=0, help="y轴刻度最大等分数。0 表示自动")

    # ---- 多模型对比（读取各自 CSV 叠加绘制）----
    ap.add_argument("--compare_models", nargs="+", default=["sdf_e_full", "sdf_e_io_j_n_full"],
                    help="额外要对比的其它模型名（与 --model 所在模型一起叠加绘图），例如：--compare_models sdf_full sdf_e_full")
    ap.add_argument("--compare_cols", nargs="+", default=None,
                    help="要叠加对比的列名，默认：self_cd_l1 self_hd95 sdf_rms_to_prev curvW1_to_prev cd_l1 hd95 dice3d nc")
    ap.add_argument("--compare_out", default="compare",
                    help="多模型对比图片的输出子目录名（位于 root 下）")
    

    ap.add_argument(
        "--legend_alias",
        nargs="+",
        default=['sdf_full = Baseline', 'sdf_e_full = Baseline + EA' , 'sdf_e_io_j_n_full = Baseline + All'],
        help="自定义图例文字，格式 name=Label，可传多个。例如：--legend_alias sdf_full=Baseline sdf_e_full='Edge Only' sdf_e_io_j_n_full=Ours"
    )
    ap.add_argument(
        "--legend_loc",
        default="best",
        help="图例位置（matplotlib loc），如 'best' | 'upper right' | 'lower left'..."
    )
    ap.add_argument(
        "--legend_ncol",
        type=int,
        default=0,
        help="图例列数；0 表示自动"
    )


    args = ap.parse_args()


    def _parse_alias(pairs):
        amap = {}
        if not pairs: 
            return amap
        for s in pairs:
            if "=" in s:
                k, v = s.split("=", 1)
                amap[k.strip()] = v.strip()
        return amap

    alias_map = _parse_alias(args.legend_alias)



    font = {"tick": args.tick_size, "label": args.label_size, "title": args.title_size, "legend": args.legend_size}

    root = os.path.abspath(args.root)
    model = args.model

    want = set(args.only) if "all" not in args.only else {"core","voxel","curv","sdfnb","self","topo"}
    EN = {
        "core":  "core"  in want,
        "voxel": "voxel" in want,
        "curv":  "curv"  in want,
        "sdfnb": "sdfnb" in want,
        "self":  "self"  in want,
        "topo":  "topo"  in want,
    }

    # 1) GT
    gt_path = args.gt_mesh or auto_find_gt_mesh(root)
    if not gt_path or not os.path.exists(gt_path):
        print("[ERR] 未找到 GT（*_normalized.ply|stl 或 --gt_mesh）"); return
    mesh_gt = load_mesh_if_possible(gt_path)
    if mesh_gt is None:
        print(f"[ERR] GT 非法: {gt_path}"); return
    print(f"[INFO] 使用 GT: {gt_path}")

    # 2) 预测目录
    pred_dir = args.pred_dir or os.path.join(root, "out", model, "visualresults")
    if not os.path.isdir(pred_dir):
        print(f"[ERR] 预测目录不存在: {pred_dir}"); return
    pred_list = collect_pred_meshes(pred_dir, model)
    if not pred_list:
        print(f"[ERR] 目录下未发现 {model}_*.ply: {pred_dir}"); return

    # 3) 输出目录
    first_stem = os.path.splitext(os.path.basename(pred_list[0][0]))[0]
    out_dir = args.out_dir or os.path.join(root, "evalue", first_stem)
    os.makedirs(out_dir, exist_ok=True)
    plots_dir = os.path.join(out_dir, args.plots_subdir)
    os.makedirs(plots_dir, exist_ok=True)
    csv_path = os.path.join(out_dir, "metrics.csv")

    # 常量尺度
    D = bbox_diag(mesh_gt)

    # 预生成：SDF 窄带探针（固定）
    Q = None
    if EN["sdfnb"]:
        nb_eps_ratio = args.nb_eps * 0.01
        Q = build_narrowband_probes_from_gt(mesh_gt, args.nb_probe, nb_eps_ratio, seed=args.seed)

    # 预生成：体素Dice/IoU的 Monte Carlo 点（可固定）
    P_mc = None
    if EN["voxel"] and args.mc_fixed:
        P_mc = mc_prepare_points(mesh_gt, n_pts=args.mc_points, bb_expand=0.02, seed=args.seed)

    # 遍历 epoch
    records = []
    prev_mesh = None
    prev_sdf = None  # SDF窄带前一轮

    for path, ep in pred_list:
        m = load_mesh_if_possible(path)
        if m is None:
            print(f"[skip] 非法网格：{path}")
            continue

        # 统一表面采样（用于 CD / F-score / NC）
        pts_pred, _ = area_weighted_sample(m, args.n_samples, seed=args.seed + ep, even=True)
        pts_gt,   _ = area_weighted_sample(mesh_gt, args.n_samples, seed=args.seed + ep, even=True)

        # ---- 核心对GT: CD/HD/F/NC ----
        met = {}
        f_scores = {}
        nc_val = None
        if EN["core"]:
            d_gt2p, idx_gt2p, d_p2gt, idx_p2gt = pairwise_nn(pts_gt, pts_pred, workers=int(args.nn_workers))
            met = metrics_from_dists(d_gt2p, d_p2gt)
            if args.normalize_by_D:
                for k in ("cd_l1","cd_l2","hd95","hd"):
                    if k in met:
                        met[k] = float(met[k] / max(D, EPS))
            for pct in args.fscore_pct:
                tau = (pct * 0.01) * D
                fr = fscore_from_dists(d_gt2p, d_p2gt, tau)
                f_scores[f"f@{pct:.2f}%"] = fr["fscore"]
            nc_val = normal_consistency(pts_gt, pts_pred, idxR_for_P=idx_p2gt, idxP_for_R=idx_gt2p, knn=args.nc_knn)

        # ---- 体素化 Dice/IoU ----
        dice3d = iou3d = float("nan")
        if EN["voxel"]:
            if P_mc is None:
                dice3d, iou3d = monte_carlo_dice_iou(mesh_gt, m, n_pts=args.mc_points, bb_expand=0.02, seed=args.seed)
            else:
                a = mc_contains(mesh_gt, P_mc)
                b = mc_contains(m, P_mc)
                dice3d, iou3d = dice_iou_from_masks(a, b)

        # ---- 曲率分布差异 ----
        curv_W1_gt = curv_W1_prev = float("nan")
        if EN["curv"]:
            Kp, Ap = gaussian_curvature_with_area_vectorized(m)
            Kg, Ag = gaussian_curvature_with_area_vectorized(mesh_gt)
            curv_W1_gt = curvature_wasserstein(Kp, Ap, Kg, Ag)
            if prev_mesh is not None:
                Kprev, Aprev = gaussian_curvature_with_area_vectorized(prev_mesh)
                curv_W1_prev = curvature_wasserstein(Kp, Ap, Kprev, Aprev)

        # ---- SDF 窄带 RMS（近似：带符号网格距离） ----
        sdf_rms_prev = float("nan")
        if EN["sdfnb"] and Q is not None:
            sdf_t = signed_distance_points_to_mesh(m, Q, batch=200000)
            if prev_sdf is not None:
                diff = sdf_t - prev_sdf
                sdf_rms_prev = float(np.sqrt(np.mean(diff*diff)))
                if args.normalize_by_D:
                    sdf_rms_prev /= max(D, EPS)
            prev_sdf = sdf_t

        # ---- 自身相邻差分（不依赖 GT） ----
        self_cd_l1 = self_hd95 = self_f = float("nan")
        if EN["self"] and prev_mesh is not None:
            p_prev, _ = area_weighted_sample(prev_mesh, args.n_samples, seed=args.seed + ep + 13, even=True)
            d_prev2cur, _, d_cur2prev, _ = pairwise_nn(p_prev, pts_pred, workers=int(args.nn_workers))
            smet = metrics_from_dists(d_prev2cur, d_cur2prev)
            self_cd_l1 = smet["cd_l1"]; self_hd95 = smet["hd95"]
            if args.normalize_by_D:
                self_cd_l1 /= max(D, EPS); self_hd95 /= max(D, EPS)
            tau = (args.fscore_pct[0] * 0.01) * D
            self_f = fscore_from_dists(d_prev2cur, d_cur2prev, tau)["fscore"]

        # ---- 拓扑/全局量 ----
        area_pred = volume_pred = components_pred = euler_pred = float("nan"); watertight_pred = 0.0
        if EN["topo"]:
            gstats_pred = global_shape_stats(m)
            area_pred = gstats_pred["area"]; volume_pred = gstats_pred["volume"]
            components_pred = gstats_pred["components"]; watertight_pred = gstats_pred["watertight"]
            euler_pred = gstats_pred["euler"]

        rec = {
            "epoch": ep,
            # core
            "cd_l1": met.get("cd_l1", float("nan")),
            "cd_l2": met.get("cd_l2", float("nan")),
            "hd95":  met.get("hd95", float("nan")),
            "hd":    met.get("hd", float("nan")),
            "nc":    (float("nan") if nc_val is None else nc_val),
            # voxel
            "dice3d": dice3d, "iou3d": iou3d,
            # topo/global
            "area_pred": area_pred, "volume_pred": volume_pred,
            "components_pred": components_pred, "watertight_pred": watertight_pred,
            "euler_pred": euler_pred,
            # F-scores
            **{k: v for k, v in f_scores.items()},
            # curvature
            "curvW1_to_gt": curv_W1_gt, "curvW1_to_prev": curv_W1_prev,
            # SDF narrowband
            "sdf_rms_to_prev": sdf_rms_prev,
            # self-diff
            "self_cd_l1": self_cd_l1, "self_hd95": self_hd95, "self_f": self_f,
        }
        records.append(rec)

        def _s(x):
            return (0.0 if (x != x) else x)  # NaN -> 0 for printing
        # 打印进度
        fkey = f"f@{args.fscore_pct[0]:.2f}%"
        print(f"[OK] epoch {ep:8d} | cd_l1={_s(rec['cd_l1']):.6f} hd95={_s(rec['hd95']):.6f} "
              f"{fkey}={_s(rec.get(fkey, float('nan'))):.4f} dice3d={_s(rec['dice3d']):.4f} "
              f"sdfRMSΔ={_s(rec['sdf_rms_to_prev']):.2e}")

        # 滚动缓存
        prev_mesh = m

    # 导出 CSV
    if len(records) == 0:
        print("[ERR] 没有有效记录，退出。")
        return
    df = pd.DataFrame(records).sort_values("epoch")
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[DONE] CSV -> {csv_path}")

    # 画曲线（每项单独一图）
    xs = df["epoch"].tolist()

    def plot_col(col, ylabel=None, log=False, pretty=None):
        if col not in df.columns:
            return
        ys = df[col].astype(float).tolist()
        # 若全NaN则不画
        if not np.isfinite(ys).any():
            return
        ttl = pretty if pretty else col
        save_curve(xs, ys, os.path.join(plots_dir, f"{col}.png"), ttl,
                   ylabel=ylabel or col, ylog=log, font=font,
                   x_tick_step=args.x_tick_step, y_tick_nbins=args.y_tick_nbins)

    # 主线
    plot_col("cd_l1", "CD-L1" + (" / D" if args.normalize_by_D else ""))
    plot_col("cd_l2", "CD-L2" + (" / D^2" if args.normalize_by_D else ""))
    plot_col("hd95",  "HD95" + (" / D" if args.normalize_by_D else ""))
    plot_col("hd",    "HD (max)" + (" / D" if args.normalize_by_D else ""))
    plot_col("nc",    "Normal Consistency (abs-dot)")
    plot_col("dice3d","Dice (Monte Carlo)")
    plot_col("iou3d", "IoU (Monte Carlo)")
    plot_col("area_pred","Area")
    plot_col("volume_pred","Volume")
    plot_col("components_pred","#Components")
    plot_col("euler_pred","Euler characteristic")
    plot_col("watertight_pred","Watertight(0/1)")

    # F-score 多阈值
    for pct in args.fscore_pct:
        col = f"f@{pct:.2f}%"
        plot_col(col, f"F-score @{pct:.2f}%D")

    # 曲率与 SDF 窄带
    plot_col("curvW1_to_gt", "Wasserstein-1(|K|) to GT")
    plot_col("curvW1_to_prev", "Wasserstein-1(|K|) to prev")
    plot_col("sdf_rms_to_prev", "SDF narrow-band RMS to prev" + (" / D" if args.normalize_by_D else ""))

    # 自身相邻
    plot_col("self_cd_l1", "CD-L1 (prev vs cur)" + (" / D" if args.normalize_by_D else ""))
    plot_col("self_hd95",  "HD95 (prev vs cur)" + (" / D" if args.normalize_by_D else ""))
    plot_col("self_f",     f"F-score(prev,cur) @{args.fscore_pct[0]:.2f}%D")

    print(f"[DONE] Plots -> {plots_dir}")

    # ---------------- 判稳摘要 ----------------
    def _tail_k(n, tail):
        if tail and tail > 0:
            k = min(tail, n)
        else:
            k = max(5, int(math.ceil(0.10 * n)))  # 末尾10%，至少5
        return max(1, k)

    def _slope(xs, ys):
        xs = np.asarray(xs, dtype=float); ys = np.asarray(ys, dtype=float)
        if len(xs) >= 2 and np.isfinite(ys).any():
            mask = np.isfinite(ys)
            if mask.sum() >= 2:
                return float(np.polyfit(xs[mask], ys[mask], 1)[0])
        return float("nan")

    def _cv(ys):
        ys = np.asarray(ys, dtype=float)
        ys = ys[np.isfinite(ys)]
        if ys.size == 0:
            return float("nan")
        mu = float(np.mean(ys)); sd = float(np.std(ys))
        return float(sd / (abs(mu) + 1e-12))

    tail_k = _tail_k(len(df), args.stability_tail)
    dft = df.tail(tail_k)
    xs_t = dft["epoch"].to_list()

    # 这些量越小越稳
    keys_small_is_stable = [k for k in [
        "self_cd_l1","self_hd95","sdf_rms_to_prev","curvW1_to_prev",
        "cd_l1","hd95"
    ] if k in df.columns]

    summary = {}
    for k in keys_small_is_stable:
        ys = dft[k].astype(float).to_list()
        summary[k] = {
            "slope": _slope(xs_t, ys),           # 趋势斜率 ~ 0 为稳
            "cv": _cv(ys),                       # 末段变异系数小为稳
            "last": float(ys[-1]) if len(ys) else float("nan"),
        }

    # 拓扑跳变（越少越稳）
    topo_flips = None
    comp_changes = None
    if "watertight_pred" in df.columns:
        wt = df["watertight_pred"].astype(float).fillna(0.0).to_numpy()
        topo_flips = int(np.nansum(np.diff(wt) != 0))
    if "components_pred" in df.columns:
        comp = df["components_pred"].astype(float).ffill().to_numpy()
        comp_changes = int(np.nansum(np.diff(comp) != 0))
    summary["topology"] = {"watertight_flips": topo_flips, "components_changes": comp_changes}

    # 启发式“稳态分数”(0~1)
    weights = {"self_cd_l1":3.0, "sdf_rms_to_prev":3.0, "self_hd95":2.0, "curvW1_to_prev":2.0, "cd_l1":1.0, "hd95":1.0}
    score_parts = []
    for k, w in weights.items():
        if k in summary and np.isfinite(summary[k]["cv"]) and np.isfinite(summary[k]["slope"]) and np.isfinite(summary[k]["last"]):
            s = math.exp(-abs(summary[k]["slope"]) / (1e-6 + abs(summary[k]["last"]) + 1e-12)) * math.exp(-summary[k]["cv"])
            score_parts.append(s ** w)
    topo_penalty = 1.0
    if topo_flips is not None:
        topo_penalty *= math.exp(-0.7 * topo_flips)
    if comp_changes is not None:
        topo_penalty *= math.exp(-0.2 * comp_changes)
    stability_score = (np.prod(score_parts) ** (1.0 / max(1, len(score_parts)))) * topo_penalty if score_parts else 0.0
    summary["stability_score_0to1"] = float(max(0.0, min(1.0, stability_score)))

    with open(os.path.join(out_dir, "stability_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("[STABILITY]")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("[TIP] 末期稳定：看相邻差分（self_* / sdf_rms_to_prev / curvW1_to_prev）是否持续很小且斜率≈0；\n     同时无拓扑翻转，面积/体积斜率≈0；对GT指标进入平台期。")

    # -------------- 多模型叠加对比（基于已生成 CSV） --------------
    if args.compare_models:
        models = [model] + list(args.compare_models)
        df_map: Dict[str, pd.DataFrame] = {}

        def _evalue_csv_for(m: str) -> Optional[str]:
            pred_dir_m = args.pred_dir if (m == model and args.pred_dir) else os.path.join(root, "out", m, "visualresults")
            if not os.path.isdir(pred_dir_m):
                print(f"[WARN] 对比模型 {m} 的预测目录不存在：{pred_dir_m}")
                return None
            plist = collect_pred_meshes(pred_dir_m, m)
            if not plist:
                print(f"[WARN] 对比模型 {m} 未找到 {m}_*.ply：{pred_dir_m}")
                return None
            first_stem_m = os.path.splitext(os.path.basename(plist[0][0]))[0]
            return os.path.join(root, "evalue", first_stem_m, "metrics.csv")

        for m in models:
            csvm = _evalue_csv_for(m)
            if not csvm or not os.path.exists(csvm):
                print(f"[WARN] 跳过 {m}：未找到 CSV {csvm}（请先单独跑一遍生成它）")
                continue
            try:
                dfm = pd.read_csv(csvm)
                if "epoch" not in dfm.columns:
                    print(f"[WARN] 跳过 {m}：CSV 缺少 epoch 列：{csvm}")
                    continue
                df_map[m] = dfm.sort_values("epoch")
            except Exception as e:
                print(f"[WARN] 读取 {m} 的 CSV 失败：{csvm}，原因：{e}")

        if not df_map:
            print("[WARN] 未收集到任何可用对比 CSV，结束。")
            return

        cmp_dir = os.path.join(root, args.compare_out)
        os.makedirs(cmp_dir, exist_ok=True)

        cols = args.compare_cols or ["self_cd_l1","self_hd95","sdf_rms_to_prev",
                                     "curvW1_to_prev","cd_l1","hd95","dice3d","nc"]

        def _overlay(col: str, ylabel: str = None, ylog: bool = False):
            any_ok = False
            plt.figure(figsize=(7.6, 4.4), dpi=600)
            ax = plt.gca()
            for m, dfm in df_map.items():
                if col in dfm.columns and dfm[col].astype(float).pipe(np.isfinite).any():

                    label = alias_map.get(m, m)   # 没有别名就用原模型名
                    ax.plot(dfm["epoch"], dfm[col], label=label, linewidth=1.8)

                    any_ok = True
            if not any_ok:
                plt.close()
                return
            if ylog:
                ax.set_yscale("log")
            ax.set_xlabel("epoch", fontsize=font["label"])
            ax.set_ylabel(ylabel or col, fontsize=font["label"])
            # ax.set_title(f"{col} (multi-model)", fontsize=font["title"])
            ax.grid(True, alpha=0.3)
            ax.tick_params(axis='both', which='major', labelsize=font["tick"])
            if args.x_tick_step and args.x_tick_step > 0:
                ax.xaxis.set_major_locator(MultipleLocator(base=args.x_tick_step))
            if args.y_tick_nbins and args.y_tick_nbins > 0:
                ax.yaxis.set_major_locator(MaxNLocator(nbins=int(args.y_tick_nbins)))


            lg = ax.legend(
                loc=args.legend_loc,
                frameon=True,
                prop={'size': font["legend"]},
                ncol=(args.legend_ncol if args.legend_ncol > 0 else 1)
            )

            plt.tight_layout()
            out_png = os.path.join(cmp_dir, f"{col}.png")
            plt.savefig(out_png)
            plt.close()
            print(f"[COMPARE] {col} -> {out_png}")

        for c in cols:
            _overlay(c, ylabel=c, ylog=False)

        print(f"[DONE] Multi-model comparison plots -> {cmp_dir}")
        print("[NOTE] 请确保所有模型的 CSV 是在相同设置下产生（尤其是 --normalize_by_D / --fscore_pct / --seed / --mc_fixed），"
              "否则对比曲线在尺度或采样上可能不完全一致。")


if __name__ == "__main__":
    main()
