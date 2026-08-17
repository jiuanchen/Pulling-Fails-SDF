# #!/usr/bin/env python3
# # -*- coding: utf-8 -*-

# import os, json, random, argparse, warnings
# from pathlib import Path
# from datetime import timedelta
# from typing import Dict, List, Tuple, Optional

# import cv2
# import numpy as np
# import open3d as o3d
# import pandas as pd
# import imageio.v2 as imageio
# from scipy.spatial.transform import Rotation as R
# import trimesh


# # -------------------- 基础 I/O 与几何 --------------------

# def load_probe_from_json(path):
#     with open(path, 'r') as f:
#         cfg = json.load(f)
#     p = cfg.get("probe")

#     U    = np.array(p["U"], dtype=float)
#     V    = np.array(p["V"], dtype=float)
#     drow = float(p["drow"])
#     dcol = float(p["dcol"])
#     P0   = np.array(p["P0"], dtype=float)

#     if U.shape != (3,) or V.shape != (3,) or P0.shape != (3,):
#         raise ValueError("U, V, P0 都应是长度为 3 的列表")
#     return U, V, drow, dcol, P0


# def read_robot_data(txt_path):
#     df = pd.read_csv(txt_path, sep="\t", header=0, engine="python")
#     if not pd.api.types.is_datetime64_any_dtype(df["Timestamp"]):
#         df["Timestamp"] = pd.to_datetime(
#             df["Timestamp"], format="%Y-%m-%d %H:%M:%S.%f", errors="coerce"
#         )
#     return df


# def get_pose_for_stem(stem, robot_df, delay_ms):
#     ts = pd.to_datetime(stem, format="%Y%m%d%H%M%S%f") - timedelta(milliseconds=delay_ms)
#     idx = (robot_df["Timestamp"] - ts).abs().idxmin()
#     row = robot_df.iloc[idx]
#     return row[["x", "y", "z", "rx", "ry", "rz"]].to_numpy(float)


# def build_transform(pose, degrees=True):
#     t = np.asarray(pose[:3], float)
#     Rm = R.from_euler("xyz", pose[3:], degrees=degrees).as_matrix()
#     return t, Rm


# def pixel_to_ee(rows, cols, h, w, probe):
#     U, V, drow, dcol, P0 = probe
#     v = (cols - w/2) * dcol
#     u = rows * drow
#     return (np.outer(v, V) + np.outer(u, U) + P0)


# def write_ply_np(points, path):
#     if points.size == 0:
#         warnings.warn(f"{path} empty, skipped.")
#         return
#     pc = trimesh.points.PointCloud(points)
#     Path(path).parent.mkdir(parents=True, exist_ok=True)
#     pc.export(path)


# def write_ply_with_normals(points: np.ndarray, path: str, ascii: bool=False, knn: int=30) -> int:
#     """
#     将点云写出为带法向的 PLY。若 points 为空则跳过。
#     返回写出的点数。
#     """
#     if points.size == 0:
#         warnings.warn(f"{path} empty, skipped.")
#         return 0
#     pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
#     pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=max(3, int(knn))))
#     # 如需一致方向可启用下行（会更慢）：
#     # pcd.orient_normals_consistent_tangent_plane(max(10, int(knn)))
#     Path(path).parent.mkdir(parents=True, exist_ok=True)
#     ok = o3d.io.write_point_cloud(str(path), pcd, write_ascii=ascii)
#     if not ok:
#         raise RuntimeError(f"写出失败：{path}")
#     return np.asarray(pcd.points).shape[0]


# def masks_from_png(img_dir, posetype='meta'):
#     masks = []
#     if posetype == 'meta':
#         for p in sorted(img_dir.glob("slice_*.png")):
#             mask = imageio.imread(p)
#             masks.append((p.stem, mask))
#     else:
#         for p in sorted(img_dir.glob("*.png")):
#             mask = imageio.imread(p)
#             masks.append((p.stem, mask))
#     return masks


# def canny_edges(mask, th1=50, th2=150):
#     return cv2.Canny((mask > 0).astype(np.uint8) * 255, th1, th2) > 0


# # -------------------- 归一化与下采样 --------------------

# def downsample_points(pts, cfg):
#     if cfg is None or pts.size == 0:
#         return pts
#     method = cfg.get("method", "voxel")
#     tgt = cfg.get("target_num")
#     if tgt is None:
#         return pts
#     if method == "random":
#         m = pts.shape[0]
#         if m <= tgt:
#             return pts
#         idx = np.random.choice(m, tgt, replace=False)
#         return pts[idx]
#     if method == "voxel":
#         voxel = cfg.get("voxel_size", None)
#         if voxel is None:
#             bb = pts.max(0) - pts.min(0)
#             voxel = (bb.prod() / max(tgt, 1)) ** (1 / 3) if (bb > 0).all() else 1e9
#         pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts))
#         down = pcd.voxel_down_sample(voxel)
#         return np.asarray(down.points)
#     raise ValueError(f"Unknown method {method}")


# def normalize_sets(arrs: List[np.ndarray]):
#     non_empty = [a for a in arrs if a.size > 0]
#     if not non_empty:
#         return np.zeros(3), 1.0
#     all_pts = np.vstack(non_empty)
#     c = (all_pts.max(0) + all_pts.min(0)) / 2
#     s = (all_pts.max(0) - all_pts.min(0)).max() / 2 or 1.0
#     for a in arrs:
#         if a.size > 0:
#             a -= c
#             a /= s
#     return c, s


# def compute_sampled_indices_v1(n_frames, interval, jitter):
#     if n_frames <= 0:
#         return set()
#     idx = 1
#     sampled = [idx]
#     while True:
#         step = interval + random.randint(-jitter, jitter)
#         step = max(1, step)
#         idx += step
#         if idx >= n_frames:
#             break
#         sampled.append(idx)
#     return set(sampled)


# # -------------------- 边界高斯翻转（仅作用边界附近） --------------------

# def remove_small_components(mask: np.ndarray, min_size: int = 10) -> np.ndarray:
#     m = (mask > 0).astype(np.uint8)
#     num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
#     keep = np.zeros_like(m, dtype=np.uint8)
#     for i in range(1, num):
#         if stats[i, cv2.CC_STAT_AREA] >= int(min_size):
#             keep[labels == i] = 1
#     return keep


# def apply_edge_gauss_noise(mask: np.ndarray, cfg: Dict) -> np.ndarray:
#     """
#     仅在边界附近带状区域按高斯衰减概率翻转：
#       - 内侧: 1 -> 0  概率 p_in = pmax_in * exp(-0.5*(d/sigma_in)^2)
#       - 外侧: 0 -> 1  概率 p_out= pmax_out* exp(-0.5*(d/sigma_out)^2)
#     注意：edge 计算路径会把 keep_ratio 强制设为 1.0（不做内部稀疏）。
#     """
#     if cfg is None:
#         return (mask > 0).astype(np.uint8)
#     m = (mask > 0).astype(np.uint8)
#     h, w = m.shape

#     keep_ratio = float(cfg.get("keep_ratio", 1.0))
#     if keep_ratio < 1.0:
#         rnd = np.random.rand(h, w)
#         m = ((m == 1) & (rnd < keep_ratio)).astype(np.uint8)

#     dt_in = cv2.distanceTransform(m, cv2.DIST_L2, 3)
#     dt_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)

#     bmin, bmax = map(int, cfg.get("band_px", (1, 6)))
#     bmin = max(0, bmin)
#     sigma_in = float(cfg.get("sigma_in", 3.0))
#     sigma_out = float(cfg.get("sigma_out", 3.0))
#     pmax_in = float(cfg.get("pmax_in", 0.25))
#     pmax_out = float(cfg.get("pmax_out", 0.25))
#     min_comp = int(cfg.get("min_comp", 10))

#     band_in = (m == 1) & (dt_in >= bmin) & (dt_in <= bmax)
#     band_out = (m == 0) & (dt_out >= bmin) & (dt_out <= bmax)

#     out = m.copy()
#     if np.any(band_in) and pmax_in > 0 and sigma_in > 0:
#         pin = pmax_in * np.exp(-0.5 * (dt_in / max(sigma_in, 1e-6)) ** 2)
#         rnd = np.random.rand(h, w)
#         out[(rnd < pin) & band_in] = 0
#     if np.any(band_out) and pmax_out > 0 and sigma_out > 0:
#         pout = pmax_out * np.exp(-0.5 * (dt_out / max(sigma_out, 1e-6)) ** 2)
#         rnd = np.random.rand(h, w)
#         out[(rnd < pout) & band_out] = 1

#     if min_comp > 1:
#         out = remove_small_components(out, min_size=min_comp)

#     return (out > 0).astype(np.uint8)


# # -------------------- 分散式随机保留（用于 full，仅作用 mask 内部） --------------------

# def jittered_stratified_keep(mask: np.ndarray, keep_ratio: float,
#                              alpha: float = 1.0, min_cell: int = 2, max_cell: int = 64) -> np.ndarray:
#     m = (mask > 0).astype(np.uint8)
#     ys, xs = np.nonzero(m)
#     n = ys.size
#     if n == 0:
#         return m
#     K = max(1, int(round(n * float(keep_ratio))))
#     if K >= n:
#         return m  # 不需要稀疏

#     h, w = m.shape
#     s_est = np.sqrt(max(n, 1) / max(K, 1)) * float(alpha)
#     s = int(np.clip(round(s_est), min_cell, max_cell))

#     sel_coords = []
#     for y0 in range(0, h, s):
#         y1 = min(y0 + s, h)
#         for x0 in range(0, w, s):
#             x1 = min(x0 + s, w)
#             sub = m[y0:y1, x0:x1]
#             if sub.any():
#                 yy, xx = np.nonzero(sub)
#                 idx = np.random.randint(yy.size)
#                 sel_coords.append((y0 + int(yy[idx]), x0 + int(xx[idx])))

#     keep = np.zeros_like(m, dtype=np.uint8)
#     for y, x in sel_coords:
#         keep[y, x] = 1

#     count = int(keep.sum())
#     if count < K:
#         yy, xx = np.nonzero((m == 1) & (keep == 0))
#         need = min(K - count, yy.size)
#         if need > 0:
#             idx = np.random.choice(yy.size, need, replace=False)
#             keep[yy[idx], xx[idx]] = 1
#     elif count > K:
#         yy, xx = np.nonzero(keep)
#         drop = count - K
#         idx = np.random.choice(yy.size, drop, replace=False)
#         keep[yy[idx], xx[idx]] = 0

#     return keep


# # -------------------- 可选：full 的 P2S 风格 3D 噪声 --------------------

# def _unit(v):
#     v = np.asarray(v, dtype=float); n = np.linalg.norm(v)
#     return v / (n + 1e-12)

# def _estimate_L(posetype, h, w, meta=None, probe=None, n_slices=1):
#     if posetype == "meta":
#         pix = float(meta["pixel_spacing"]); sp = float(meta["slice_spacing"])
#         return max(w * pix, h * pix, n_slices * sp)
#     else:
#         U, V, drow, dcol, _ = probe
#         Ulen = np.linalg.norm(U) * drow
#         Vlen = np.linalg.norm(V) * dcol
#         return max(h * Ulen, w * Vlen)

# def _sigma_from_mode(mode, L, rng: np.random.Generator, sigma_scale=None):
#     if sigma_scale is not None:
#         return float(sigma_scale) * float(L)
#     mode = (mode or "none").lower()
#     if mode == "abc-var":
#         return rng.uniform(0.0, 0.05 * L)
#     if mode in ("famous-med", "famous", "med"):
#         return 0.01 * L
#     if mode in ("abc-max", "famous-max", "max"):
#         return 0.05 * L
#     return 0.0

# def _apply_depth_noise(points_xyz: np.ndarray, dir_world: np.ndarray, sigma: float, rng):
#     if points_xyz.size == 0 or sigma <= 0:
#         return points_xyz
#     n = points_xyz.shape[0]
#     eps = rng.normal(loc=0.0, scale=sigma, size=(n, 1))
#     return points_xyz + eps * _unit(dir_world).reshape(1, 3)


# # -------------------- 主流程 --------------------

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--posetype", choices=["pose", "meta"], default='meta')
#     ap.add_argument("--inputpath", type=str, default='/./paperViz')

#     # 帧采样集合：作用于 full 和 edge_recons；edge_all 不采样
#     ap.add_argument("--interval", type=int, default=25)
#     ap.add_argument("--jitter", type=int, default=5, help="在 interval 基础上的 ±jitter 抖动范围")

#     # full 内部分散式保留
#     ap.add_argument("--full-keep-ratio", type=float, default=0.01, help="full 中保留比例（仅 mask 内）")
#     ap.add_argument("--full-keep-alpha", type=float, default=1.0, help="分块步长缩放（0.8~1.2）")
#     ap.add_argument("--full-keep-mincell", type=int, default=2)
#     ap.add_argument("--full-keep-maxcell", type=int, default=64)

#     # edge_recons 随机裁剪比例（相对 H/W；=1.0 表示不裁剪）
#     ap.add_argument("--recth", type=float, default=1.0, help="edge_recons 高度占比 (0,1]")
#     ap.add_argument("--rectw", type=float, default=1.0, help="edge_recons 宽度占比 (0,1]")

#     # 边界高斯翻转（可选；默认打开）
#     ap.add_argument("--edge-gauss-noise", type=str,
#                     default='',
#                     help='JSON，例如 {"band_px":[1,8],"sigma_in":3,"sigma_out":3,"pmax_in":0.2,"pmax_out":0.2,"min_comp":1}；'
#                          '若想关闭可传空串或 null 或 {"pmax_in":0,"pmax_out":0}')

#     # full 的 P2S 3D 噪声（可选）
#     ap.add_argument("--full-p2s-noise", type=str, default="none",
#                     help='abc-var | famous-med | abc-max | none | '
#                          '或 JSON: {"mode":..., "granularity":"per_frame|per_run", "sigma_scale":0.01}')
#     ap.add_argument("--full-p2s-granularity", choices=["per_frame", "per_run"], default="per_frame")
#     ap.add_argument("--full-p2s-seed", type=int, default=2025)

#     # 边缘法向估计参数
#     ap.add_argument("--edge-norm-knn", type=int, default=30, help="edge_recons 法向估计的 kNN")
#     ap.add_argument("--edge-norm-ascii", action="store_true", help="edge_recons_norm 以 ASCII 文本格式写出")

#     # 其他
#     ap.add_argument("--probe", type=str, default='probe.json')
#     ap.add_argument("--degree", action='store_true')
#     ap.add_argument("--edge-th", type=int, nargs=2, default=(50, 150))
#     ap.add_argument("--seed", type=int, default=42)
#     ap.add_argument("--downsample", type=str, default=None, help='JSON，如 {"method":"voxel","target_num":30000}')

#     args = ap.parse_args()

#     random.seed(args.seed)
#     np.random.seed(args.seed)
#     noise_rng = np.random.default_rng(args.full_p2s_seed)

#     outdir = Path(args.inputpath) / 'slice2pointclouds'
#     outdir.mkdir(parents=True, exist_ok=True)

#     img_dir = Path(args.inputpath) / 'slices' / 'images'
#     masks_info = masks_from_png(img_dir, args.posetype)
#     if not masks_info:
#         raise RuntimeError("no masks found")

#     # 帧采样集合：作用于 full 和 edge_recons；edge_all 不采样
#     sampled_set = compute_sampled_indices_v1(len(masks_info), args.interval, args.jitter)
#     print("full/edge_recons use frames:", sorted(sampled_set))

#     # 载入位姿/探头或 meta
#     if args.posetype == "pose":
#         robot_df = read_robot_data(os.path.join(args.inputpath, 'slices', 'pose.txt'))
#         probe = load_probe_from_json(os.path.join(args.inputpath, 'slices', args.probe))
#         U, V, drow, dcol, P0 = probe
#         plane_normal_ee = _unit(np.cross(U, V))
#     else:
#         with open(os.path.join(args.inputpath, 'slices', 'meta.json'), "r") as f:
#             meta = json.load(f)

#     # 解析边界高斯翻转
#     edge_gauss_cfg_user = None
#     if args.edge_gauss_noise:
#         try:
#             edge_gauss_cfg_user = json.loads(args.edge_gauss_noise)
#         except Exception as e:
#             warnings.warn(f"--edge-gauss-noise 解析失败：{e}（已禁用该扰动）")

#     # 解析 full P2S 噪声
#     full_p2s_mode = args.full_p2s_noise
#     full_p2s_sigma_scale = None
#     gran = args.full_p2s_granularity
#     try:
#         if isinstance(full_p2s_mode, str) and full_p2s_mode.strip().startswith("{"):
#             cfg = json.loads(full_p2s_mode)
#             full_p2s_mode = cfg.get("mode", "none")
#             gran = cfg.get("granularity", gran)
#             full_p2s_sigma_scale = cfg.get("sigma_scale", None)
#     except Exception as e:
#         warnings.warn(f"--full-p2s-noise 解析 JSON 失败，按字符串处理：{e}")

#     full_sets, edge_all_sets, edge_recons_sets = [], [], []
#     sigma_run = None  # per_run 时一次确定

#     for idx, (stem, mask) in enumerate(masks_info):
#         if mask.ndim == 3:
#             mask = mask[..., 0]
#         base_mask = (mask > 0).astype(np.uint8)
#         h, w = base_mask.shape

#         # --- 建立 to_world（当前帧） ---
#         if args.posetype == "pose":
#             pose = get_pose_for_stem(stem, robot_df, delay_ms=230)
#             t, Rm = build_transform(pose, degrees=args.degree)
#             def to_world(rows, cols):
#                 pts = pixel_to_ee(rows, cols, h, w, probe)
#                 return (Rm @ pts.T).T + t
#             dir_world = (Rm @ plane_normal_ee.reshape(3, 1)).reshape(-1)
#             L = _estimate_L("pose", h, w, meta=None, probe=probe, n_slices=len(masks_info))
#         else:
#             pix = float(meta["pixel_spacing"])
#             sp = float(meta["slice_spacing"])
#             long_ax = int(meta["long_axis"])
#             plane_ax = list(meta["plane_axis"])
#             bbox_min = np.array(meta["bbox_min"], float)
#             def to_world(rows, cols):
#                 rows, cols = rows.astype(float), cols.astype(float)
#                 pts = [None, None, None]
#                 for i_ax, ax in enumerate(plane_ax):
#                     pts[ax] = bbox_min[ax] + (cols if i_ax == 0 else rows) * pix
#                 l_val = bbox_min[long_ax] + int(stem.split("_")[-1]) * sp
#                 pts[long_ax] = np.full_like(rows, l_val)
#                 return np.stack(pts, axis=1)
#             dir_world = np.zeros(3); dir_world[long_ax] = 1.0
#             L = _estimate_L("meta", h, w, meta=meta, n_slices=len(masks_info))

#         # --- 计算用于 edge 的“高斯扰动后”mask（忽略 keep_ratio，保证 edge 不受内部稀疏影响） ---
#         if edge_gauss_cfg_user is not None:
#             edge_cfg = dict(edge_gauss_cfg_user)
#             edge_cfg["keep_ratio"] = 1.0  # 关键：edge 不做内部稀疏
#             noisy_mask_for_edge = apply_edge_gauss_noise(base_mask, edge_cfg)
#         else:
#             noisy_mask_for_edge = base_mask

#         # --- edge_all: 基于 noisy_mask_for_edge 的全帧边缘（不受 sampled_set 限制） ---
#         edge_row, edge_col = np.nonzero(canny_edges(noisy_mask_for_edge, *args.edge_th))
#         if edge_row.size > 0:
#             edge_all_sets.append(to_world(edge_row, edge_col))

#         # --- edge_recons: 在随机矩形 ROI 内取边缘，并去掉矩形本身边界（受 sampled_set 控制） ---
#         if idx in sampled_set:
#             rect_h = max(1, min(int(args.recth * h), h))
#             rect_w = max(1, min(int(args.rectw * w), w))
#             y0 = random.randint(0, h - rect_h)
#             x0 = random.randint(0, w - rect_w)
#             rect_mask = np.zeros_like(base_mask, dtype=bool)
#             rect_mask[y0:y0+rect_h, x0:x0+rect_w] = True

#             masked = (noisy_mask_for_edge > 0) & rect_mask
#             if masked.any():
#                 raw_edge = canny_edges(masked.astype(np.uint8), *args.edge_th)
#                 rect_edge = canny_edges(rect_mask.astype(np.uint8), *args.edge_th)
#                 raw_edge &= ~rect_edge
#                 rr, cc = np.nonzero(raw_edge)
#                 if rr.size > 0:
#                     edge_recons_sets.append(to_world(rr, cc))

#         # --- full: 仅在 sampled_set 中的帧参与，使用“分散式保留 + 可选 P2S 3D 噪声” ---
#         if idx in sampled_set:
#             # 让 full 与边界扰动保持一致；若不想受扰动，改为 base_mask
#             source_mask = noisy_mask_for_edge

#             keep = jittered_stratified_keep(
#                 source_mask,
#                 keep_ratio=float(args.full_keep_ratio),
#                 alpha=float(args.full_keep_alpha),
#                 min_cell=int(args.full_keep_mincell),
#                 max_cell=int(args.full_keep_maxcell),
#             )
#             fr, fc = np.nonzero(keep > 0)
#             if fr.size > 0:
#                 P = to_world(fr, fc)

#                 # full 的 P2S 3D 噪声（沿“深度方向”）
#                 if gran == "per_frame" or sigma_run is None:
#                     sigma_now = _sigma_from_mode(full_p2s_mode, L, noise_rng, sigma_scale=full_p2s_sigma_scale)
#                     if gran == "per_run" and sigma_run is None:
#                         sigma_run = sigma_now
#                 else:
#                     sigma_now = sigma_run

#                 if sigma_now > 0:
#                     P = _apply_depth_noise(P, dir_world, sigma_now, noise_rng)

#                 full_sets.append(P)

#     # 输出集合
#     full_pts     = np.vstack(full_sets)        if full_sets        else np.empty((0, 3))
#     edge_all_pts = np.vstack(edge_all_sets)    if edge_all_sets    else np.empty((0, 3))
#     edge_rec_pts = np.vstack(edge_recons_sets) if edge_recons_sets else np.empty((0, 3))

#     # 归一化
#     normalize_center, normalize_scale = normalize_sets([full_pts, edge_all_pts, edge_rec_pts])

#     # 参数记录
#     recons_json = outdir / 'recons_params.json'
#     cfg = vars(args).copy()
#     cfg["normalize_center"] = normalize_center.tolist()
#     cfg["normalize_scale"]  = float(normalize_scale)
#     if edge_gauss_cfg_user is not None:
#         cfg["edge_gauss_noise"] = edge_gauss_cfg_user
#     cfg["full_p2s_effective"] = {
#         "mode": str(full_p2s_mode),
#         "granularity": gran,
#         "sigma_scale": full_p2s_sigma_scale,
#     }
#     if recons_json.exists():
#         with open(recons_json, "r", encoding="utf-8") as f:
#             old = json.load(f)
#         old.update(cfg)
#         cfg = old
#     with open(recons_json, "w", encoding="utf-8") as f:
#         json.dump(cfg, f, ensure_ascii=False, indent=4)

#     # 可选下采样并写出
#     ds_cfg = json.loads(args.downsample) if args.downsample else None

#     out_full = downsample_points(full_pts, ds_cfg)
#     write_ply_np(out_full, str(outdir / "full.ply"))
#     print(f"{'full':12s}: {out_full.shape[0]} pts")

#     out_edge_all = downsample_points(edge_all_pts, ds_cfg)
#     write_ply_np(out_edge_all, str(outdir / "edge_all.ply"))
#     print(f"{'edge_all':12s}: {out_edge_all.shape[0]} pts")

#     out_edge_rec = downsample_points(edge_rec_pts, ds_cfg)
#     write_ply_np(out_edge_rec, str(outdir / "edge_recons.ply"))
#     print(f"{'edge_recons':12s}: {out_edge_rec.shape[0]} pts")

#     # —— 新增：基于 edge_recons（下采样后的点）估计法向并写出 —— #
#     if out_edge_rec.size > 0:
#         norm_path = outdir / "edge_recons_norm.ply"
#         npts = write_ply_with_normals(out_edge_rec, str(norm_path),
#                                       ascii=args.edge_norm_ascii,
#                                       knn=args.edge_norm_knn)
#         print(f"{'edge_recons_norm':12s}: {npts} pts (with normals, kNN={args.edge_norm_knn})")
#     else:
#         print("[信息] edge_recons 为空，跳过 edge_recons_norm 生成。")


# if __name__ == "__main__":
#     main()




#!/usr/bin/env python3
# -*- coding: utf-8 -*-

#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fair SDF inputs:
- 对每帧 mask 先统一做 2D 边界噪声（内翻/外翻）；noise-level=off 时完全跳过
- 在 noisy_mask 内做“分散式随机保留”（统一一次降采样）
- 统一投到 3D（可选：统一一次 3D 深度噪声）
- full.ply = 所有帧采样点的并集（含 3D 噪声）
- edge_recons.ply = full 的子集：按 noisy_mask 的距离带宽，从 full 所属像素集合中“扣边”
- edge_recons_norm.ply = 在 edge_recons 上估计法向（Open3D kNN）
"""

import os, json, random, argparse, warnings
from pathlib import Path
from datetime import timedelta
from typing import Dict, List

import cv2
import numpy as np
import open3d as o3d
import pandas as pd
import imageio.v2 as imageio
from scipy.spatial.transform import Rotation as R
import trimesh

# ============================ 基础 I/O 与几何 ============================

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
        raise ValueError("U, V, P0 都应是长度为 3 的列表")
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


def write_ply_with_normals(points: np.ndarray, path: str, ascii: bool=False, knn: int=30) -> int:
    if points.size == 0:
        warnings.warn(f"{path} empty, skipped.")
        return 0
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=max(3, int(knn))))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ok = o3d.io.write_point_cloud(str(path), pcd, write_ascii=ascii)
    if not ok:
        raise RuntimeError(f"写出失败：{path}")
    return np.asarray(pcd.points).shape[0]


def masks_from_png(img_dir, posetype='meta'):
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


# ============================ 统一归一化（写出前一次性） ============================

def normalize_sets(arrs: List[np.ndarray]):
    non_empty = [a for a in arrs if a.size > 0]
    if not non_empty:
        return np.zeros(3), 1.0
    all_pts = np.vstack(non_empty)
    c = (all_pts.max(0) + all_pts.min(0)) / 2
    s = (all_pts.max(0) - all_pts.min(0)).max() / 2 or 1.0
    for a in arrs:
        if a.size > 0:
            a -= c
            a /= s
    return c, s


# ============================ 采样帧索引（full/edge 共用） ============================

def compute_sampled_indices_v1(n_frames, interval, jitter):
    if n_frames <= 0:
        return set()
    idx = 1
    sampled = [idx]
    while True:
        step = interval + random.randint(-jitter, jitter)
        step = max(1, step)
        idx += step
        if idx >= n_frames:
            break
        sampled.append(idx)
    return set(sampled)


# ============================ 2D 边界噪声（内翻/外翻） ============================

def remove_small_components(mask: np.ndarray, min_size: int = 10) -> np.ndarray:
    m = (mask > 0).astype(np.uint8)
    num, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    keep = np.zeros_like(m, dtype=np.uint8)
    for i in range(1, num):
        if stats[i, cv2.CC_STAT_AREA] >= int(min_size):
            keep[labels == i] = 1
    return keep


def apply_edge_gauss_noise(mask: np.ndarray, cfg: Dict, rng: np.random.Generator=None) -> np.ndarray:
    """
    在边界附近带状区域翻转（内翻 1->0、外翻 0->1），概率按高斯随距离衰减。
    注：若 cfg 为 None，或 pmax_in/out<=0 且 min_comp<=1，直接返回原 mask（完全不改动）。
    """
    if cfg is None or (
        float(cfg.get("pmax_in", 0)) <= 0 and
        float(cfg.get("pmax_out", 0)) <= 0 and
        int(cfg.get("min_comp", 1)) <= 1
    ):
        return (mask > 0).astype(np.uint8)

    if rng is None:
        rng = np.random.default_rng()
    m = (mask > 0).astype(np.uint8)
    h, w = m.shape

    dt_in  = cv2.distanceTransform(m,     cv2.DIST_L2, 3)
    dt_out = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)

    bmin, bmax = map(int, cfg.get("band_px", (1, 6)))
    bmin = max(0, bmin)
    sigma_in  = float(cfg.get("sigma_in",  3.0))
    sigma_out = float(cfg.get("sigma_out", 3.0))
    pmax_in   = float(cfg.get("pmax_in",   0.25))
    pmax_out  = float(cfg.get("pmax_out",  0.25))
    min_comp  = int(cfg.get("min_comp",   10))

    band_in  = (m == 1) & (dt_in  >= bmin) & (dt_in  <= bmax)
    band_out = (m == 0) & (dt_out >= bmin) & (dt_out <= bmax)

    out = m.copy()
    if np.any(band_in) and pmax_in > 0 and sigma_in > 0:
        pin = pmax_in * np.exp(-0.5 * (dt_in / max(sigma_in, 1e-6))**2)
        rnd = rng.random((h, w))
        out[(rnd < pin) & band_in] = 0
    if np.any(band_out) and pmax_out > 0 and sigma_out > 0:
        pout = pmax_out * np.exp(-0.5 * (dt_out / max(sigma_out, 1e-6))**2)
        rnd = rng.random((h, w))
        out[(rnd < pout) & band_out] = 1

    if min_comp > 1:
        out = remove_small_components(out, min_size=min_comp)

    return (out > 0).astype(np.uint8)


# ============================ 统一降采样（分散式随机保留） ============================

def jittered_stratified_keep(mask: np.ndarray, keep_ratio: float,
                             alpha: float = 1.0, min_cell: int = 2, max_cell: int = 64,
                             rng: np.random.Generator=None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.nonzero(m)
    n = ys.size
    if n == 0:
        return m
    K = max(1, int(round(n * float(keep_ratio))))
    if K >= n:
        return m  # 不需要稀疏

    h, w = m.shape
    s_est = np.sqrt(max(n, 1) / max(K, 1)) * float(alpha)
    s = int(np.clip(round(s_est), min_cell, max_cell))

    sel_coords = []
    for y0 in range(0, h, s):
        y1 = min(y0 + s, h)
        for x0 in range(0, w, s):
            x1 = min(x0 + s, w)
            sub = m[y0:y1, x0:x1]
            if sub.any():
                yy, xx = np.nonzero(sub)
                idx = rng.integers(0, yy.size)
                sel_coords.append((y0 + int(yy[idx]), x0 + int(xx[idx])))

    keep = np.zeros_like(m, dtype=np.uint8)
    for y, x in sel_coords:
        keep[y, x] = 1

    count = int(keep.sum())
    if count < K:
        yy, xx = np.nonzero((m == 1) & (keep == 0))
        need = min(K - count, yy.size)
        if need > 0:
            idx = rng.choice(yy.size, size=need, replace=False)
            keep[yy[idx], xx[idx]] = 1
    elif count > K:
        yy, xx = np.nonzero(keep)
        drop = count - K
        idx = rng.choice(yy.size, size=drop, replace=False)
        keep[yy[idx], xx[idx]] = 0

    return keep


# ============================ 3D 噪声（统一一次） ============================

def _unit(v):
    v = np.asarray(v, dtype=float); n = np.linalg.norm(v)
    return v / (n + 1e-12)

def _estimate_L(posetype, h, w, meta=None, probe=None, n_slices=1):
    if posetype == "meta":
        pix = float(meta["pixel_spacing"]); sp  = float(meta["slice_spacing"])
        return max(w * pix, h * pix, n_slices * sp)
    else:
        U, V, drow, dcol, _ = probe
        Ulen = np.linalg.norm(U) * drow
        Vlen = np.linalg.norm(V) * dcol
        return max(h * Ulen, w * Vlen)

def _sigma_from_mode(mode, L, rng: np.random.Generator, sigma_scale=None):
    if sigma_scale is not None:
        return float(sigma_scale) * float(L)
    mode = (mode or "none").lower()
    if mode == "abc-var":                           # 0 ~ 5% * L
        return rng.uniform(0.0, 0.05 * L)
    if mode in ("famous-med", "famous", "med"):     # 1% * L
        return 0.01 * L
    if mode in ("abc-max", "famous-max", "max"):    # 5% * L
        return 0.05 * L
    return 0.0

def _apply_depth_noise(points_xyz: np.ndarray, dir_world: np.ndarray, sigma: float, rng):
    if points_xyz.size == 0 or sigma <= 0:
        return points_xyz
    n = points_xyz.shape[0]
    eps = rng.normal(loc=0.0, scale=sigma, size=(n, 1))
    return points_xyz + eps * _unit(dir_world).reshape(1, 3)


# ============================ 主流程（公平版） ============================

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--posetype", choices=["pose", "meta"], default='meta')
    ap.add_argument("--inputpath", type=str, required=True)

    # 帧采样（full 与 edge 共用）
    ap.add_argument("--interval", type=int, default=25)
    ap.add_argument("--jitter", type=int, default=5)

    # 统一降采样
    ap.add_argument("--keep-ratio", type=float, default=0.05, help="每帧 noisy_mask 内保留比例")
    ap.add_argument("--keep-alpha", type=float, default=1.0)
    ap.add_argument("--keep-mincell", type=int, default=2)
    ap.add_argument("--keep-maxcell", type=int, default=64)

    # 统一 2D 边界噪声（若要关闭：--noise-level off）
    ap.add_argument("--noise-level", choices=["off","low","med","high","custom"], default="high")
    ap.add_argument("--edge-gauss-noise", type=str, default='',
                    help="custom 下生效，其他等级走预设；为空则视为关闭")

    # 从 full 提取 edge 的带宽（像素）
    ap.add_argument("--edge-band-px", type=int, nargs=2, default=(0, 6),
                    help="保留距离边界 ∈[min,max] 的 full 采样点作为 edge")

    # 统一 3D 深度噪声（一次施加在 full，edge 为其子集）
    ap.add_argument("--p2s-mode", type=str, default='{"mode":"custom","sigma_scale":0.002,"granularity":"per_frame"}',
                    help='auto|none|abc-var|famous-med|abc-max 或 JSON {"mode":"custom","sigma_scale":0.002,"granularity":"per_frame"}')
    ap.add_argument("--p2s-seed", type=int, default=2025)

    # 法向估计
    ap.add_argument("--edge-norm-knn", type=int, default=30)
    ap.add_argument("--edge-norm-ascii", action="store_true")

    # 其他
    ap.add_argument("--probe", type=str, default='probe.json')
    ap.add_argument("--degree", action='store_true')
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    noise_rng = np.random.default_rng(args.p2s_seed)

    outdir = Path(args.inputpath) / 'slice2pointclouds'
    outdir.mkdir(parents=True, exist_ok=True)

    img_dir = Path(args.inputpath) / 'slices' / 'images'
    masks_info = masks_from_png(img_dir, args.posetype)
    if not masks_info:
        raise RuntimeError("no masks found")

    sampled_set = compute_sampled_indices_v1(len(masks_info), args.interval, args.jitter)
    print("use frames:", sorted(sampled_set))

    # 位姿 / meta
    if args.posetype == "pose":
        robot_df = read_robot_data(os.path.join(args.inputpath, 'slices', 'pose.txt'))
        probe = load_probe_from_json(os.path.join(args.inputpath, 'slices', args.probe))
        U, V, drow, dcol, P0 = probe
        plane_normal_ee = _unit(np.cross(U, V))
    else:
        with open(os.path.join(args.inputpath, 'slices', 'meta.json'), "r") as f:
            meta = json.load(f)

    # 2D 噪声预设
    def _preset_edge(level):
        if level == "off":
            return None  # 关键：完全跳过 2D 处理
        if level == "low":
            return {"pmax_in":0.05,"pmax_out":0.05,"band_px":[1,8],"sigma_in":2,"sigma_out":2,"min_comp":1}
        if level == "med":
            return {"pmax_in":0.20,"pmax_out":0.20,"band_px":[1,16],"sigma_in":3,"sigma_out":3,"min_comp":1}
        if level == "high":
            return {"pmax_in":0.45,"pmax_out":0.45,"band_px":[1,24],"sigma_in":5,"sigma_out":5,"min_comp":1}
        return None

    # 解析 2D 噪声
    edge_noise_cfg = None
    if args.noise_level != "custom":
        edge_noise_cfg = _preset_edge(args.noise_level)
    else:
        raw = (args.edge_gauss_noise or "").strip()
        if raw:
            try:
                edge_noise_cfg = json.loads(raw)
            except Exception as e:
                warnings.warn(f"--edge-gauss-noise 解析失败：{e}（已禁用 2D 噪声）")

    # 解析 3D 噪声
    p2s_mode, p2s_sigma_scale, p2s_gran = "none", None, "per_frame"
    raw_p2s = (args.p2s_mode or "").strip().lower()
    if raw_p2s == "" or raw_p2s == "none":
        p2s_mode = "none"
    elif raw_p2s.startswith("{"):
        try:
            cfg = json.loads(args.p2s_mode)
            p2s_mode = cfg.get("mode", "none")
            p2s_sigma_scale = cfg.get("sigma_scale", None)
            p2s_gran = cfg.get("granularity", "per_frame")
        except Exception as e:
            warnings.warn(f"--p2s-mode JSON 解析失败：{e}（按 none）")
            p2s_mode = "none"
    elif raw_p2s == "auto":
        map_scale = {"off":0.0, "low":0.005, "med":0.01, "high":0.03}
        s = map_scale.get(args.noise_level, 0.0)
        p2s_mode, p2s_sigma_scale, p2s_gran = ("custom", s, "per_frame") if s>0 else ("none", None, "per_frame")
    else:
        p2s_mode = args.p2s_mode  # abc-var / famous-med / abc-max

    full_sets, edge_sets = [], []
    bmin, bmax = [max(0, int(v)) for v in args.edge_band_px]
    bmax = max(bmin, bmax)

    for idx, (stem, mask) in enumerate(masks_info):
        if idx not in sampled_set:
            continue

        if mask.ndim == 3:
            mask = mask[..., 0]
        base_mask = (mask > 0).astype(np.uint8)
        h, w = base_mask.shape

        # to_world、深度方向、尺度 L
        if args.posetype == "pose":
            pose = get_pose_for_stem(stem, robot_df, delay_ms=230)
            t, Rm = build_transform(pose, degrees=args.degree)
            def to_world(rows, cols):
                pts = pixel_to_ee(rows, cols, h, w, probe)
                return (Rm @ pts.T).T + t
            dir_world = (Rm @ plane_normal_ee.reshape(3, 1)).reshape(-1)
            L = _estimate_L("pose", h, w, meta=None, probe=probe, n_slices=len(masks_info))
        else:
            pix = float(meta["pixel_spacing"])
            sp  = float(meta["slice_spacing"])
            long_ax = int(meta["long_axis"])
            plane_ax = list(meta["plane_axis"])
            bbox_min = np.array(meta["bbox_min"], float)
            def to_world(rows, cols):
                rows, cols = rows.astype(float), cols.astype(float)
                pts = [None, None, None]
                for i_ax, ax in enumerate(plane_ax):
                    pts[ax] = bbox_min[ax] + (cols if i_ax == 0 else rows) * pix
                l_val = bbox_min[long_ax] + int(stem.split("_")[-1]) * sp
                pts[long_ax] = np.full_like(rows, l_val)
                return np.stack(pts, axis=1)
            dir_world = np.zeros(3); dir_world[long_ax] = 1.0
            L = _estimate_L("meta", h, w, meta=meta, n_slices=len(masks_info))

        # 统一 2D 边界噪声 -> noisy_mask（off 时 edge_noise_cfg 为 None，完全跳过）
        if edge_noise_cfg is not None:
            rng2d = np.random.default_rng(int(args.seed) * 1000003 + idx)
            noisy_mask = apply_edge_gauss_noise(base_mask, edge_noise_cfg, rng=rng2d)
        else:
            noisy_mask = base_mask

        # 统一降采样 -> keep 像素集合 S
        rng_keep = np.random.default_rng(int(args.seed) * 2000003 + idx)
        keep = jittered_stratified_keep(
            noisy_mask,
            keep_ratio=float(args.keep_ratio),
            alpha=float(args.keep_alpha),
            min_cell=int(args.keep_mincell),
            max_cell=int(args.keep_maxcell),
            rng=rng_keep,
        )
        fr, fc = np.nonzero(keep > 0)
        if fr.size == 0:
            continue

        # 基于 noisy_mask 的距离带，筛出“靠近边界”的像素（内带）
        dt_in = cv2.distanceTransform((noisy_mask > 0).astype(np.uint8), cv2.DIST_L2, 3)
        dvals = dt_in[fr, fc]
        edge_sel = (dvals >= bmin) & (dvals <= bmax)

        # 投到 3D（统一）
        P = to_world(fr, fc)

        # 统一 3D 噪声（一次性；edge 为 full 子集，天然继承）
        if p2s_mode != "none":
            if p2s_sigma_scale is not None:
                sigma_now = float(p2s_sigma_scale) * L
            else:
                sigma_now = _sigma_from_mode(p2s_mode, L, noise_rng, sigma_scale=None)
            if sigma_now > 0:
                P = _apply_depth_noise(P, dir_world, sigma_now, noise_rng)

        # 汇集
        full_sets.append(P)
        if np.any(edge_sel):
            edge_sets.append(P[edge_sel])

    # 汇总
    full_pts  = np.vstack(full_sets) if full_sets else np.empty((0,3))
    edge_pts  = np.vstack(edge_sets) if edge_sets else np.empty((0,3))

    # 统一归一化（写出前一次性）
    # center, scale = normalize_sets([full_pts, edge_pts])

    # 记录参数
    cfg = vars(args).copy()
    # cfg["normalize_center"] = center.tolist()
    # cfg["normalize_scale"]  = float(scale)
    if edge_noise_cfg is not None:
        cfg["edge_noise_effective"] = edge_noise_cfg
    cfg["p2s_effective"] = {
        "mode": p2s_mode,
        "sigma_scale": p2s_sigma_scale,
        "granularity": "per_frame"  # 此版固定 per_frame，便于公平
    }
    with open(outdir / 'recons_params.json', "w", encoding="utf-8") as f:
        json.dump(cfg, f, ensure_ascii=False, indent=4)

    # 写出
    write_ply_np(full_pts, str(outdir / "full.ply"))
    print(f"{'full':14s}: {full_pts.shape[0]} pts")

    write_ply_np(edge_pts, str(outdir / "edge_recons.ply"))
    print(f"{'edge_recons':14s}: {edge_pts.shape[0]} pts")

    if edge_pts.size > 0:
        npts = write_ply_with_normals(edge_pts, str(outdir / "edge_recons_norm.ply"),
                                      ascii=args.edge_norm_ascii, knn=args.edge_norm_knn)
        print(f"{'edge_recons_norm':14s}: {npts} pts (with normals)")
    else:
        print("[info] edge_recons is empty; skip normals.")


if __name__ == "__main__":
    main()
