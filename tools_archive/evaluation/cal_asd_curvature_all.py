# from __future__ import annotations

# import argparse
# import json
# import os
# from typing import Optional, Tuple, Dict, List

# import numpy as np
# import open3d as o3d
# import trimesh
# from scipy.spatial import cKDTree
# from scipy.stats import gaussian_kde

# EPS = 1e-12

# # -------------------------------
# # I/O
# # -------------------------------

# def load_point_cloud(path: str) -> np.ndarray:
#     ext = os.path.splitext(path)[1].lower()
#     if ext in {".ply", ".pcd"}:
#         pcd = o3d.io.read_point_cloud(path)
#         pts = np.asarray(pcd.points)
#         if pts.size == 0:
#             raise ValueError(f"Empty point cloud: {path}")
#         return pts.astype(np.float64)
#     if ext == ".npy":
#         arr = np.load(path)
#         if arr.ndim != 2 or arr.shape[1] != 3:
#             raise ValueError(".npy should be (N,3)")
#         return arr.astype(np.float64)
#     raise ValueError(f"Unsupported extension {ext}")


# def load_mesh_if_possible(ply_path: str) -> Optional[trimesh.Trimesh]:
#     """
#     能成功解析为 Trimesh 且有面片就返回，否则 None。Scene 会合并。
#     """
#     try:
#         mesh = trimesh.load_mesh(ply_path, process=False)
#     except Exception:
#         return None

#     if isinstance(mesh, trimesh.Scene):
#         meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
#         if len(meshes) == 0:
#             return None
#         mesh = trimesh.util.concatenate(meshes)

#     if (not isinstance(mesh, trimesh.Trimesh)) or (mesh.vertices is None) or (len(mesh.vertices) == 0):
#         return None
#     if (mesh.faces is None) or (len(mesh.faces) == 0):
#         return None
#     return mesh


# def save_points(points: np.ndarray, path: str, ascii: bool = False):
#     os.makedirs(os.path.dirname(path), exist_ok=True)
#     pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
#     ok = o3d.io.write_point_cloud(path, pc, write_ascii=ascii)
#     if not ok:
#         raise RuntimeError(f"Failed to save point cloud: {path}")


# # -------------------------------
# # 参考点云离群过滤（仅 minx）
# # -------------------------------

# def filter_outliers_kNN_minx(points: np.ndarray,
#                              k: int = 10,
#                              mult: float = 5.0,
#                              q_low: float = 0.02,
#                              return_mask: bool = False):
#     """
#     以第 k 近邻距离 r_k 的“基线×倍数”阈值过滤离群点：
#       baseline = max(最小非零(r_k), 分位数_q_low(r_k>0))
#       thr = baseline * mult
#     建议：k=8~16, mult=4~8, q_low≈0.01~0.05
#     """
#     N = int(points.shape[0])
#     if N == 0 or k <= 0 or N <= k:
#         stats = {"thr": 0.0, "kept": N, "total": N}
#         mask = np.ones(N, dtype=bool)
#         return (points, stats, mask) if return_mask else (points, stats)

#     tree = cKDTree(points)
#     dists, _ = tree.query(points, k=k+1)  # 第一列为自身0
#     rk = dists[:, -1]

#     eps = 1e-12
#     rk_pos = rk[rk > eps]
#     if rk_pos.size == 0:
#         thr = float("inf")
#         mask = np.ones(N, dtype=bool)
#     else:
#         min_nonzero = float(rk_pos.min())
#         low_q = float(np.quantile(rk_pos, np.clip(q_low, 0.0, 0.5)))
#         baseline = max(min_nonzero, low_q)
#         thr = baseline * float(mult)
#         mask = rk <= thr

#     kept = int(mask.sum())
#     stats = {"thr": float(thr), "kept": kept, "total": N}
#     return (points[mask], stats, mask) if return_mask else (points[mask], stats)


# # -------------------------------
# # 采样：表面采样 + FPS
# # -------------------------------

# def sample_mesh_uniform(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
#     """
#     网格表面均匀采样 n 个点；失败则退回面积加权采样。
#     """
#     if mesh.faces is None or len(mesh.faces) == 0:
#         return np.asarray(mesh.vertices, dtype=np.float64)
#     try:
#         rng = np.random.default_rng(seed)
#         pts, _ = trimesh.sample.sample_surface_even(mesh, n, random_state=rng)
#     except Exception:
#         pts, _ = trimesh.sample.sample_surface(mesh, n)
#     return pts.astype(np.float64, copy=False)


# def _fps_numpy(points: np.ndarray, M: int, seed: Optional[int] = 0) -> np.ndarray:
#     N = len(points)
#     if M <= 0 or N <= M:
#         return points
#     rng = np.random.default_rng(seed)
#     start = int(rng.integers(0, N))
#     sel = [start]
#     d2 = np.full(N, np.inf, dtype=np.float64)
#     last = points[start]
#     for _ in range(M - 1):
#         diff = points - last
#         d2 = np.minimum(d2, np.einsum('ij,ij->i', diff, diff))
#         idx = int(np.argmax(d2))
#         sel.append(idx)
#         last = points[idx]
#     return points[sel]


# def FPS_sampling(points: np.ndarray, down_sample: int, pre_factor: int = 30, seed: Optional[int] = 42) -> np.ndarray:
#     """
#     先随机子采样到 pre_factor * down_sample，再用 FPS 降到 down_sample。
#     优先使用 open3d 的 farthest_point_down_sample，失败则退回 _fps_numpy。
#     """
#     N = points.shape[0]
#     if down_sample is None or down_sample <= 0 or N <= down_sample:
#         return points.copy()

#     if N > pre_factor * down_sample:
#         rng = np.random.default_rng(seed)
#         idx = rng.choice(N, pre_factor * down_sample, replace=False)
#         subset = points[idx]
#     else:
#         subset = points

#     try:
#         pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(subset))
#         pcd_down = pcd.farthest_point_down_sample(down_sample)
#         out = np.asarray(pcd_down.points)
#         if out.shape[0] == down_sample:
#             return out
#         return _fps_numpy(subset, down_sample, seed=seed)
#     except Exception:
#         return _fps_numpy(subset, down_sample, seed=seed)


# def unify_pair_sampling_with_ref(pred_pts0: np.ndarray,
#                                  ref_fps_global: np.ndarray,
#                                  target_n: Optional[int],
#                                  seed: int = 0) -> Tuple[np.ndarray, np.ndarray, int]:
#     """
#     纯 FPS 成对统一：参考 ref_fps_global 已按 global_target_n 预先 FPS，
#     此处双方再对齐到 eff_n（防止某次表面采样返回点数不足）。
#     """
#     n_pred = len(pred_pts0)
#     n_ref  = len(ref_fps_global)
#     eff_n = min(target_n, n_pred, n_ref) if (target_n and target_n > 0) else min(n_pred, n_ref)

#     pred = FPS_sampling(pred_pts0, eff_n, pre_factor=30, seed=seed) if n_pred > eff_n else pred_pts0
#     ref  = FPS_sampling(ref_fps_global, eff_n, pre_factor=30, seed=seed) if n_ref  > eff_n else ref_fps_global
#     return pred, ref, eff_n


# # -------------------------------
# # 指标
# # -------------------------------

# def _tree_dists(a: np.ndarray, b: np.ndarray):
#     tb, ta = cKDTree(b), cKDTree(a)
#     d_ab = ta.query(b)[0]
#     d_ba = tb.query(a)[0]
#     return d_ab, d_ba


# def compute_asd(pc_ref: np.ndarray, pc_eval: np.ndarray):
#     d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
#     return {
#         "max_ref_to_eval": float(d_ab.max()),
#         "mean_ref_to_eval": float(d_ab.mean()),
#         "max_eval_to_ref": float(d_ba.max()),
#         "mean_eval_to_ref": float(d_ba.mean()),
#         "asd": float((d_ab.mean() + d_ba.mean()) / 2.0),
#     }


# def compute_chamfer(pc_ref: np.ndarray, pc_eval: np.ndarray):
#     d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
#     return float((d_ab ** 2).mean() + (d_ba ** 2).mean())


# def compute_hd(pc_ref: np.ndarray, pc_eval: np.ndarray, pct: float = 100.0):
#     d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
#     if pct >= 100.0:
#         return float(max(d_ab.max(), d_ba.max()))
#     return float(max(np.percentile(d_ab, pct), np.percentile(d_ba, pct)))


# def _inv_density_weights(pc: np.ndarray, k: int = 8) -> np.ndarray:
#     dists, _ = cKDTree(pc).query(pc, k=k+1)
#     r = dists[:, -1] + 1e-12
#     w = 1.0 / r
#     w /= w.sum()
#     return w


# def chamfer_weighted(a: np.ndarray, b: np.ndarray, k: int = 8) -> float:
#     wa = _inv_density_weights(a, k)
#     wb = _inv_density_weights(b, k)
#     tb, ta = cKDTree(b), cKDTree(a)
#     da = tb.query(a)[0]
#     db = ta.query(b)[0]
#     return float((wa * (da**2)).sum() + (wb * (db**2)).sum())


# def surface_dice_metrics(pc_pred: np.ndarray, pc_ref: np.ndarray, tau: float):
#     t_pred, t_ref = cKDTree(pc_pred), cKDTree(pc_ref)
#     d_ref2pred = t_pred.query(pc_ref)[0]
#     d_pred2ref = t_ref.query(pc_pred)[0]
#     acc = (d_pred2ref <= tau).mean()
#     cov = (d_ref2pred <= tau).mean()
#     f1  = 2 * acc * cov / (acc + cov + 1e-12)
#     return {"acc": float(acc), "cov": float(cov), "f1": float(f1)}


# def point_to_mesh_dist(pts: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
#     pq = trimesh.proximity.ProximityQuery(mesh)
#     try:
#         d = np.abs(pq.signed_distance(pts))
#     except Exception:
#         d = pq.distance(pts)
#     return np.asarray(d, dtype=np.float64)


# # -------------------------------
# # 曲率
# # -------------------------------

# def gaussian_curvature(mesh: trimesh.Trimesh) -> np.ndarray:
#     verts = np.asarray(mesh.vertices)
#     faces = np.asarray(mesh.faces)
#     angle_sum = np.zeros(len(verts))
#     vert_area = np.zeros(len(verts))

#     for i0, i1, i2 in faces:
#         p0, p1, p2 = verts[[i0, i1, i2]]
#         a = np.linalg.norm(p1 - p2)
#         b = np.linalg.norm(p0 - p2)
#         c = np.linalg.norm(p0 - p1)
#         if a < EPS or b < EPS or c < EPS:
#             continue

#         def safe_angle(x, y, z):
#             denom = 2 * y * z
#             if denom < EPS:
#                 return 0.0
#             cos_val = np.clip((y*y + z*z - x*x) / denom, -1.0, 1.0)
#             return np.arccos(cos_val)

#         ang0 = safe_angle(a, b, c)
#         ang1 = safe_angle(b, a, c)
#         ang2 = safe_angle(c, a, b)
#         angle_sum[[i0, i1, i2]] += [ang0, ang1, ang2]

#         tri_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
#         vert_area[[i0, i1, i2]] += tri_area / 3.0

#     k = (2 * np.pi - angle_sum) / (vert_area + EPS)
#     return k[np.isfinite(k)]


# # -------------------------------
# # 遍历：每目录只取一个“最新”的 PLY
# # -------------------------------

# def iter_latest_ply_per_dir(search_dir: str,
#                             mode: str = "name",
#                             only_visualresults: bool = True):
#     for root, _, files in os.walk(search_dir):
#         if only_visualresults and os.path.basename(root) != "visualresults":
#             continue
#         plys = [os.path.join(root, n) for n in files if n.lower().endswith(".ply")]
#         if not plys:
#             continue
#         if mode == "mtime":
#             latest = max(plys, key=lambda p: os.path.getmtime(p))
#         else:
#             latest = max(plys, key=lambda p: os.path.basename(p))
#         yield latest


# # -------------------------------
# # 配置与评估
# # -------------------------------

# class Cfg:
#     def __init__(self, target_n: Optional[int],
#                  seed: int, taus: Tuple[float, ...],
#                  add_p2m: bool, latest_mode: str,
#                  mesh_sample_n: Optional[int],
#                  apply_denorm: bool,
#                  save_unified: bool,
#                  save_ascii: bool,
#                  only_visualresults: bool,
#                  sample_multiplier: int):
#         self.target_n = target_n
#         self.seed = seed
#         self.taus = taus
#         self.add_p2m = add_p2m
#         self.latest_mode = latest_mode
#         self.mesh_sample_n = mesh_sample_n
#         self.apply_denorm = apply_denorm
#         self.save_unified = save_unified
#         self.save_ascii = save_ascii
#         self.only_visualresults = only_visualresults
#         self.sample_multiplier = sample_multiplier


# def evaluate_one_pred(ply_path: str, root: str, ref_fps_global: np.ndarray,
#                       center: np.ndarray, scale: float, cfg: Cfg, idx: int):
#     stem = os.path.splitext(os.path.basename(ply_path))[0]
#     mesh = load_mesh_if_possible(ply_path)
#     if mesh is None:
#         print(f"[skip] 非网格或无面片：{ply_path}")
#         return

#     if cfg.apply_denorm:
#         mesh.vertices = (np.asarray(mesh.vertices) * float(scale)) + np.asarray(center, dtype=np.float64)

#     curv = gaussian_curvature(mesh)
#     std_c = float(np.std(curv)) if curv.size else 0.0
#     try:
#         dens0 = float(gaussian_kde(curv)(0)) if curv.size >= 2 else 0.0
#     except Exception:
#         dens0 = 0.0

#     sample_n = cfg.mesh_sample_n or max(cfg.sample_multiplier * cfg.target_n, 20000)
#     pred_pts0 = sample_mesh_uniform(mesh, n=sample_n, seed=cfg.seed)

#     pred_pts, ref_pts, eff_n = unify_pair_sampling_with_ref(
#         pred_pts0, ref_fps_global, cfg.target_n, seed=cfg.seed
#     )

#     base = os.path.join(root, "evalue", stem)
#     if cfg.save_unified:
#         save_points(pred_pts, os.path.join(base, "pred_uniform.ply"), ascii=cfg.save_ascii)
#         save_points(ref_pts,  os.path.join(base, "ref_uniform.ply"),  ascii=cfg.save_ascii)

#     asd = compute_asd(ref_pts, pred_pts)
#     cd  = compute_chamfer(ref_pts, pred_pts)
#     cdw = chamfer_weighted(ref_pts, pred_pts, k=8)
#     hd  = compute_hd(ref_pts, pred_pts, 100.0)
#     hd95 = compute_hd(ref_pts, pred_pts, 95.0)

#     row: Dict[str, float] = {
#         "iter": idx,
#         "N_pred": len(pred_pts),
#         "N_ref":  len(ref_pts),
#         "effective_n": eff_n,
#         "voxel": 0.0,
#         "max_d1": asd["max_ref_to_eval"],
#         "mean_d1": asd["mean_ref_to_eval"],
#         "max_d2": asd["max_eval_to_ref"],
#         "mean_d2": asd["mean_eval_to_ref"],
#         "asd": asd["asd"],
#         "cd": cd,
#         "cdw": cdw,
#         "hd": hd,
#         "hd95": hd95,
#         "density0": dens0,
#         "std_curv": std_c,
#     }
#     for t in cfg.taus:
#         s = surface_dice_metrics(pred_pts, ref_pts, tau=t)
#         row[f"sdice@{t}_acc"] = s["acc"]
#         row[f"sdice@{t}_cov"] = s["cov"]
#         row[f"sdice@{t}_f1"]  = s["f1"]

#     if cfg.add_p2m:
#         d = point_to_mesh_dist(ref_pts, mesh)
#         row["C_to_mesh_mean"] = float(d.mean())
#         row["C_to_mesh_p95"]  = float(np.percentile(d, 95.0))
#         row["C_to_mesh_max"]  = float(d.max())

#     txt_path = os.path.join(base, "evalue.txt")
#     if not os.path.exists(txt_path):
#         write_header(txt_path, tuple(cfg.taus), cfg.add_p2m)
#     append_result(txt_path, make_header(tuple(cfg.taus), cfg.add_p2m), row)

#     print(f"[OK] {stem}: N={len(pred_pts)}/{len(ref_pts)} effN={eff_n} "
#           f"ASD={row['asd']:.4f} CD={row['cd']:.4f} HD95={row['hd95']:.4f}")



# def make_header(taus: Tuple[float, ...], add_p2m: bool) -> List[str]:
#     cols = [
#         "iter",
#         "N_pred","N_ref","effective_n","voxel",
#         "max_d1","mean_d1","max_d2","mean_d2","asd",
#         "cd","cdw","hd","hd95",
#         "density0","std_curv"
#     ]
#     for t in taus:
#         cols += [f"sdice@{t}_acc", f"sdice@{t}_cov", f"sdice@{t}_f1"]
#     if add_p2m:
#         cols += ["C_to_mesh_mean","C_to_mesh_p95","C_to_mesh_max"]
#     return cols


# def write_header(txt_path: str, taus: Tuple[float, ...], add_p2m: bool):
#     os.makedirs(os.path.dirname(txt_path), exist_ok=True)
#     hdr = "\t".join(make_header(taus, add_p2m)) + "\n"
#     with open(txt_path, "w", encoding="utf-8") as f:
#         f.write(hdr)


# def _format_value(k: str, v):
#     if k in {"iter","N_pred","N_ref","effective_n"}:
#         return f"{int(v)}"
#     if k in {"density0", "std_curv"}:
#         return f"{float(v):.6e}"
#     if k == "voxel":
#         return f"{float(v):.6f}"
#     try:
#         return f"{float(v):.6f}"
#     except Exception:
#         return str(v)


# def append_result(txt_path: str, cols: List[str], row: Dict[str, float]):
#     with open(txt_path, "a", encoding="utf-8") as f:
#         line = "\t".join(_format_value(k, row.get(k, "")) for k in cols) + "\n"
#         f.write(line)



# def parse_args():
#     p = argparse.ArgumentParser(description="ASD/CD/CDw/HD/SurfaceDice (per-dir latest, pure FPS, minx ref filter)")
#     p.add_argument("--root", default="./data/longspine")
#     p.add_argument("--search_dir", default=None, help="递归搜索预测 PLY 的目录（默认 root/out）")
#     p.add_argument("--only_visualresults", type=int, default=1, help="1=只在名为 visualresults 的目录里挑；0=所有包含 .ply 的目录都挑")
#     p.add_argument("--latest_mode", choices=["name", "mtime"], default="name", help="每目录取最新 PLY 的方式: name=按文件名排序, mtime=按修改时间")
#     p.add_argument("--target_n", type=int, default=50000,
#                    help="全局目标点数（将取 min(target_n, len(ref_filtered))")
#     p.add_argument("--seed", type=int, default=0, help="随机种子（用于 FPS / 采样）")
#     p.add_argument("--taus", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="Surface Dice 的阈值列表（单位需与坐标单位一致）")
#     p.add_argument("--no_p2m", type=int, default=1, help="1=关闭 C→mesh 单向距离统计, 0=开启")
#     p.add_argument("--mesh_sample_n", type=int, default=0, help="评估阶段网格表面过采样数量, 0=自动: max(sample_multiplier * global_target_n, 20000)")
#     p.add_argument("--sample_multiplier", type=int, default=4, help="自动表面过采样倍率")
#     p.add_argument("--apply_denorm", type=int, default=1, help="1=将预测网格按 recons_params 的 center/scale 反归一化, 0=不处理")
#     p.add_argument("--save_unified", type=int, default=1, help="1=保存统一后的 pred/ref 点云到 evalue/<stem>/, 0=不保存")
#     p.add_argument("--save_ascii", type=int, default=0, help="保存 PLY 是否使用 ASCII, 默认二进制")

#     # 仅 minx 过滤参数
#     p.add_argument("--ref_filter", type=int, default=0, help="1=对参考点云应用 minx 过滤, 0=不做过滤")
#     p.add_argument("--ref_filter_k", type=int, default=20, help="minx 规则中的第 k 个近邻")
#     p.add_argument("--ref_filter_mult", type=float, default=5.0, help="minx 倍数阈值, thr = baseline * mult")
#     p.add_argument("--ref_filter_q_low", type=float, default=0.02, help="minx 基线的低分位, 避免最小值为0或异常过小")
#     p.add_argument("--save_ref_filtered", type=int, default=1, help="1=保存滤波后的参考点云, evalue/_ref_filtered.ply")

#     return p.parse_args()



# def main():
#     args = parse_args()
#     root = os.path.abspath(args.root)
#     search_dir = os.path.abspath(args.search_dir) if args.search_dir else os.path.join(root, "out")

#     recon_p = os.path.join(root, "slice2pointclouds", "recons_params.json")
#     edge_p  = os.path.join(root, "slice2pointclouds", "edge_all.ply")
#     if not (os.path.exists(recon_p) and os.path.exists(edge_p)):
#         raise FileNotFoundError("缺少 slice2pointclouds/recons_params.json 或 edge_all.ply")

#     with open(recon_p, "r", encoding="utf-8") as f:
#         rc = json.load(f)
#     center = np.array(rc["normalize_center"], float)
#     scale  = float(rc["normalize_scale"])

#     pc_ref_raw = load_point_cloud(edge_p)

#     if bool(args.ref_filter):
#         pc_ref_raw, ref_stats = filter_outliers_kNN_minx(
#             pc_ref_raw,
#             k=int(args.ref_filter_k),
#             mult=float(args.ref_filter_mult),
#             q_low=float(args.ref_filter_q_low),
#         )
#         kept_ratio = 100.0 * ref_stats["kept"] / max(1, ref_stats["total"])
#         print(f"[ref-filter/minx] k={args.ref_filter_k}, mult={args.ref_filter_mult}, "
#               f"q_low={args.ref_filter_q_low}, thr={ref_stats['thr']:.6f}, "
#               f"kept={ref_stats['kept']}/{ref_stats['total']} ({kept_ratio:.2f}%)")
#         if bool(args.save_ref_filtered):
#             out_path = os.path.join(root, "evalue", "_ref_filtered.ply")
#             try:
#                 save_points(pc_ref_raw, out_path, ascii=bool(args.save_ascii))
#                 print(f"[ref-filter/minx] saved: {out_path}")
#             except Exception as e:
#                 print(f"[ref-filter/minx] save failed: {e}")

#     n_ref = len(pc_ref_raw)
#     if n_ref <= 0:
#         print("[WARN] 参考点云为空，退出")
#         return

#     # 候选：每目录只取一个“最新”的 PLY
#     cand_plys = list(iter_latest_ply_per_dir(
#         search_dir,
#         mode=args.latest_mode,
#         only_visualresults=bool(args.only_visualresults)
#     ))
#     if not cand_plys:
#         print(f"[WARN] {search_dir} 下未找到任何 PLY")
#         return

#     # 全局 target_n
#     cap = args.target_n if (args.target_n and args.target_n > 0) else n_ref
#     global_target_n = int(min(cap, n_ref))
#     if global_target_n <= 0:
#         print("[WARN] 全局 target_n = 0，退出")
#         return

#     # 参考点云全局 FPS
#     ref_fps_global = FPS_sampling(pc_ref_raw, global_target_n, pre_factor=30, seed=args.seed)

#     # 保存一次全局参考（可选）
#     ref_common_path = os.path.join(root, "evalue", "_ref_uniform_common.ply")
#     try:
#         save_points(ref_fps_global, ref_common_path, ascii=bool(args.save_ascii))
#     except Exception:
#         pass

#     cfg = Cfg(
#         target_n=global_target_n,
#         seed=args.seed,
#         taus=tuple(args.taus),
#         add_p2m=not args.no_p2m,
#         latest_mode=args.latest_mode,
#         mesh_sample_n=(args.mesh_sample_n if args.mesh_sample_n and args.mesh_sample_n > 0 else None),
#         apply_denorm=bool(args.apply_denorm),
#         save_unified=bool(args.save_unified),
#         save_ascii=bool(args.save_ascii),
#         only_visualresults=bool(args.only_visualresults),
#         sample_multiplier=int(args.sample_multiplier)
#     )

#     print(f"[info] 全局 target_n = {global_target_n} | ref_filtered={n_ref} | files={len(cand_plys)}")
#     for idx, ply in enumerate(cand_plys):
#         evaluate_one_pred(ply, root, ref_fps_global, center, scale, cfg, idx)


# if __name__ == "__main__":
#     main()


from __future__ import annotations

import argparse
import json
import os
from typing import Optional, Tuple, Dict, List

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree
from scipy.stats import gaussian_kde

EPS = 1e-12

def load_point_cloud(path: str) -> np.ndarray:
    ext = os.path.splitext(path)[1].lower()
    if ext in {".ply", ".pcd"}:
        pcd = o3d.io.read_point_cloud(path)
        pts = np.asarray(pcd.points)
        if pts.size == 0:
            raise ValueError(f"Empty point cloud: {path}")
        return pts.astype(np.float64)
    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(".npy should be (N,3)")
        return arr.astype(np.float64)
    raise ValueError(f"Unsupported extension {ext}")


def load_mesh_if_possible(ply_path):
    
    try:
        mesh = trimesh.load_mesh(ply_path, process=False)
    except Exception:
        return None

    if isinstance(mesh, trimesh.Scene):
        meshes = [g for g in mesh.geometry.values() if isinstance(g, trimesh.Trimesh)]
        if len(meshes) == 0:
            return None
        mesh = trimesh.util.concatenate(meshes)

    if (not isinstance(mesh, trimesh.Trimesh)) or (mesh.vertices is None) or (len(mesh.vertices) == 0):
        return None
    if (mesh.faces is None) or (len(mesh.faces) == 0):
        return None
    return mesh


def save_points(points, path, ascii = False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pc = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    ok = o3d.io.write_point_cloud(path, pc, write_ascii=ascii)
    if not ok:
        raise RuntimeError(f"Failed to save point cloud: {path}")


def sample_mesh_uniform(mesh, n, seed = 0):

    if mesh.faces is None or len(mesh.faces) == 0:
        return np.asarray(mesh.vertices, dtype=np.float64)
    try:
        rng = np.random.default_rng(seed)
        pts, _ = trimesh.sample.sample_surface_even(mesh, n, random_state=rng)
    except Exception:
        pts, _ = trimesh.sample.sample_surface(mesh, n)
    return pts.astype(np.float64, copy=False)


def _fps_numpy(points, M, seed = 0):
    N = len(points)
    if M <= 0 or N <= M:
        return points
    rng = np.random.default_rng(seed)
    start = int(rng.integers(0, N))
    sel = [start]
    d2 = np.full(N, np.inf, dtype=np.float64)
    last = points[start]
    for _ in range(M - 1):
        diff = points - last
        d2 = np.minimum(d2, np.einsum('ij,ij->i', diff, diff))
        idx = int(np.argmax(d2))
        sel.append(idx)
        last = points[idx]
    return points[sel]


def FPS_sampling(points, down_sample, pre_factor = 30, seed = 42):

    N = points.shape[0]
    if down_sample is None or down_sample <= 0 or N <= down_sample:
        return points.copy()

    if N > pre_factor * down_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, pre_factor * down_sample, replace=False)
        subset = points[idx]
    else:
        subset = points

    try:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(subset))
        pcd_down = pcd.farthest_point_down_sample(down_sample)
        out = np.asarray(pcd_down.points)
        if out.shape[0] == down_sample:
            return out
        return _fps_numpy(subset, down_sample, seed=seed)
    except Exception:
        return _fps_numpy(subset, down_sample, seed=seed)


def unify_pair_sampling_with_ref(pred_pts0, ref_fps_global, target_n, seed = 0):

    n_pred = len(pred_pts0)
    n_ref  = len(ref_fps_global)
    eff_n = min(target_n, n_pred, n_ref) if (target_n and target_n > 0) else min(n_pred, n_ref)

    pred = FPS_sampling(pred_pts0, eff_n, pre_factor=30, seed=seed) if n_pred > eff_n else pred_pts0
    ref  = FPS_sampling(ref_fps_global, eff_n, pre_factor=30, seed=seed) if n_ref  > eff_n else ref_fps_global
    return pred, ref, eff_n


def _tree_dists(a, b):
    tb, ta = cKDTree(b), cKDTree(a)
    d_ab = ta.query(b)[0]
    d_ba = tb.query(a)[0]
    return d_ab, d_ba


def compute_asd(pc_ref, pc_eval):
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    return {
        "max_ref_to_eval": float(d_ab.max()),
        "mean_ref_to_eval": float(d_ab.mean()),
        "max_eval_to_ref": float(d_ba.max()),
        "mean_eval_to_ref": float(d_ba.mean()),
        "asd": float((d_ab.mean() + d_ba.mean()) / 2.0),
    }


def compute_chamfer(pc_ref, pc_eval):
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    return float((d_ab ** 2).mean() + (d_ba ** 2).mean())


def compute_chamfer_l1(pc_ref, pc_eval):
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    return float(d_ab.mean() + d_ba.mean())


def compute_hd(pc_ref, pc_eval, pct = 100.0):
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    if pct >= 100.0:
        return float(max(d_ab.max(), d_ba.max()))
    return float(max(np.percentile(d_ab, pct), np.percentile(d_ba, pct)))


def _inv_density_weights(pc, k = 8):
    dists, _ = cKDTree(pc).query(pc, k=k+1)
    r = dists[:, -1] + 1e-12
    w = 1.0 / r
    w /= w.sum()
    return w


def chamfer_weighted(a, b, k = 8):
    wa = _inv_density_weights(a, k)
    wb = _inv_density_weights(b, k)
    tb, ta = cKDTree(b), cKDTree(a)
    da = tb.query(a)[0]
    db = ta.query(b)[0]
    return float((wa * (da**2)).sum() + (wb * (db**2)).sum())


def surface_dice_metrics(pc_pred, pc_ref, tau):
    t_pred, t_ref = cKDTree(pc_pred), cKDTree(pc_ref)
    d_ref2pred = t_pred.query(pc_ref)[0]
    d_pred2ref = t_ref.query(pc_pred)[0]
    acc = (d_pred2ref <= tau).mean()
    cov = (d_ref2pred <= tau).mean()
    f1  = 2 * acc * cov / (acc + cov + 1e-12)
    return {"acc": float(acc), "cov": float(cov), "f1": float(f1)}


def point_to_mesh_dist(pts, mesh):
    pq = trimesh.proximity.ProximityQuery(mesh)
    try:
        d = np.abs(pq.signed_distance(pts))
    except Exception:
        d = pq.distance(pts)
    return np.asarray(d, dtype=np.float64)




def gaussian_curvature(mesh):
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    angle_sum = np.zeros(len(verts))
    vert_area = np.zeros(len(verts))

    for i0, i1, i2 in faces:
        p0, p1, p2 = verts[[i0, i1, i2]]
        a = np.linalg.norm(p1 - p2)
        b = np.linalg.norm(p0 - p2)
        c = np.linalg.norm(p0 - p1)
        if a < EPS or b < EPS or c < EPS:
            continue

        def safe_angle(x, y, z):
            denom = 2 * y * z
            if denom < EPS:
                return 0.0
            cos_val = np.clip((y*y + z*z - x*x) / denom, -1.0, 1.0)
            return np.arccos(cos_val)

        ang0 = safe_angle(a, b, c)
        ang1 = safe_angle(b, a, c)
        ang2 = safe_angle(c, a, b)
        angle_sum[[i0, i1, i2]] += [ang0, ang1, ang2]

        tri_area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0))
        vert_area[[i0, i1, i2]] += tri_area / 3.0

    k = (2 * np.pi - angle_sum) / (vert_area + EPS)
    return k[np.isfinite(k)]



def _estimate_spacing_median_rk(points, k = 8):
    if points.shape[0] <= k:
        return 0.0
    dists, _ = cKDTree(points).query(points, k=k+1)
    rk = dists[:, -1]
    rk = rk[np.isfinite(rk)]
    if rk.size == 0:
        return 0.0
    return float(np.median(rk))


def compute_chamfer_truncated(pc_ref: np.ndarray, pc_eval: np.ndarray, tau: float) -> float:

    if tau <= 0:
        raise ValueError("tau must be > 0 for truncated Chamfer")
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    t2 = tau * tau
    return float(np.minimum(d_ab**2, t2).mean() + np.minimum(d_ba**2, t2).mean())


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


def normal_consistency_symmetric(R, P, nR, nP):

    if nR is None or nP is None:
        return None
    if (len(nR) != len(R)) or (len(nP) != len(P)):
        return None
    treeR = cKDTree(R)
    treeP = cKDTree(P)
    # P -> R
    idxR = treeR.query(P)[1]
    cos1 = np.abs(np.sum(nP * nR[idxR], axis=1))
    # R -> P
    idxP = treeP.query(R)[1]
    cos2 = np.abs(np.sum(nR * nP[idxP], axis=1))
    return float(0.5 * (cos1.mean() + cos2.mean()))



def iter_latest_ply_per_dir(search_dir, mode = "name", only_visualresults: bool = True):
    for root, _, files in os.walk(search_dir):
        if only_visualresults and os.path.basename(root) != "visualresults":
            continue
        plys = [os.path.join(root, n) for n in files if n.lower().endswith(".ply")]
        if not plys:
            continue
        if mode == "mtime":
            latest = max(plys, key=lambda p: os.path.getmtime(p))
        else:
            latest = max(plys, key=lambda p: os.path.basename(p))
        yield latest




class Cfg:
    def __init__(self, target_n,
                 seed, taus,
                 add_p2m, latest_mode,
                 mesh_sample_n,
                 apply_denorm,
                 save_unified,
                 save_ascii,
                 only_visualresults,
                 sample_multiplier,
                 tcd_tau,
                 tcd_alpha,
                 tcd_k,
                 nc_knn):
        self.target_n = target_n
        self.seed = seed
        self.taus = taus
        self.add_p2m = add_p2m
        self.latest_mode = latest_mode
        self.mesh_sample_n = mesh_sample_n
        self.apply_denorm = apply_denorm
        self.save_unified = save_unified
        self.save_ascii = save_ascii
        self.only_visualresults = only_visualresults
        self.sample_multiplier = sample_multiplier
        self.tcd_tau = tcd_tau
        self.tcd_alpha = tcd_alpha
        self.tcd_k = tcd_k
        self.nc_knn = nc_knn


def estimate_global_target_n(mesh_paths, pc_ref_raw, sample_multiplier, preset_target_n):

    count_ref = pc_ref_raw.shape[0]

    valid_meshes = []
    pred_counts = []

    for mesh_path in mesh_paths:
        mesh = load_mesh_if_possible(mesh_path)
        if mesh is None:
            continue

        mesh_vertices_size = len(mesh.vertices)
        print(mesh_path, mesh_vertices_size)

        if mesh_vertices_size <= 0:
            print(f"预扫后为空，跳过：{mesh_path}")
            continue
        valid_meshes.append(mesh_path)
        pred_counts.append(mesh_vertices_size)

    if not valid_meshes:
        return 0, [], {"count_ref": count_ref, "min_pred": 0, "preset": preset_target_n or 0}

    cap = preset_target_n if (preset_target_n and preset_target_n > 0) else float("inf")
    min_pred = min(pred_counts * sample_multiplier) if pred_counts else 0
    global_n = int(min(cap, count_ref, min_pred))

    return global_n, valid_meshes


def evaluate_one_pred(ply_path, root, ref_fps_global,
                      center, scale, cfg, idx):
    stem = os.path.splitext(os.path.basename(ply_path))[0]
    mesh = load_mesh_if_possible(ply_path)
    if mesh is None:
        print(f"非网格或无面片：{ply_path}")
        return

    if cfg.apply_denorm:
        mesh.vertices = (np.asarray(mesh.vertices) * float(scale)) + np.asarray(center, dtype=np.float64)

    curv = gaussian_curvature(mesh)
    std_c = float(np.std(curv)) if curv.size else 0.0
    try:
        dens0 = float(gaussian_kde(curv)(0)) if curv.size >= 2 else 0.0
    except Exception:
        dens0 = 0.0

    sample_n = cfg.mesh_sample_n or max(cfg.sample_multiplier * cfg.target_n, 20000)
    pred_pts0 = sample_mesh_uniform(mesh, n=sample_n, seed=cfg.seed)

    pred_pts, ref_pts, eff_n = unify_pair_sampling_with_ref(
        pred_pts0, ref_fps_global, cfg.target_n, seed=cfg.seed
    )

    n_ref = _o3d_estimate_normals(ref_pts, knn=cfg.nc_knn)
    n_pred = _o3d_estimate_normals(pred_pts, knn=cfg.nc_knn)

    base = os.path.join(root, "evalue", stem)
    if cfg.save_unified:
        save_points(pred_pts, os.path.join(base, "pred_uniform.ply"), ascii=cfg.save_ascii)
        save_points(ref_pts,  os.path.join(base, "ref_uniform.ply"),  ascii=cfg.save_ascii)

    asd  = compute_asd(ref_pts, pred_pts)
    cd2  = compute_chamfer(ref_pts, pred_pts)
    cdw  = chamfer_weighted(ref_pts, pred_pts, k=8)
    cd_l1= compute_chamfer_l1(ref_pts, pred_pts)
    hd   = compute_hd(ref_pts, pred_pts, 100.0)
    hd95 = compute_hd(ref_pts, pred_pts, 95.0)

    if cfg.tcd_tau and cfg.tcd_tau > 0:
        tcd_tau_used = float(cfg.tcd_tau)
    else:
        spacing = _estimate_spacing_median_rk(ref_pts, k=cfg.tcd_k)
        tcd_tau_used = float(cfg.tcd_alpha * spacing if spacing > 0 else 0.0)
    tcd2 = compute_chamfer_truncated(ref_pts, pred_pts, tcd_tau_used) if tcd_tau_used > 0 else float("nan")

    nc = normal_consistency_symmetric(ref_pts, pred_pts, n_ref, n_pred)
    if nc is None:
        nc = float("nan")

    row = {
        "iter": idx,
        "N_pred": len(pred_pts),
        "N_ref":  len(ref_pts),
        "effective_n": eff_n,
        "voxel": 0.0,
        "max_d1": asd["max_ref_to_eval"],
        "mean_d1": asd["mean_ref_to_eval"],
        "max_d2": asd["max_eval_to_ref"],
        "mean_d2": asd["mean_eval_to_ref"],
        "asd": asd["asd"],
        "cd": cd2,
        "cd_l1": cd_l1,
        "tcd2": tcd2,
        "tcd_tau": tcd_tau_used,
        "cdw": cdw,
        "hd": hd,
        "hd95": hd95,
        "density0": dens0,
        "std_curv": std_c,
        "nc": nc,
    }
    for t in cfg.taus:
        s = surface_dice_metrics(pred_pts, ref_pts, tau=t)
        row[f"sdice@{t}_acc"] = s["acc"]
        row[f"sdice@{t}_cov"] = s["cov"]
        row[f"sdice@{t}_f1"]  = s["f1"]

    if cfg.add_p2m:
        d = point_to_mesh_dist(ref_pts, mesh)
        row["C_to_mesh_mean"] = float(d.mean())
        row["C_to_mesh_p95"]  = float(np.percentile(d, 95.0))
        row["C_to_mesh_max"]  = float(d.max())

    txt_path = os.path.join(base, "evalue.txt")
    if not os.path.exists(txt_path):
        write_header(txt_path, tuple(cfg.taus), cfg.add_p2m)
    append_result(txt_path, make_header(tuple(cfg.taus), cfg.add_p2m), row)

    print(f"[OK] {stem}: N={len(pred_pts)}/{len(ref_pts)} effN={eff_n} "
          f"ASD={row['asd']:.4f} CD2={row['cd']:.4f} CD_L1={row['cd_l1']:.4f} "
          f"TCD2={row['tcd2']:.4f} (tau={tcd_tau_used:.4f}) HD95={row['hd95']:.4f} NC={nc:.4f}")



def make_header(taus, add_p2m):
    cols = [
        "iter",
        "N_pred","N_ref","effective_n","voxel",
        "max_d1","mean_d1","max_d2","mean_d2","asd",
        "cd",           # squared Chamfer
        "cd_l1",        # L1 Chamfer
        "tcd2","tcd_tau",
        "cdw","hd","hd95",
        "density0","std_curv",
        "nc"
    ]
    for t in taus:
        cols += [f"sdice@{t}_acc", f"sdice@{t}_cov", f"sdice@{t}_f1"]
    if add_p2m:
        cols += ["C_to_mesh_mean","C_to_mesh_p95","C_to_mesh_max"]
    return cols


def write_header(txt_path, taus, add_p2m):
    os.makedirs(os.path.dirname(txt_path), exist_ok=True)
    hdr = "\t".join(make_header(taus, add_p2m)) + "\n"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(hdr)


def _format_value(k, v):
    if k in {"iter","N_pred","N_ref","effective_n"}:
        return f"{int(v)}"
    if k in {"density0", "std_curv"}:
        return f"{float(v):.6e}"
    if k in {"voxel","tcd_tau"}:
        return f"{float(v):.6f}"
    try:
        return f"{float(v):.6f}"
    except Exception:
        return str(v)


def append_result(txt_path, cols, row):
    with open(txt_path, "a", encoding="utf-8") as f:
        line = "\t".join(_format_value(k, row.get(k, "")) for k in cols) + "\n"
        f.write(line)


def parse_args():
    p = argparse.ArgumentParser(description="ASD/CD/CDw/HD/SurfaceDice (+L1 CD, Truncated CD, Normal Consistency)")
    p.add_argument("--root", default="./data/longspine", help="数据集根目录（包含 slice2pointclouds 与 out)")
    p.add_argument("--only_visualresults", type=int, default=1, help="1=只在名为 visualresults 的目录里挑；0=所有包含 .ply 的目录都挑")
    p.add_argument("--latest_mode", choices=["name", "mtime"], default="name", help="每目录取最新 PLY 的方式: name=按文件名排序, mtime=按修改时间")
    p.add_argument("--target_n", type=int, default=80000, help="全局目标点数（将取 min(target_n, len(ref)))")
    p.add_argument("--seed", type=int, default=0, help="随机种子（用于 FPS / 采样）")
    p.add_argument("--taus", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="Surface Dice 的阈值列表（单位需与坐标单位一致）")
    p.add_argument("--no_p2m", type=int, default=1, help="1=关闭 C→mesh 单向距离统计, 0=开启")
    p.add_argument("--mesh_sample_n", type=int, default=0, help="评估阶段网格表面过采样数量, 0=自动: max(sample_multiplier * target_n, 20000)")
    p.add_argument("--sample_multiplier", type=int, default=4, help="自动表面过采样倍率（作用于网格三角面表面采样）")
    p.add_argument("--apply_denorm", type=int, default=0, help="1=将预测网格按 recons_params 的 center/scale 反归一化, 0=不处理")
    p.add_argument("--save_unified", type=int, default=1, help="1=保存统一后的 pred/ref 点云到 evalue/<stem>/, 0=不保存")
    p.add_argument("--save_ascii", type=int, default=0, help="保存 PLY 是否使用 ASCII, 默认二进制")

    # 截断 Chamfer & 法向一致性参数
    p.add_argument("--tcd_tau", type=float, default=0.0, help="截断 Chamfer 的绝对阈值（单位同坐标；<=0 则自动估计）")
    p.add_argument("--tcd_alpha", type=float, default=2.0, help="自动阈值：tau = alpha * median(r_k)")
    p.add_argument("--tcd_k", type=int, default=8, help="自动阈值的 r_k 近邻 k")
    p.add_argument("--nc_knn", type=int, default=30, help="法向估计的 KNN 邻居数")

    return p.parse_args()




def main():
    args = parse_args()
    root = os.path.abspath(args.root)
    search_dir = os.path.join(root, "out")

    recon_p = os.path.join(root, "slice2pointclouds", "recons_params.json")
    edge_p  = os.path.join(root, "slice2pointclouds", "edge_all.ply")
    if not (os.path.exists(recon_p) and os.path.exists(edge_p)):
        raise FileNotFoundError("缺少 slice2pointclouds/recons_params.json 或 edge_all.ply")

    with open(recon_p, "r", encoding="utf-8") as f:
        rc = json.load(f)
    center = np.array(rc["normalize_center"], float)
    scale  = float(rc["normalize_scale"])

    # 读取参考点云（不做离群过滤）
    pc_ref_raw = load_point_cloud(edge_p)
    n_ref = len(pc_ref_raw)
    if n_ref <= 0:
        print("[WARN] 参考点云为空，退出")
        return

    # 候选：每目录只取一个“最新”的 PLY
    cand_plys = list(iter_latest_ply_per_dir(
        search_dir,
        mode=args.latest_mode,
        only_visualresults=bool(args.only_visualresults)
    ))
    if not cand_plys:
        print(f"[WARN] {search_dir} 下未找到任何 PLY")
        return

    # 全局 target_n
    cap = args.target_n if (args.target_n and args.target_n > 0) else n_ref
    
    global_target_n = int(min(cap, n_ref))

    global_target_n, valid_meshes = estimate_global_target_n(cand_plys, pc_ref_raw, sample_multiplier = args.sample_multiplier, preset_target_n=args.target_n)
    print(global_target_n)

    if global_target_n <= 0:
        print("[WARN] 全局 target_n = 0，退出")
        return

    # 参考点云全局 FPS
    ref_fps_global = FPS_sampling(pc_ref_raw, global_target_n, pre_factor=30, seed=args.seed)

    # 保存一次全局参考（可选）
    ref_common_path = os.path.join(root, "evalue", "_ref_uniform_common.ply")
    try:
        save_points(ref_fps_global, ref_common_path, ascii=bool(args.save_ascii))
    except Exception:
        pass

    cfg = Cfg(
        target_n=global_target_n,
        seed=args.seed,
        taus=tuple(args.taus),
        add_p2m=not args.no_p2m,
        latest_mode=args.latest_mode,
        mesh_sample_n=(args.mesh_sample_n if args.mesh_sample_n and args.mesh_sample_n > 0 else None),
        apply_denorm=bool(args.apply_denorm),
        save_unified=bool(args.save_unified),
        save_ascii=bool(args.save_ascii),
        only_visualresults=bool(args.only_visualresults),
        sample_multiplier=int(args.sample_multiplier),
        tcd_tau=float(args.tcd_tau),
        tcd_alpha=float(args.tcd_alpha),
        tcd_k=int(args.tcd_k),
        nc_knn=int(args.nc_knn)
    )

    print(f"[info] 全局 target_n = {global_target_n} | ref_size={n_ref} | files={len(cand_plys)}")
    for idx, ply in enumerate(cand_plys):
        evaluate_one_pred(ply, root, ref_fps_global, center, scale, cfg, idx)


if __name__ == "__main__":
    main()

