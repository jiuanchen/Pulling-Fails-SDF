#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os, argparse, numpy as np
from sklearn.neighbors import NearestNeighbors

# 尝试用 open3d 或 trimesh 读写 PLY
try:
    import open3d as o3d
    HAS_O3D = True
except Exception:
    HAS_O3D = False

try:
    import trimesh
    HAS_TRIMESH = True
except Exception:
    HAS_TRIMESH = False


def log(*a): print(*a, flush=True)


def compute_vector_sum(points, k=8):
    """
    对每个点，取 k 个近邻，计算 (邻点 - 自身) 的向量和，作为“边缘强度”。
    返回 vectors (N,3), magnitudes (N,)
    """
    assert points.ndim == 2 and points.shape[1] == 3
    k = max(1, min(int(k), points.shape[0]-1))
    nn = NearestNeighbors(n_neighbors=k+1).fit(points)
    _, idx = nn.kneighbors(points)              # idx[:,0] 是自身
    neighbors = points[idx[:,1:]]               # (N,k,3)
    vectors = (neighbors - points[:,None,:]).sum(axis=1)   # (N,3)
    magnitudes = np.linalg.norm(vectors, axis=1)
    return vectors.astype(np.float32), magnitudes.astype(np.float32)


def estimate_spacing(points, percentile=50):
    """
    用最近邻距离的分位数估点间距（可用于 'auto' 阈值）。
    """
    nn = NearestNeighbors(n_neighbors=2).fit(points)
    d, _ = nn.kneighbors(points)
    nearest = d[:,1]
    return float(np.percentile(nearest, percentile))


def load_points_from_ply(p):
    """
    兼容点云或网格 PLY，返回 Nx3 float32
    """
    if HAS_O3D:
        pcd = o3d.io.read_point_cloud(p)
        if np.asarray(pcd.points).size > 0:
            return np.asarray(pcd.points, dtype=np.float32)
        mesh = o3d.io.read_triangle_mesh(p)
        if np.asarray(mesh.vertices).size > 0:
            return np.asarray(mesh.vertices, dtype=np.float32)

    if HAS_TRIMESH:
        m = trimesh.load(p, process=False)
        if hasattr(m, "vertices") and m.vertices is not None:
            return np.asarray(m.vertices, dtype=np.float32)
        if isinstance(m, trimesh.points.PointCloud):
            return np.asarray(m.vertices, dtype=np.float32)

    raise RuntimeError(f"无法读取点：{p}")


def save_points_to_ply(points, out_ply):
    points = np.asarray(points, dtype=np.float32)
    os.makedirs(os.path.dirname(out_ply), exist_ok=True)

    if HAS_O3D:
        pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
        ok = o3d.io.write_point_cloud(out_ply, pcd, write_ascii=False, print_progress=False)
        if not ok: raise RuntimeError(f"Open3D fail: {out_ply}")
        return

    if HAS_TRIMESH:
        trimesh.points.PointCloud(points).export(out_ply); return

    raise RuntimeError("lack open3d or trimesh")


def find_all_fullply(root):
    t = []
    for cur, _, files in os.walk(root):
        for fn in files:
            if fn.lower() == "full.ply":
                t.append(os.path.join(cur, fn))
    return sorted(t)


def parse_args():
    p = argparse.ArgumentParser(description="按向量模长阈值筛选边缘点（无外扩采样）")
    p.add_argument("--root", type=str, default='./data', help="根目录，如 ./a")
    p.add_argument("--k", type=int, default=8, help="近邻数")
    p.add_argument("--mag_thresh", type=str, default="percent@90",
                   help="阈值：'percent@98' | 数值 | 'auto'(=dis_est*k/2)")
    p.add_argument("--percentile", type=float, default=50,
                   help="dis_est 的分位数（仅在 mag_thresh=auto 时使用）")
    return p.parse_args()


def resolve_threshold(mag_thresh, magnitudes, dis_est, k):
    if isinstance(mag_thresh, str) and mag_thresh.startswith("percent@"):
        p = float(mag_thresh.split("@")[1])
        return float(np.percentile(magnitudes, p))
    if isinstance(mag_thresh, str) and mag_thresh.lower() == "auto":
        return float(dis_est) * float(k) / 2.0
    return float(mag_thresh)


def process_one(full_ply, args):
    log(f"\n[>>>] 处理: {full_ply}")
    pts = load_points_from_ply(full_ply)
    if pts.shape[0] < 8:
        log(f"[skip] 点太少（{pts.shape[0]}）"); return

    _, mags = compute_vector_sum(pts, k=args.k)

    dis_est = None
    if isinstance(args.mag_thresh, str) and args.mag_thresh.lower() == "auto":
        dis_est = estimate_spacing(pts, percentile=args.percentile)
        log(f"[info] dis_est(p{args.percentile:.0f}) = {dis_est:.6f}")

    thr = resolve_threshold(dis_est * 4, mags, dis_est, args.k)
    log(f"[info] magnitude 阈值 = {thr:.6f}")

    mask = mags > thr
    edge_pts = pts[mask]
    log(f"[info] 选中边缘点数: {edge_pts.shape[0]} / {pts.shape[0]}")

    # 4) 保存
    out_ply = os.path.join(os.path.dirname(full_ply), "edge_recons_new.ply")
    save_points_to_ply(edge_pts, out_ply)
    log(f"[ok] 写出: {out_ply}")


def main():
    args = parse_args()
    files = find_all_fullply(args.root)
    if not files:
        log("[warn] 未找到 full.ply"); return
    log(f"[count] 发现 {len(files)} 个 full.ply")
    for fp in files:
        try:
            process_one(fp, args)
        except Exception as e:
            log(f"[error] 处理失败: {fp}\n        {e}")


if __name__ == "__main__":
    main()
