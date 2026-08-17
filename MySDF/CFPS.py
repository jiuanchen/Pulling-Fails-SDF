import argparse
import math
from pathlib import Path

import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
from tqdm.auto import tqdm


def npts(pcd: o3d.geometry.PointCloud) -> int:
    return np.asarray(pcd.points).shape[0]


def load_point_cloud(path: str) -> o3d.geometry.PointCloud:
    ext = Path(path).suffix.lower()
    if ext in {".ply", ".pcd"}:
        return o3d.io.read_point_cloud(path)
    if ext == ".npy":
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f"Expected an [N, 3] .npy array, got {arr.shape}.")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(arr)
        return pcd
    raise ValueError(f"Unsupported file extension: {ext}")


def save_point_cloud(pcd: o3d.geometry.PointCloud, path: str):
    if not o3d.io.write_point_cloud(path, pcd):
        raise IOError(f"Failed to write point cloud: {path}")


def curvature_scores(pcd: o3d.geometry.PointCloud, k: int = 30) -> np.ndarray:
    xyz = np.asarray(pcd.points)
    nn = NearestNeighbors(n_neighbors=k).fit(xyz)
    idx = nn.kneighbors(xyz, return_distance=False)
    eig_min, eig_sum = [], []
    for nb in idx:
        P = xyz[nb] - xyz[nb[0]]
        C = P.T @ P / k
        w, _ = np.linalg.eigh(C)
        eig_min.append(w[0])
        eig_sum.append(w.sum())
    curv = np.array(eig_min) / (np.array(eig_sum) + 1e-12)
    curv /= curv.max() + 1e-12
    return curv


def k_curv(pcd: o3d.geometry.PointCloud) -> int:
    n = npts(pcd)
    return int(np.clip(round((n ** (1 / 3)) / 8), 15, 50))


def voxel_down_sample_with_trace(pcd: o3d.geometry.PointCloud, voxel_size: float):
    """返回 (下采样点云, 原始索引 ndarray)。若无 trace API 自动退化。"""
    # 1⃣ CPU backend 尝试
    cpu_geo = getattr(o3d, "cpu", None)
    if cpu_geo and hasattr(cpu_geo.pybind.geometry, "voxel_down_sample_and_trace"):
        ds, _, trace = cpu_geo.pybind.geometry.voxel_down_sample_and_trace(
            pcd,
            voxel_size,
            pcd.get_min_bound() - 1e-6,
            pcd.get_max_bound() + 1e-6,
            False,
        )
        idx = np.array([t[0] for t in trace], dtype=int)
        return ds, idx

    # 2⃣ 直接 backend (某些 CPU-only 版本)
    if hasattr(o3d.geometry, "voxel_down_sample_and_trace"):
        ds, _, trace = o3d.geometry.voxel_down_sample_and_trace(
            pcd,
            voxel_size,
            pcd.get_min_bound() - 1e-6,
            pcd.get_max_bound() + 1e-6,
            False,
        )
        idx = np.array([t[0] for t in trace], dtype=int)
        return ds, idx

    # 3⃣ Fallback：voxel_down_sample + KD 配对最近原始点
    ds = pcd.voxel_down_sample(voxel_size)
    xyz_orig = np.asarray(pcd.points)
    xyz_ds = np.asarray(ds.points)
    nn = NearestNeighbors(n_neighbors=1).fit(xyz_orig)
    idx = nn.kneighbors(xyz_ds, return_distance=False).reshape(-1)
    return ds, idx


def adaptive_voxel_downsample_idx(
    pcd: o3d.geometry.PointCloud,
    target_n: int,
    tol: float = 0.05,
    max_iter: int = 10,
):
    N = npts(pcd)
    if N <= target_n:
        return pcd, 0.0, np.arange(N)

    diag = np.linalg.norm(pcd.get_max_bound() - pcd.get_min_bound())
    v = diag * (N / target_n) ** (1 / 3) * 0.015  # 缩小初值系数
    v_min, v_max = v * 0.1, v * 10
    best_ds, best_idx, best_err = None, None, float("inf")

    for _ in range(max_iter):
        ds, idx = voxel_down_sample_with_trace(pcd, v)
        err = abs(len(idx) - target_n) / target_n
        if err < best_err:
            best_ds, best_idx, best_err = ds, idx, err
        if err <= tol:
            return pcd.select_by_index(idx), v, idx
        if len(idx) > target_n:
            v_min, v = v, (v + v_max) / 2
        else:
            v_max, v = v, (v + v_min) / 2
    return pcd.select_by_index(best_idx), v, best_idx


def fps(xyz: np.ndarray, m: int) -> np.ndarray:
    n = len(xyz)
    idx = np.empty(m, dtype=int)
    idx[0] = np.random.randint(n)
    dist = np.full(n, np.inf)
    for i in range(1, m):
        p = xyz[idx[i - 1]]
        dist = np.minimum(dist, np.linalg.norm(xyz - p, axis=1))
        idx[i] = np.argmax(dist)
    return idx


def feature_aware_cfps(
    pcd: o3d.geometry.PointCloud,
    target_n: int = 50_000,
    tau: float = 0.9,
    oversample: float = 1.3,
    cfps_ratio: float = 0.3,
):
    curv = curvature_scores(pcd, k_curv(pcd))
    key_mask = curv > np.quantile(curv, tau)
    key_pts = pcd.select_by_index(np.where(key_mask)[0])
    rest_pcd = pcd.select_by_index(np.where(~key_mask)[0])

    rest_target = int(target_n * oversample) - npts(key_pts)
    rest_target = max(rest_target, target_n // 4)
    rest_ds, vox, _ = adaptive_voxel_downsample_idx(rest_pcd, rest_target)

    merged = key_pts + rest_ds
    curv_m = curvature_scores(merged, k_curv(merged))

    keep_n = int(target_n * cfps_ratio)
    idx_high = np.argsort(-curv_m)[:keep_n]
    idx_rest = np.argsort(-curv_m)[keep_n:]

    xyz = np.asarray(merged.points)
    idx_fps = fps(xyz[idx_rest], target_n - keep_n)
    idx_fin = np.hstack([idx_high, idx_rest[idx_fps]])

    return merged.select_by_index(idx_fin.tolist()), vox


def parse_args() -> argparse.Namespace:
    pa = argparse.ArgumentParser(
        description="Feature-aware CFPS point-cloud downsampling.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    pa.add_argument("--in_path", type = str, default = 'data/thyroid1/slice2pointclouds/full.ply', help="point cloud path (.ply/.pcd/.npy)")
    # edge_recons       full
    pa.add_argument("--target", type=int, default=256, help="Target number of points")
    pa.add_argument("--tau", type=float, default=0.9, help="High-curvature quantile threshold")
    pa.add_argument("--oversample", type=float, default=1.3, help="First-stage oversampling ratio")
    pa.add_argument("--cfps_ratio", type=float, default=0.3, help="Final high-curvature retention ratio")
    pa.add_argument("--out", type=str, help="Output path (default: input name with _fa suffix)")

#     pa.add_argument("--in_path", type = str, default = './data/longspine/slice2pointclouds/full.ply', help="point cloud path (.ply/.pcd/.npy)")
#     pa.add_argument("--target", type=int, default=64)
#     pa.add_argument("--tau", type=float, default=.9)
#     pa.add_argument("--oversample", type=float, default=1.5)
#     pa.add_argument("--cfps_ratio", type=float, default=.3)
#     pa.add_argument("--out", type=str)

    return pa.parse_args()

def main():
    args = parse_args()
    pcd = load_point_cloud(args.in_path)
    final, vox = feature_aware_cfps(
        pcd, args.target, args.tau, args.oversample, args.cfps_ratio
    )

    out_path = args.out or (Path(args.in_path).with_suffix("").as_posix() + "_fa.ply")
    save_point_cloud(final, out_path)

    print(
        f"Input: {npts(pcd):,} points -> output: {npts(final):,} "
        f"(target: {args.target:,})"
    )
    print(f"Voxel size: {vox:.6f}\nSaved to: {out_path}")

if __name__ == "__main__":
    main()

