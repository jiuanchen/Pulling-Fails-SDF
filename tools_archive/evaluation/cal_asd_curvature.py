#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Robust A/B vs C evaluation for PLY inputs (mesh or point cloud).
- Unify sampling distribution (voxel downsample + FPS)
- Metrics: ASD, Chamfer, Weighted Chamfer, HD, HD95, SurfaceDice@taus
- Optional ICP alignment (A->C, B->C)
- Optional point-to-mesh distances if A/B are meshes
"""

from __future__ import annotations
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import open3d as o3d
import trimesh
from scipy.spatial import cKDTree

# -------------------------------
# I/O utilities
# -------------------------------

@dataclass
class Geo:
    """Unified geometry holder."""
    points: Optional[np.ndarray]    # (N,3) or None if only mesh
    mesh: Optional[trimesh.Trimesh] # mesh if available, else None

def _load_as_trimesh(path: Path) -> Optional[trimesh.Trimesh]:
    try:
        obj = trimesh.load(str(path), process=False)
        if isinstance(obj, trimesh.Trimesh):
            if obj.vertices is not None and len(obj.vertices) > 0:
                return obj
        elif isinstance(obj, trimesh.Scene):
            # merge geometries if it's a scene
            m = trimesh.util.concatenate([g for g in obj.geometry.values() if isinstance(g, trimesh.Trimesh)])
            if m.vertices is not None and len(m.vertices) > 0:
                return m
        # trimesh.PointCloud or others -> not a surface mesh for our purpose
        return None
    except Exception:
        return None

def _load_points_with_o3d(path: Path) -> Optional[np.ndarray]:
    try:
        pcd = o3d.io.read_point_cloud(str(path))
        pts = np.asarray(pcd.points, dtype=np.float64)
        return pts if pts.size else None
    except Exception:
        return None

def load_geometry(path: Path) -> Geo:
    """Load PLY as mesh if faces exist; otherwise as point cloud."""
    mesh = _load_as_trimesh(path)
    if mesh is not None and mesh.faces is not None and len(mesh.faces) > 0:
        return Geo(points=np.asarray(mesh.vertices, dtype=np.float64), mesh=mesh)
    # fall back to point cloud
    pts = _load_points_with_o3d(path)
    if pts is None and mesh is not None:
        # trimesh produced vertices but no faces -> treat as points
        pts = np.asarray(mesh.vertices, dtype=np.float64) if mesh.vertices is not None else None
        mesh = None
    if pts is None:
        raise ValueError(f"Cannot load points or mesh from: {path}")
    return Geo(points=pts, mesh=None)

# -------------------------------
# Sampling utilities
# -------------------------------

def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    if voxel is None or voxel <= 0:
        return points
    keys = np.floor(points / voxel).astype(np.int64)
    _, idx = np.unique(keys, axis=0, return_index=True)
    return points[np.sort(idx)]

def farthest_point_sampling(points: np.ndarray, M: int, seed: int = 0) -> np.ndarray:
    N = len(points)
    if M is None or M <= 0 or N <= M:
        return points
    rng = np.random.default_rng(seed)
    start = rng.integers(0, N)
    sel = [int(start)]
    d = np.full(N, np.inf, dtype=np.float64)
    for _ in range(M - 1):
        p = points[sel[-1]]
        d = np.minimum(d, np.linalg.norm(points - p, axis=1))
        sel.append(int(d.argmax()))
    return points[sel]

def uniformize_points(points: np.ndarray, target_n: int, voxel: Optional[float], seed: int = 0) -> np.ndarray:
    q = voxel_downsample(points, voxel) if voxel else points
    if target_n is not None and target_n > 0 and len(q) > target_n:
        q = farthest_point_sampling(q, target_n, seed=seed)
    return q

def sample_mesh_uniform(mesh: trimesh.Trimesh, n: int, seed: int = 0) -> np.ndarray:
    if n is None or n <= 0:
        # fallback: use vertices
        return np.asarray(mesh.vertices, dtype=np.float64)
    rng = np.random.default_rng(seed)
    pts, _ = trimesh.sample.sample_surface_even(mesh, n, radius=None, sample_color=False, random_state=rng)
    return pts.astype(np.float64, copy=False)

# -------------------------------
# Metrics
# -------------------------------

def _tree_dists(a: np.ndarray, b: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return dists *from a to nearest b* **and** *from b to nearest a*."""
    tb, ta = cKDTree(b), cKDTree(a)
    d_ab = ta.query(b)[0]  # each b to nearest a
    d_ba = tb.query(a)[0]  # each a to nearest b
    return d_ab, d_ba

def compute_asd(pc_ref: np.ndarray, pc_eval: np.ndarray) -> Dict[str, float]:
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    return {
        "max_ref_to_eval": float(d_ab.max()),
        "mean_ref_to_eval": float(d_ab.mean()),
        "max_eval_to_ref": float(d_ba.max()),
        "mean_eval_to_ref": float(d_ba.mean()),
        "asd": float((d_ab.mean() + d_ba.mean()) / 2.0),
    }

def compute_chamfer(pc_ref: np.ndarray, pc_eval: np.ndarray) -> float:
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    return float((d_ab ** 2).mean() + (d_ba ** 2).mean())

def compute_hd(pc_ref: np.ndarray, pc_eval: np.ndarray, pct: float = 100.0) -> float:
    d_ab, d_ba = _tree_dists(pc_ref, pc_eval)
    if pct >= 100.0:
        return float(max(d_ab.max(), d_ba.max()))
    return float(max(np.percentile(d_ab, pct), np.percentile(d_ba, pct)))

def _inv_density_weights(pc: np.ndarray, k: int = 8) -> np.ndarray:
    dists, _ = cKDTree(pc).query(pc, k=k+1)
    r = dists[:, -1] + 1e-12
    w = 1.0 / r
    w /= w.sum()
    return w

def chamfer_weighted(a: np.ndarray, b: np.ndarray, k: int = 8) -> float:
    wa = _inv_density_weights(a, k)
    wb = _inv_density_weights(b, k)
    tb, ta = cKDTree(b), cKDTree(a)
    da = tb.query(a)[0]  # a→b
    db = ta.query(b)[0]  # b→a
    return float((wa * (da**2)).sum() + (wb * (db**2)).sum())

def surface_dice_metrics(pc_pred: np.ndarray, pc_ref: np.ndarray, tau: float) -> Dict[str, float]:
    t_pred, t_ref = cKDTree(pc_pred), cKDTree(pc_ref)
    d_ref2pred = t_pred.query(pc_ref)[0]
    d_pred2ref = t_ref.query(pc_pred)[0]
    acc = (d_pred2ref <= tau).mean()
    cov = (d_ref2pred <= tau).mean()
    f1  = 2 * acc * cov / (acc + cov + 1e-12)
    return {"acc": float(acc), "cov": float(cov), "f1": float(f1)}

def point_to_mesh_dist(pts: np.ndarray, mesh: trimesh.Trimesh) -> np.ndarray:
    pq = trimesh.proximity.ProximityQuery(mesh)
    try:
        d = pq.signed_distance(pts)  # may be negative inside; we care magnitude
        d = np.abs(d)
    except Exception:
        d = pq.distance(pts)
    return np.asarray(d, dtype=np.float64)

# -------------------------------
# Alignment (optional ICP)
# -------------------------------

def icp_align(source_pts: np.ndarray, target_pts: np.ndarray, max_corr: float, max_iters: int = 50) -> np.ndarray:
    """Rigid ICP (point-to-point). Returns transformed source points."""
    src = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(source_pts))
    tgt = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(target_pts))
    init = np.eye(4)
    reg = o3d.pipelines.registration.registration_icp(
        src, tgt, max_corr,
        init,
        o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=max_iters),
    )
    T = reg.transformation
    src_np = np.asarray(src.points)
    src_h = np.hstack([src_np, np.ones((len(src_np), 1))])
    out = (src_h @ T.T)[:, :3]
    return out

# -------------------------------
# Evaluation pipeline
# -------------------------------

@dataclass
class EvalConfig:
    voxel: Optional[float] = 0.5        # physical unit
    target_n: Optional[int] = 80000
    seed: int = 0
    taus: Tuple[float, ...] = (0.5, 1.0, 2.0)
    do_icp: bool = False                # align A/B -> C before metrics
    add_point2mesh_ref: bool = True     # if A/B mesh exists: report C→mesh one-way stats

def prepare_points(g: Geo, cfg: EvalConfig, prefer_mesh_sample: bool) -> np.ndarray:
    """Turn any Geo into a point set with unified sampling."""
    if g.mesh is not None and prefer_mesh_sample:
        pts = sample_mesh_uniform(g.mesh, cfg.target_n or 100000, seed=cfg.seed)
    else:
        assert g.points is not None, "No points available"
        pts = g.points
    return uniformize_points(pts, cfg.target_n, cfg.voxel, seed=cfg.seed)

def eval_pair(name_pred: str, gp: Geo, name_ref: str, gr: Geo, cfg: EvalConfig) -> Dict[str, float]:
    # Prefer mesh surface sampling for predicted (reduce vertex-layout bias)
    pred_pts = prepare_points(gp, cfg, prefer_mesh_sample=True)
    ref_pts  = prepare_points(gr, cfg, prefer_mesh_sample=True)

    # Optional ICP alignment (pred -> ref)
    if cfg.do_icp:
        max_corr = (cfg.voxel or 1.0) * 2.0
        pred_pts = icp_align(pred_pts, ref_pts, max_corr=max_corr, max_iters=50)

    # Core symmetric point metrics
    asd = compute_asd(ref_pts, pred_pts)
    cd = compute_chamfer(ref_pts, pred_pts)
    cd_w = chamfer_weighted(ref_pts, pred_pts, k=8)
    hd = compute_hd(ref_pts, pred_pts, 100.0)
    hd95 = compute_hd(ref_pts, pred_pts, 95.0)

    out = {
        "pair": f"{name_pred} vs {name_ref}",
        "asd": asd["asd"],
        "mean_ref_to_eval": asd["mean_ref_to_eval"],
        "mean_eval_to_ref": asd["mean_eval_to_ref"],
        "max_ref_to_eval": asd["max_ref_to_eval"],
        "max_eval_to_ref": asd["max_eval_to_ref"],
        "cd": cd,
        "cd_weighted": cd_w,
        "hd": hd,
        "hd95": hd95,
    }

    # Surface Dice at thresholds
    for t in cfg.taus:
        s = surface_dice_metrics(pred_pts, ref_pts, tau=t)
        out[f"sdice@{t}_acc"] = s["acc"]
        out[f"sdice@{t}_cov"] = s["cov"]
        out[f"sdice@{t}_f1"]  = s["f1"]

    # Optional one-way point->mesh distances: C -> mesh(pred)
    if cfg.add_point2mesh_ref and gp.mesh is not None:
        d = point_to_mesh_dist(ref_pts, gp.mesh)
        out["C_to_mesh_pred_mean"] = float(d.mean())
        out["C_to_mesh_pred_max"]  = float(d.max())
        out["C_to_mesh_pred_p95"]  = float(np.percentile(d, 95.0))

    return out

def pretty_print(res: Dict[str, float]) -> None:
    keys = [
        "pair", "asd",
        "mean_ref_to_eval", "mean_eval_to_ref",
        "max_ref_to_eval", "max_eval_to_ref",
        "cd", "cd_weighted", "hd", "hd95"
    ]
    print("\n=== Result:", res["pair"], "===")
    for k in keys[1:]:
        v = res[k]
        print(f"{k:>22s}: {v:.6f}" if isinstance(v, float) else f"{k:>22s}: {v}")
    # print SDice
    sd_keys = sorted([k for k in res.keys() if k.startswith("sdice@")])
    for k in sd_keys:
        print(f"{k:>22s}: {res[k]:.6f}")
    # optional mesh stats
    for k in ["C_to_mesh_pred_mean", "C_to_mesh_pred_max", "C_to_mesh_pred_p95"]:
        if k in res:
            print(f"{k:>22s}: {res[k]:.6f}")

def run_eval(pathA: Path, pathB: Path, pathC: Path, cfg: EvalConfig):
    gA = load_geometry(pathA)
    gB = load_geometry(pathB)
    gC = load_geometry(pathC)

    resA = eval_pair("A", gA, "C", gC, cfg)
    resB = eval_pair("B", gB, "C", gC, cfg)

    pretty_print(resA)
    pretty_print(resB)

    # 简单对比提示
    better = "A" if resA["cd_weighted"] < resB["cd_weighted"] else "B"
    print(f"\n[Hint] Weighted Chamfer 更小者：{better}")


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate A/B vs C on PLY (mesh or point cloud).")
    p.add_argument("--A", required=True, type=Path, help="Path to A.ply")
    p.add_argument("--B", required=True, type=Path, help="Path to B.ply")
    p.add_argument("--C", required=True, type=Path, help="Path to C.ply (target/reference)")
    p.add_argument("--voxel", type=float, default=0.5, help="Voxel size for downsample (same unit as data). 0/neg to disable.")
    p.add_argument("--target_n", type=int, default=80000, help="Target number of points after uniformization.")
    p.add_argument("--seed", type=int, default=0, help="Random seed for FPS etc.")
    p.add_argument("--taus", type=float, nargs="+", default=[0.5, 1.0, 2.0], help="Surface Dice thresholds.")
    p.add_argument("--icp", action="store_true", help="Align A/B to C via ICP before metrics.")
    p.add_argument("--no_p2m", action="store_true", help="Disable C->mesh(pred) one-way distances.")
    args = p.parse_args()
    return args

def main():
    args = parse_args()
    cfg = EvalConfig(
        voxel=(args.voxel if args.voxel and args.voxel > 0 else None),
        target_n=(args.target_n if args.target_n and args.target_n > 0 else None),
        seed=args.seed,
        taus=tuple(args.taus),
        do_icp=bool(args.icp),
        add_point2mesh_ref=not args.no_p2m
    )
    run_eval(args.A, args.B, args.C, cfg)

if __name__ == "__main__":
    main()
