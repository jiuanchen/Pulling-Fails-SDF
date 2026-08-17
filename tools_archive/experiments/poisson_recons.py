#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time
import os

import numpy as np
import open3d as o3d

def estimate_voxel_size(pcd, nn_factor=0.5):
    dists = pcd.compute_nearest_neighbor_distance()
    med = np.median(dists)
    vs = float(med * nn_factor)
    print(f"[估计] 最近邻距离中位数={med:.6f}, 体素因子={nn_factor}, voxel_size={vs:.6f}")
    return vs

def reconstruct_poisson_mesh(input_ply, output_ply, nn_factor=0.5, depth=9):
    """
    使用泊松重建生成表面网格。
    """
    t0 = time.time()
    print(f"[开始] 读取点云：{input_ply}")
    pcd = o3d.io.read_point_cloud(input_ply)
    if pcd.is_empty():
        raise ValueError("输入点云为空，请检查文件。")

    print("[法线] 估计点云法线 …")
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=30))

    print(f"[重建] Poisson reconstruction (depth={depth}) …")
    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(pcd, depth=depth)
    
    # 裁剪网格，仅保留与原点云包围盒相交部分
    bbox = pcd.get_axis_aligned_bounding_box()
    mesh_crop = mesh.crop(bbox)

    # 输出路径与输入路径一致，只是加后缀

    out_path = os.path.expanduser(os.path.expandvars(output_ply))
    out_dir  = os.path.dirname(out_path) or "." 
    os.makedirs(out_dir, exist_ok=True)

    o3d.io.write_triangle_mesh(output_ply, mesh_crop)
    t1 = time.time()
    print(f"[完成] 输出网格：{output_ply}")
    print(f"[用时] {t1 - t0:.3f} 秒")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="基于 Open3D 的泊松点云重建脚本")
    parser.add_argument("--input_ply", default='./data/usvessel/usvessel3/slice2pointclouds/edge_recons.ply', help="输入点云 PLY 文件")
    parser.add_argument("--output_ply", default='./data/usvessel/usvessel3/out/poisson/poisson_edge.ply', help="输入点云 PLY 文件")
    parser.add_argument("--nn_factor", type=float, default=0.5, help="最近邻中位数体素因子（可用于其他用途）")
    parser.add_argument("--depth", type=int, default=12, help="泊松重建的深度，默认9（越大越精细）")

    args = parser.parse_args()
    reconstruct_poisson_mesh(
        args.input_ply,
        args.output_ply,
        nn_factor=args.nn_factor,
        depth=args.depth
    )
