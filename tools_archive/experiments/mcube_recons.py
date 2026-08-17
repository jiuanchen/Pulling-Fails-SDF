#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import time

import numpy as np
import open3d as o3d
import mcubes
import os

def estimate_voxel_size(pcd, nn_factor=0.5):
    """
    基于最近邻距离中位数自动估计体素尺寸：
      - compute_nearest_neighbor_distance 返回每个点到其最近邻（不含自身）的距离列表
      - 取中位数再乘经验因子 nn_factor
    """
    dists = pcd.compute_nearest_neighbor_distance()
    med = np.median(dists)
    vs = float(med * nn_factor)
    print(f"[估计] 最近邻距离中位数={med:.6f}, 体素因子={nn_factor}, voxel_size={vs:.6f}")
    return vs

def pointcloud_to_voxel_grid(pcd, voxel_size, padding=1):
    """
    将点云转换为二值体素网格（occupancy grid）
    返回：volume ndarray, 网格原点 origin (3,), 体素大小 voxel_size
    """
    min_bound = pcd.get_min_bound() - voxel_size * padding
    max_bound = pcd.get_max_bound() + voxel_size * padding
    dims = np.ceil((max_bound - min_bound) / voxel_size).astype(int)

    volume = np.zeros(dims, dtype=np.float32)
    pts = np.asarray(pcd.points)
    idx = np.floor((pts - min_bound) / voxel_size).astype(int)
    idx = np.clip(idx, 0, dims - 1)
    volume[idx[:,0], idx[:,1], idx[:,2]] = 1.0

    return volume, min_bound

def reconstruct_mesh(input_ply, output_ply,
                     nn_factor=0.5,
                     threshold=0.5,
                     use_bbox_resolution=False,
                     bbox_resolution=256):
    """
    主流程：
      1. 读取点云
      2. 自动估计 voxel_size（或基于包围盒分辨率）
      3. 体素化 -> marching_cubes -> 坐标变换
      4. 写出 PLY 三角网格
      5. 打印运行时间
    """

    out_path = os.path.expanduser(os.path.expandvars(output_ply))
    out_dir  = os.path.dirname(out_path) or "." 
    os.makedirs(out_dir, exist_ok=True)

    t0 = time.time()
    print(f"[开始] 读取点云：{input_ply}")
    pcd = o3d.io.read_point_cloud(input_ply)
    if pcd.is_empty():
        raise ValueError("输入点云为空，请检查文件。")

    # 选择体素尺寸估计方式
    if use_bbox_resolution:
        bounds = np.asarray(pcd.get_max_bound() - pcd.get_min_bound())
        vs = float(bounds.max() / bbox_resolution)
        print(f"[估计] 包围盒最长边={bounds.max():.6f}, 目标分辨率={bbox_resolution}, voxel_size={vs:.6f}")
    else:
        vs = estimate_voxel_size(pcd, nn_factor)

    # 体素化
    volume, origin = pointcloud_to_voxel_grid(pcd, vs)

    # Marching Cubes 提取等值面
    print(f"[重建] marching_cubes (threshold={threshold}) …")
    verts, tris = mcubes.marching_cubes(volume, threshold)

    # 把体素网格坐标映射到世界坐标
    verts = verts * vs + origin

    # 构建并保存三角网格
    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(tris)
    mesh.compute_vertex_normals()
    o3d.io.write_triangle_mesh(output_ply, mesh)
    t1 = time.time()
    print(f"[完成] 输出网格：{output_ply}")
    print(f"[用时] {t1 - t0:.3f} 秒")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="基于 mcubes 和 Open3D 的点云表面重建脚本")
    parser.add_argument("--input_ply", default='./data/usvessel/usvessel3/slice2pointclouds/edge_recons.ply', help="输入点云 PLY 文件")
    parser.add_argument("--output_ply", default='./data/usvessel/usvessel3/out/marchingcube/mc_edge_20.ply', help="输入点云 PLY 文件")
    parser.add_argument("--nn_factor", type=float, default=20.0, help="最近邻中位数体素因子，默认 0.5 (auto voxel_size = median_dist * factor)")
    parser.add_argument(
        "--threshold", type=float, default=0.5,
        help="Marching Cubes 等值面阈值 (occupancy 二值场 通常取 0.5)")
    parser.add_argument(
        "--use_bbox_resolution", action="store_true",
        help="改用基于包围盒与固定分辨率估计 voxel_size")
    parser.add_argument(
        "--bbox_resolution", type=int, default=256,
        help="若启用 --use_bbox_resolution，最长边体素数量，默认 256")

    args = parser.parse_args()
    reconstruct_mesh(
        args.input_ply,
        args.output_ply,
        nn_factor=args.nn_factor,
        threshold=args.threshold,
        use_bbox_resolution=args.use_bbox_resolution,
        bbox_resolution=args.bbox_resolution
    )
