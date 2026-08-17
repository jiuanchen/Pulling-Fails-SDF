import torch
import numpy as np
import open3d as o3d

import torch
import math
from math import ceil
from utils import *
import torch.utils.dlpack as tdl
import os

def _knn_dists(x, y=None, ks=1, chunk=8_192, squared=False):
    if isinstance(ks, int):
        ks = [ks]
    ks_sorted = sorted(set(ks))
    kmax = ks_sorted[-1]

    if y is None:
        y, self_ignore = x, True
    else:
        self_ignore = x.data_ptr() == y.data_ptr()

    device, dtype = x.device, x.dtype
    N = x.size(0)
    out = torch.empty(N, len(ks_sorted), device=device, dtype=dtype)

    for s in range(0, N, chunk):
        e = min(s + chunk, N)
        block = torch.cdist(x[s:e], y)                # 已是欧氏距离

        if self_ignore:
            rows = torch.arange(e - s, device=device)
            cols = torch.arange(s, e, device=device)  # 绝对索引
            block[rows, cols] = float('inf')

        topk = torch.topk(block, kmax, largest=False).values
        sel  = [topk[:, k - 1] for k in ks_sorted]
        chunk_out = torch.stack(sel, dim=1)           # (chunk, len(ks))

        if squared:                                   # 仅在需要平方距离时再平方
            chunk_out.pow_(2)

        out[s:e] = chunk_out

    if ks_sorted != list(ks):
        order = [ks_sorted.index(k) for k in ks]
        out = out[:, order]
    return out


def sample_points_on_bounding_box(pointCloud, K):

    min_vals, _ = pointCloud.min(dim=0)
    max_vals, _ = pointCloud.max(dim=0)

    faces = [
        (0, min_vals[0]), 
        (0, max_vals[0]), 
        (1, min_vals[1]), 
        (1, max_vals[1]), 
        (2, min_vals[2]), 
        (2, max_vals[2]), 
    ]

    new_points_list = []
    for fixed_coord, fixed_value in faces:
        free_coords = [i for i in range(3) if i != fixed_coord]

        rand_vals = torch.rand(K, 2, device=pointCloud.device)
        scaled_vals = []
        for i, coord in enumerate(free_coords):
            min_val = min_vals[coord]
            max_val = max_vals[coord]
            scaled = min_val + (max_val - min_val) * rand_vals[:, i]
            scaled_vals.append(scaled)

        points = torch.empty(K, 3, device=pointCloud.device)

        points[:, fixed_coord] = fixed_value 
        points[:, free_coords[0]] = scaled_vals[0] 
        points[:, free_coords[1]] = scaled_vals[1] 

        new_points_list.append(points)
    new_points = torch.cat(new_points_list, dim=0)
    final_tensor = torch.cat([pointCloud, new_points], dim=0)

    return final_tensor


    
                    
def tensor_to_o3d_pc(data, color=(0, 128, 255)):

    if isinstance(data, torch.Tensor):
        pts = data.detach().cpu().numpy()
    else:
        pts = np.asarray(data)
    if pts.shape[-1] != 3 and pts.shape[0] == 3:
        pts = pts.T           
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected point cloud shape (N, 3), got {pts.shape}.")
    pts = pts.astype(np.float32)

    
    if np.ndim(color) == 1:   
        col = np.asarray(color, dtype=float)
        if col.max() > 1.0: col = col / 255.0
        col = np.tile(col, (len(pts), 1))
    else: 
        if isinstance(color, torch.Tensor):
            col = color.detach().cpu().numpy()
        else:
            col = np.asarray(color, dtype=float)
        if col.shape != pts.shape:
            raise ValueError("Per-point colors must match the point-cloud shape.")
        if col.max() > 1.0: col = col / 255.0
    col = col.astype(np.float32)


    pc = o3d.geometry.PointCloud()
    pc.points  = o3d.utility.Vector3dVector(pts)
    # pc.colors  = o3d.utility.Vector3dVector(col)
    return pc




def sample_box_shell_points(
    pts,
    n,
    a = 1.0,
    tol = 1e-6,
    seed = None,
):
    """
    pts: [N,3] 点云（默认近似已经中心化/归一化在 [-a,a]）
    n:   需要采样的外壳点数量
    返回: shell_pts [n,3]  (只返回外壳点，不拼接)
    """
    pts = np.asarray(pts, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"pts must be [N,3], got {pts.shape}")
    if n <= 0:
        return np.empty((0, 3), dtype=np.float64)

    rng = np.random.default_rng(seed)

    inner_min = pts.min(axis=0)
    inner_max = pts.max(axis=0)

    # 最大等厚 t：保证 outer_min >= -a 且 outer_max <= a
    t_max = np.min(np.hstack([a - inner_max, inner_min + a]))
    t = max(float(t_max), 0.0)

    outer_min = inner_min - t
    outer_max = inner_max + t
    outer_min = np.maximum(outer_min, -a)
    outer_max = np.minimum(outer_max,  a)

    # 若壳体体积 > 0：用“采 outer box 再剔除 inner box”的方式得到壳体内均匀点
    if t > tol:
        shell = []
        need = n

        # 估计接受率，减少 while 次数（不精确也没关系）
        inner_size = np.maximum(inner_max - inner_min, 0.0)
        outer_size = np.maximum(outer_max - outer_min, 0.0)
        vol_inner = float(np.prod(inner_size))
        vol_outer = float(np.prod(outer_size))
        acc = 1.0 - (vol_inner / vol_outer) if vol_outer > 0 else 0.0
        acc = max(acc, 1e-3)

        while need > 0:
            m = int(np.ceil(need / acc)) + 256  # 多采一点
            samp = rng.uniform(outer_min, outer_max, size=(m, 3))

            inside = (
                (samp[:, 0] >= inner_min[0]) & (samp[:, 0] <= inner_max[0]) &
                (samp[:, 1] >= inner_min[1]) & (samp[:, 1] <= inner_max[1]) &
                (samp[:, 2] >= inner_min[2]) & (samp[:, 2] <= inner_max[2])
            )
            out = samp[~inside]
            if out.shape[0] == 0:
                continue
            take = out[:need]
            shell.append(take)
            need -= take.shape[0]

        return np.vstack(shell)

    # 若 t==0：已经“顶到 ±a”，就在对应的 ±a 面上采样
    # 找哪些面真的贴边了；如果都没贴边（误差），就选最接近贴边的那一面
    faces = []
    for axis in range(3):
        if abs(inner_min[axis] + a) <= 10 * tol:
            faces.append((axis, -a))
        if abs(inner_max[axis] - a) <= 10 * tol:
            faces.append((axis, +a))

    if len(faces) == 0:
        # 选最接近 ±a 的那一面
        candidates = [
            (0, inner_min[0], -a), (0, inner_max[0], +a),
            (1, inner_min[1], -a), (1, inner_max[1], +a),
            (2, inner_min[2], -a), (2, inner_max[2], +a),
        ]
        axis, _, val = min(candidates, key=lambda x: abs(x[1] - x[2]))
        faces = [(axis, val)]

    # 在面上采样：固定一个坐标=±a，其余两维在 outer 的范围里均匀（此时 outer==inner）
    shell = rng.uniform(outer_min, outer_max, size=(n, 3))
    pick = rng.integers(0, len(faces), size=n)
    for i, (ax, val) in enumerate(faces):
        shell[pick == i, ax] = val

    return shell




class DatasetSDF:
    def __init__(self, pointCloud, device, use_negative=False, use_edge = False, inputpath = None):
        super(DatasetSDF, self).__init__()
        self.device = device
        torch.cuda.set_device(device)

        dis_est = estimate_spacing(pointCloud, percentile=50)
        self.dis_est = dis_est
        pos_restrict = None
        
        
        if(use_edge == False):
            # k = 8
            k = 16
            vec_sum, mags = compute_vector_sum(pointCloud, k = k) 

            # longspine levels=(5, 200, 1)                            
            
            cal_edgs, self.out_pts = sample_outside_points_fast(pointCloud, vec_sum, mags, dis=dis_est, levels=(2, 200, 1), mag_thresh= dis_est * k / 2, nn_mul= 1.2 )                        
            
            cal_edgs_ptsply = tensor_to_o3d_pc(cal_edgs, (155, 128, 0))
            cal_edge_path = os.path.join(inputpath, 'slice2pointclouds', 'cal_edgs.ply')
            o3d.io.write_point_cloud(cal_edge_path, cal_edgs_ptsply, write_ascii=False)

            # self.out_pts = two_stage_fps(self.out_pts, 30000)
            self.out_pts = voxel_quota_downsample_fast(self.out_pts, 30000)

            shell = sample_box_shell_points(pointCloud, n=5000)
            self.out_pts = np.vstack([self.out_pts, shell])  

            
            out_ptsply = tensor_to_o3d_pc(self.out_pts, (155, 128, 0))
            o3d.io.write_point_cloud("out_ptsply.ply", out_ptsply, write_ascii=False)

            self.out_pts = torch.from_numpy(self.out_pts).float().to(self.device)
            # cal_edgs = FPS_sampling(cal_edgs, 30000)
            # cal_edgs = torch.from_numpy(cal_edgs).float().to(self.device)
        
        
        # pointCloud1 = voxel_quota_downsample_fast(pointCloud, 100000)
        # pointCloud1ply = tensor_to_o3d_pc(pointCloud1, (0, 128, 0))
        # o3d.io.write_point_cloud("pointCloud1ply.ply", pointCloud1ply, write_ascii=False)

        pointCloud = voxel_quota_downsample_fast(pointCloud, 30000)
        pointCloud = torch.from_numpy(pointCloud).float().to(self.device)
        
        pointCloud1ply = tensor_to_o3d_pc(pointCloud, (0, 128, 0))
        o3d.io.write_point_cloud("pointCloud1ply.ply", pointCloud1ply, write_ascii=False)        


        # 转移到tensor上

        querysnear_list = []
        querys_list = []
        labels_list = []

        if (use_edge or use_negative == False):
            query_data, _ = self.Restrict_Sample(
                SourcePointCloud=pointCloud,
                RestrictPointCloud=None,
                chunk=8192,
                query_per_point=20,
                sampleKthDis=50,
                max_scale=5,
                keep_ratio1=1,
                keep_ratio2=1,
                sample_mode=True,
                querymode='gaussian'
            )
            query_result = self.query_near_create(pointCloud=query_data, find_near_reference=pointCloud)
            querys_near = query_result["sample_near"].to(self.device)
            querys = query_result["query_points"].to(self.device)
            label_neg = torch.ones(len(querys), device=self.device, dtype=torch.float32)
            querysnear_list.append(querys_near)
            querys_list.append(querys)
            labels_list.append(label_neg)

            # 构建网格查寻点
            grid_points = self.build_grid_points(grid_samp = 30000)
            query_data, grid_points = self.Restrict_Sample(SourcePointCloud = grid_points, RestrictPointCloud = None, 
                                            chunk = 8_192, query_per_point = 2, sampleKthDis = 2, max_scale = 5,
                                            sample_mode = False, querymode = 'gaussian')
            query_result = self.query_near_create(pointCloud = grid_points, find_near_reference = pointCloud)

            querys_near = query_result["sample_near"].to(self.device)
            querys = query_result["query_points"].to(self.device)
            label_grid = torch.zeros(len(querys), device=self.device, dtype=torch.float32)
            querysnear_list.append(querys_near)
            querys_list.append(querys)
            labels_list.append(label_grid)
        
        # 生成负点，然后加噪
        elif not use_edge:

            


            query_data, self.out_pts = self.Restrict_Sample(
                SourcePointCloud = self.out_pts,
                RestrictPointCloud=pointCloud,
                chunk=8192,
                query_per_point=10,
                sampleKthDis=20,
                max_scale=5,
                keep_ratio1=0.6,
                keep_ratio2=1,
                sample_mode=True,
                querymode='ball'
            )

            out_ptsply = tensor_to_o3d_pc(self.out_pts, (155, 128, 0))
            o3d.io.write_point_cloud("out_ptsply3.ply", out_ptsply, write_ascii=False)

            query_result = self.query_near_create(pointCloud=query_data, find_near_reference=pointCloud)
            querys_near = query_result["sample_near"].to(self.device)
            querys_near_unique = query_result["sample_near_unique"].to(self.device)


            querys = query_result["query_points"].to(self.device)
            label_neg = torch.ones(len(querys), device=self.device, dtype=torch.float32)
            querysnear_list.append(querys_near)
            querys_list.append(querys)
            labels_list.append(label_neg)


            # 原始点云加噪1
            # point_reference = torch.cat([querys_near_unique, cal_edgs], dim=0)
            query_data, _ = self.Restrict_Sample(
                SourcePointCloud = pointCloud,
                RestrictPointCloud=None,
                chunk=8192,
                query_per_point=20,
                sampleKthDis=20,
                max_scale=5,
                sample_mode=True,
                querymode='ball'
            )
            

            querys_near_unique_ptsply = tensor_to_o3d_pc(querys_near_unique, (155, 128, 0))
            querys_near_unique_path = os.path.join(inputpath, 'slice2pointclouds', 'querys_near_unique.ply')
            o3d.io.write_point_cloud(querys_near_unique_path, querys_near_unique_ptsply, write_ascii=False)

            query_result = self.query_near_create(pointCloud=query_data, find_near_reference = querys_near_unique)
            querys_near = query_result["sample_near"].to(self.device)
            querys = query_result["query_points"].to(self.device)
            label_pos = torch.ones(len(querys), device=self.device, dtype=torch.float32) * (-1)
            querysnear_list.append(querys_near)
            querys_list.append(querys)
            labels_list.append(label_pos)


            # 原始点云加噪2
            query_data, _ = self.Restrict_Sample(
                SourcePointCloud=pointCloud,
                RestrictPointCloud=None,
                chunk=8192,
                query_per_point=10,
                sampleKthDis=1,
                max_scale=5,
                sample_mode=True,
                querymode='ball'
            )

            out_pts_with_bbox = sample_points_on_bounding_box(self.out_pts, 2000)
            query_result = self.query_near_create(pointCloud = query_data, find_near_reference = out_pts_with_bbox)
            querys_near = query_result["sample_near"].to(self.device)
            querys = query_result["query_points"].to(self.device)
            label_pos = torch.ones(len(querys), device=self.device, dtype=torch.float32) * (-1)
            querysnear_list.append(querys_near)
            querys_list.append(querys)
            labels_list.append(label_pos)
        

            # 构建网格查寻点
            grid_points = self.build_grid_points(grid_samp = 30000)
            # RestrictPointCloud = torch.vstack([pointCloud, self.out_pts])  
            query_data, grid_points = self.Restrict_Sample(SourcePointCloud = grid_points, RestrictPointCloud = None, 
                                            chunk = 8_192, query_per_point = 5, sampleKthDis = 1, max_scale = 5,
                                            sample_mode = False, querymode = 'gaussian')
            query_result = self.query_near_create(pointCloud = grid_points, find_near_reference = querys_near_unique)

            querys_near = query_result["sample_near"].to(self.device)
            querys = query_result["query_points"].to(self.device)
            label_grid = torch.zeros(len(querys), device=self.device, dtype=torch.float32)
            querysnear_list.append(querys_near)
            querys_list.append(querys)
            labels_list.append(label_grid)


        self.querysnear = torch.cat(querysnear_list, dim=0)
        self.querys = torch.cat(querys_list, dim=0)
        self.label = torch.cat(labels_list, dim=0)


        self.querys_num = self.querys.shape[0]-1
        self.object_bbox_min,_  = torch.min(self.querysnear,dim = 0)
        self.object_bbox_min =  self.object_bbox_min - 0.05
        self.object_bbox_max,_  = torch.max(self.querysnear,dim = 0)
        self.object_bbox_max = self.object_bbox_max + 0.05



    def train_data(self, batch_size):
        index_coarse = np.random.choice(10, 1)
        pool_size = max(1, self.querys_num // 10)
        index_fine = np.random.choice(
            pool_size,
            batch_size,
            replace=pool_size < batch_size,
        )
        index = index_fine * 10 + index_coarse
        querysnear = self.querysnear[index]
        querys = self.querys[index]
        label = self.label [index]  
        return querysnear, querys, label
    

    def build_grid_points(self,  grid_samp = 30_000):
        

        def gen_grid(start, end, num):
            x = np.linspace(start, end, num)
            y = np.linspace(start, end, num)
            z = np.linspace(start, end, num)
            g = np.meshgrid(x, y, z, indexing="xy")
            return np.vstack([a.ravel() for a in g]).T

        dot5  = gen_grid(-0.5, 0.5, 70)
        dot10 = gen_grid(-1.0, 1.0, 50) 
        grid  = np.concatenate((dot5, dot10), axis=0)

        grid = torch.from_numpy(grid).to(self.device).float()
        idx  = torch.randperm(grid.shape[0], device=self.device)[:grid_samp]
        grid_f = grid[idx] 

        return grid_f


    def query_near_create(self, pointCloud, find_near_reference):

        nearest_idx = self.search_nearest_point_open3d(pointCloud, find_near_reference)
        sample_near = find_near_reference[nearest_idx]
        
        unique_indices = np.unique(nearest_idx, return_index=True)[1]
        sample_near_unique = sample_near[unique_indices]

        return {
            "pointcloud":  pointCloud,
            "query_points": pointCloud,
            "sample_near":  sample_near,
            "sample_near_unique": sample_near_unique,
        }        



    def Restrict_Sample(self, SourcePointCloud, RestrictPointCloud = None, 
                        chunk = 8192, query_per_point = 20, sampleKthDis = 2, keep_ratio1 = 1, keep_ratio2 = 0, max_scale = 5,
                        sample_mode = True, querymode = 'ball'):

        if SourcePointCloud.ndim != 2 or SourcePointCloud.shape[1] != 3:
            raise ValueError("SourcePointCloud should be (M,3)")
        
        device, dtype = SourcePointCloud.device, SourcePointCloud.dtype
        PointCloudsize_orig = SourcePointCloud.size(0)

        if RestrictPointCloud is not None:
            if isinstance(RestrictPointCloud, np.ndarray):
                RestrictPointCloud = torch.from_numpy(RestrictPointCloud)
            RestrictPointCloud = RestrictPointCloud.to(device = device, dtype = dtype)
            SourceRestrictDis = _knn_dists(SourcePointCloud, RestrictPointCloud, ks = 1, chunk=chunk)[:, 0:1]

            if keep_ratio1 < 1:
                thresh = torch.quantile(SourceRestrictDis.squeeze(1), keep_ratio1)
                keep1_idx = SourceRestrictDis.squeeze(1) <= thresh
                SourcePointCloud, SourceRestrictDis = SourcePointCloud[keep1_idx], SourceRestrictDis[keep1_idx]

            ks_needed = sorted(set([1, sampleKthDis]))
            SourceDis_full = _knn_dists(SourcePointCloud, SourcePointCloud, ks=ks_needed, chunk=chunk)
            SourceDis1 = SourceDis_full[:, ks_needed.index(1)].unsqueeze(1)
            
            
            keep_idx2 = (SourceDis1.squeeze(1) * keep_ratio2) <= SourceRestrictDis.squeeze(1)
            
            SourceDisK = SourceDis_full[:, ks_needed.index(sampleKthDis)].unsqueeze(1)
            SourcePointCloud = SourcePointCloud[keep_idx2]
            SourceDisK = SourceDisK[keep_idx2]
            SourceRestrictDis = SourceRestrictDis[keep_idx2]
            

            if SourcePointCloud.numel() == 0:
                return SourcePointCloud.new_empty((0, 3)), None
        
        if(sample_mode == False):
            return None, SourcePointCloud
        elif(RestrictPointCloud is None and sample_mode):
            sample_r = _knn_dists(SourcePointCloud, ks=sampleKthDis, chunk=chunk) 
        elif(RestrictPointCloud is not None and sample_mode):
            sample_r = torch.minimum(SourceDisK, SourceRestrictDis) 


        PointCloudsize_final = SourcePointCloud.size(0)
        scale = PointCloudsize_orig / PointCloudsize_final 
        query_per_point = int(math.ceil(query_per_point * scale))

        query_points = self.sample_query(query_per_point, SourcePointCloud, sample_r, querymode = querymode)
        return query_points, SourcePointCloud
           
        

    def sample_query(self, query_per_point, pointCloud, sample_r, querymode = 'ball'):

        if pointCloud.ndim != 2 or pointCloud.shape[1] != 3:
            raise ValueError("pointCloud should be [N, 3] tensor")
        if sample_r.ndim != 2 or sample_r.shape[1] != 1:
            raise ValueError("sample_r should be [N, 1] tensor")
        if pointCloud.size(0) != sample_r.size(0):
            raise ValueError("pointCloud share different N with sample_r")

        N = pointCloud.size(0)
        device, dtype = pointCloud.device, pointCloud.dtype
        sample_r = sample_r.to(device=device, dtype=dtype).unsqueeze(-1)

        if querymode == "ball":
            # 随机方向（单位球面均匀）
            dir_vec = torch.randn(N, query_per_point, 3, device=device, dtype=dtype)
            dir_vec = dir_vec / dir_vec.norm(dim=-1, keepdim=True).clamp_min(1e-12)

            # 半径 r = U(0,1)^(1/3) · R_i
            radii = torch.rand(N, query_per_point, 1, device=device, dtype=dtype).pow(1.0/3)
            radii = radii * sample_r
            noise = dir_vec * radii

        elif querymode == "gaussian":
            noise = torch.randn(N, query_per_point, 3, device=device, dtype=dtype) * sample_r.view(N, 1, 1)
        else:
            raise ValueError("querymode support mode 'ball' 0r 'gaussian'")

        query_points = (pointCloud[:, None, :] + noise).reshape(-1, 3)

        return query_points



    def search_nearest_point(self,point_batch, point_gt):
        num_point_batch, num_point_gt = point_batch.shape[0], point_gt.shape[0]
        point_batch = point_batch.unsqueeze(1).repeat(1, num_point_gt, 1)
        point_gt = point_gt.unsqueeze(0).repeat(num_point_batch, 1, 1)

        distances = torch.sqrt(torch.sum((point_batch-point_gt) ** 2, axis=-1) + 1e-12) 
        dis_idx = torch.argmin(distances, axis=1).detach().cpu().numpy()

        return dis_idx
    

    def search_nearest_point_open3d(self, query_points, find_near_reference):
        query_points = query_points.cpu().numpy()
        find_near_reference = find_near_reference.cpu().numpy()

        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(find_near_reference)

        kdtree = o3d.geometry.KDTreeFlann(pcd)
        dis_idx = np.zeros(query_points.shape[0], dtype=np.int64)
        for i, q in enumerate(query_points):
            [_, idx, _] = kdtree.search_knn_vector_3d(q, 1)
            dis_idx[i] = idx[0]

        return dis_idx
    