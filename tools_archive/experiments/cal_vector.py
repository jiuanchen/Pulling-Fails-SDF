import numpy as np
import open3d as o3d
from sklearn.neighbors import NearestNeighbors
from typing import Sequence, Tuple
import matplotlib.pyplot as plt
import os
import torch
from scipy.spatial import cKDTree
import time
from sklearn.neighbors import KDTree

def load_ply_points(ply_path):
    pcd = o3d.io.read_point_cloud(ply_path)
    return np.asarray(pcd.points, dtype=np.float32)

def estimate_spacing(points, percentile = 50):
    nn = NearestNeighbors(n_neighbors=2).fit(points)
    dists, _ = nn.kneighbors(points)
    nearest = dists[:, 1]
    return np.percentile(nearest, percentile)


def compute_vector_sum(points, k = 8):
    nn = NearestNeighbors(n_neighbors=k+1).fit(points)
    _, idx = nn.kneighbors(points)
    vector_cal = np.zeros_like(points, dtype=np.float32)
    for i in range(points.shape[0]):
        neigh_pts = points[idx[i, 1:]]
        vector_cal[i] = (neigh_pts - points[i]).sum(0)
    magnitudes = np.linalg.norm(vector_cal, axis=1)
    return vector_cal, magnitudes


def sample_outside_points_iterable(points, vector_cal, magnitudes, dis, levels=(5, 200, 5), mag_thresh=None):

    if not hasattr(levels, "__iter__"):
        raise TypeError("levels should be format: (start, end, interval)")

    if len(levels) == 3 and all(isinstance(x, (int, float)) for x in levels):
        start, end, interval = levels
        if interval == 0:
            raise ValueError("interval cannot be 0")
        levels = np.arange(start, end + interval * 0.5, interval) 
    else:
        levels = np.asarray(levels, dtype=float)

    if mag_thresh is None:
        mag_thresh = magnitudes.max() / 100.0
    elif isinstance(mag_thresh, str) and mag_thresh.endswith("p"):
        mag_thresh = np.percentile(magnitudes, float(mag_thresh[:-1]))

    mask = magnitudes > mag_thresh
    sel_points  = points[mask]
    sel_vectors = -vector_cal[mask]
    sel_vectors /= np.linalg.norm(sel_vectors, axis=1, keepdims=True) + 1e-9

    new_pts = [sel_points + sel_vectors * (step * dis) for step in levels]
    return sel_points, np.vstack(new_pts)

def sample_outside_points(points, vector_cal, magnitudes, dis, levels = (1, 3, 5, 7, 9), mag_thresh = None):
    if mag_thresh is None:
        mag_thresh = magnitudes.max() / 100.0
    elif isinstance(mag_thresh, str) and mag_thresh.endswith("p"):
        mag_thresh = np.percentile(magnitudes, float(mag_thresh[:-1]))

    mask = magnitudes > mag_thresh
    sel_points = points[mask]                                       
    sel_vectors = -vector_cal[mask]
    sel_vectors /= np.linalg.norm(sel_vectors, axis=1, keepdims=True) + 1e-9

    new_pts = []
    for step in levels:
        new_pts.append(sel_points + sel_vectors * (step * dis))
    return sel_points, np.vstack(new_pts)


def filter_new_points(new_pts, original, dis_ref, box_low = -1.0, box_high = 1.0):

    in_box = np.all((new_pts >= box_low) & (new_pts <= box_high), axis=1)
    nn = NearestNeighbors(n_neighbors=1).fit(original)
    dists, _ = nn.kneighbors(new_pts)
    far_enough = dists[:, 0] > 3.0 * dis_ref

    keep = in_box & far_enough
    return new_pts[keep]


def visualize_three_sets(original: np.ndarray,
                         probes: np.ndarray,
                         magnitudes: np.ndarray,
                         title: str = "Outside Sampling"):
    cmap_vals = (magnitudes - magnitudes.min()) / (np.ptp(magnitudes) + 1e-9)
    colors = plt.get_cmap('viridis')(cmap_vals)[:, :3]

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(original))
    pcd.colors = o3d.utility.Vector3dVector(colors)

    pcd_probe = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(probes))
    pcd_probe.paint_uniform_color([1, 0, 0])

    o3d.visualization.draw_geometries([pcd, pcd_probe],
                                      window_name=title,
                                      width=1000, height=800)



def FPS_sampling(point_cloud, down_sample):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point_cloud.reshape(-1,3))
    
    # down_sample_num1 = int(down_sample * 0.25)
    # down_sample_num2 = int(down_sample * 0.75)
    # if len(pcd.points) > down_sample:
    #     pcd_down_1 = pcd.farthest_point_down_sample(down_sample_num1)  # pcd: CloudPoint
    #     pcd_down_2 = pcd.farthest_point_down_sample(down_sample_num2)  # pcd: CloudPoint    else:
    #     pcdConcat = np.concatenate((np.asarray(pcd_down_1.points), np.asarray(pcd_down_2.points)), axis=0)

    if len(pcd.points) > down_sample:
        pcd_down = pcd.farthest_point_down_sample(down_sample)
        pcd_down_np = np.asarray(pcd_down.points)
    else:
        pcd_down_np = np.asarray(pcd.points)

    pcd_down = o3d.geometry.PointCloud()
    pcd_down.points = o3d.utility.Vector3dVector(pcd_down_np.reshape(-1,3))

    pcd_down = np.asarray(pcd_down.points)
    return pcd_down

def voxel_quota_downsample(points, target, voxel_len=0.05):
    # ① 体素编号
    voxel_idx = np.floor(points / voxel_len).astype(int)
    # ② 统计每格数量
    uniq, counts = np.unique(voxel_idx, axis=0, return_counts=True)
    # ③ 分配 quota
    quota = np.ceil(counts / len(points) * target).astype(int)
    # ④ 在每格内部随机/FPS 采 quota 个
    sampled = []
    for key, q in zip(uniq, quota):
        pts = points[(voxel_idx == key).all(axis=1)]
        if len(pts) <= q:
            sampled.append(pts)
        else:
            idx = np.random.choice(len(pts), q, replace=False)
            sampled.append(pts[idx])
    return np.vstack(sampled)[:target]  # 防止少数溢出




def voxel_quota_downsample_fast(points, target, voxel_len = 0.05, rng = None):

    rng = rng or np.random.default_rng()
    voxel_coord = np.floor(points / voxel_len).astype(np.int64)

    dtype = np.dtype([('x', np.int64), ('y', np.int64), ('z', np.int64)])
    voxel_key = voxel_coord.view(dtype).reshape(-1) 

    uniq, inv, cnts = np.unique(voxel_key, return_inverse=True, return_counts=True) 

    quota = np.ceil(cnts / points.shape[0] * target).astype(np.int64)

    with np.errstate(divide='ignore', invalid='ignore'):
        prob = quota / cnts
        prob = np.clip(prob, 0.0, 1.0) 
        prob[np.isnan(prob)] = 0.0 

    keep = rng.random(points.shape[0]) < prob[inv] 
    subsampled = points[keep]

    cur_n = subsampled.shape[0]
    if cur_n > target:
        idx = rng.choice(cur_n, target, replace=False)
        subsampled = subsampled[idx]
    elif cur_n < target:
        remain = points[~keep]
        take   = rng.choice(remain.shape[0], target - cur_n, replace=False)
        subsampled = np.vstack((subsampled, remain[take]))

    return subsampled




def density_aware_downsample(points: np.ndarray,
                             target: int,
                             fps_ratio: float = 0.5,
                             k: int = 16,
                             dens_power: float = 1.0,
                             random_state=None):

    rng = np.random.default_rng(random_state)
    N = points.shape[0]
    assert 0 < target <= N

    # ---------- 1. FPS (α%)
    n_fps = int(target * fps_ratio)
    pcd   = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    fps_idx = (np.asarray(
        pcd.farthest_point_down_sample(n_fps).points, dtype=np.float32))
    # Open3D 返回“点坐标”，需要把 idx 找出来
    tree = KDTree(points)
    _, idx_fps = tree.query(fps_idx, k=1)
    idx_fps = idx_fps.flatten()

    # ---------- 2. 剩余点集
    mask_rest = np.ones(N, dtype=bool)
    mask_rest[idx_fps] = False
    rest_pts  = points[mask_rest]
    rest_idx  = np.where(mask_rest)[0]

    # ---------- 3. 估计密度 (基于 kNN 半径)
    tree_rest = KDTree(rest_pts)
    dist, _   = tree_rest.query(rest_pts, k=k+1)        # 跳过自身
    sigma     = dist[:, 1:].mean(axis=1)                # 平均 kNN 距离
    density   = 1.0 / (sigma + 1e-9)**3                # 越密越大
    prob      = (density ** dens_power)
    prob     /= prob.sum()

    # ---------- 4. 随机按密度抽样 (β=1-α)
    n_rest    = target - n_fps
    idx_rest_sub = rng.choice(rest_idx, size=n_rest, replace=False, p=prob)

    # ---------- 5. 合并并返回
    idx_total = np.concatenate([idx_fps, idx_rest_sub])
    return points[idx_total]



def sample_outside_points_gpu(points, vectors, magnitudes,
                              dis, levels=(1,3,5,7,9),
                              box_low=-1.0, box_high=1.0,
                              mag_thresh="percent@90", nn_mul=1.0,
                              chunk=1_000, device="cuda"):
    T = torch
    P  = T.as_tensor(points,    device=device, dtype=T.float32)
    V0 = T.as_tensor(vectors,   device=device, dtype=T.float32)
    M  = T.as_tensor(magnitudes,device=device, dtype=T.float32)

    # ---- 强度阈值 ----
    if isinstance(mag_thresh, str) and mag_thresh.startswith("percent@"):
        p = float(mag_thresh.split("@")[1])
        thr = np.percentile(magnitudes, p)
    else:
        thr = float(mag_thresh)
    mask = M > thr

    Psel = P[mask]
    Vsel = -V0[mask]
    Vsel = T.nn.functional.normalize(Vsel, dim=1)

    # (M,L,3) 全量候选
    L = T.tensor(levels, device=device).view(1,-1,1)
    cand = Psel[:,None,:] + Vsel[:,None,:]*(L*dis)    # broadcasting
    cand = cand.reshape(-1,3)                         # (M*L,3)

    # ---- AABB ----
    in_box = ((cand >= box_low) & (cand <= box_high)).all(dim=1)

    # ---- 最近距离（分块）----
    far_mask = T.zeros(cand.size(0), dtype=T.bool, device=device)
    thresh2 = (nn_mul*dis)**2

    # 对 cand 做分块，避免一次性巨大矩阵
    for i in range(0, cand.size(0), chunk):
        c = cand[i:i+chunk]                           # (C,3)
        d2 = T.cdist(c, P, p=2)                      # (C,N)
        min2 = d2.min(dim=1).values**2
        far_mask[i:i+chunk] = min2 > thresh2

    valid = in_box & far_mask

    valid = valid.view(-1, len(levels))              # (M,L)
    first_idx = valid.float().argmax(dim=1)          # 第一次出现 True 的 idx
    has_valid = valid.any(dim=1)

    new_list = cand.view(-1,len(levels),3)[has_valid,T.where(has_valid, first_idx,0)]
    return Psel.cpu().numpy(), new_list.cpu().numpy()




def sample_outside_points_fast(points,
                               vectors, 
                               magnitudes, 
                               dis, levels=(1,3,5,7,9),
                               box_low=-1.0, box_high=1.0,
                               mag_thresh="percent@90", 
                               nn_mul=1.0):  
    if isinstance(mag_thresh, str) and mag_thresh.startswith("percent@"):
        p = float(mag_thresh.split("@")[1])
        thr = np.percentile(magnitudes, p)
    else:
        thr = float(mag_thresh)
    mask = magnitudes > thr

    sel_pts = points[mask] 
    sel_vec = -vectors[mask]  
    sel_vec /= np.linalg.norm(sel_vec, axis=1, keepdims=True) + 1e-9

    tree = cKDTree(points) 
    r2 = (nn_mul * dis) ** 2 

    new_accum = []

    for p, v in zip(sel_pts, sel_vec):
        for k in levels:
            q = p + v * (k * dis)      
            if (q < box_low).any() or (q > box_high).any():
                break
            if tree.query_ball_point(q, r=np.sqrt(r2)): 
                break
            new_accum.append(q)
    if new_accum:
        new_pts = np.vstack(new_accum).astype(np.float32)
    else:
        new_pts = np.empty((0, 3), dtype=np.float32)
    return sel_pts, new_pts



if __name__ == "__main__":
    ply_file = "./data/longspine/slice2pointclouds/full.ply"
    k = 8
    out_dir = "./sample_outside"                    
    os.makedirs(out_dir, exist_ok=True)             
    pts = load_ply_points(ply_file)

    # time_begin = time.time()
    # print("begin downsample")
    # pts = FPS_sampling(pts, 30000)
    # print("finish downsample")
    # time_end = time.time()
    # time_all = time_end - time_begin
    # print("downsample time:", time_all)
    

    vec_sum, mags = compute_vector_sum(pts, k=k)
    

    dis_est = estimate_spacing(pts, percentile=50)
    print(f"≈ 点间距 dis = {dis_est:.4f}")


    # 外点提取，
    time_begin = time.time()

    # sel_pts, new_pts_raw = sample_outside_points(
    #     pts, vec_sum, mags, dis=dis_est,
    #     levels=(1,2,3,4,5,6, 8, 10,15, 20, 40, 60, 80, 100), mag_thresh= dis_est * k / 2 )

    # new_pts = filter_new_points(new_pts_raw, pts, dis_ref=dis_est,
    #                             box_low=-1.0, box_high=1.0)
    

    sel_pts, new_pts = sample_outside_points_fast(
        pts, vec_sum, mags, dis=dis_est,
        levels=(1.2,3,4,5,6,8, 9, 10,12, 15, 20, 30, 40, 50, 60, 80, 100, 120), mag_thresh= dis_est * k / 2 )



    time_end = time.time()
    time_all = time_end - time_begin
    print("new pts:", time_all)
   

    time_begin = time.time()
    print("begin downsample")
    downsample_num = 30000
    # new_pts = voxel_quota_downsample(new_pts, 30000, len(new_pts)/30000 * dis_est)
    new_pts = voxel_quota_downsample_fast(new_pts, downsample_num, len(new_pts)/downsample_num * dis_est)
    # new_pts = FPS_sampling(new_pts, downsample_num)
    # new_pts = density_aware_downsample(new_pts, 30000)
    print("finish downsample")
    time_end = time.time()
    time_all = time_end - time_begin
    print("new pts, downsample time:", time_all)



    print(f"边缘源点数: {len(sel_pts)}")
    print(f"过滤后: {len(new_pts)}")

    # 保存 PLY
    pc_sel = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(sel_pts))
    pc_new = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(new_pts))
    o3d.io.write_point_cloud(os.path.join(out_dir, "sel_points.ply"), pc_sel)
    o3d.io.write_point_cloud(os.path.join(out_dir, "new_points_filtered.ply"), pc_new)
    print(f"已写入 {out_dir}/sel_points.ply 及 new_points_filtered.ply")

    # 可视化
    visualize_three_sets(pts, new_pts, mags,
                         title=f"k={k}, filtered probes")
