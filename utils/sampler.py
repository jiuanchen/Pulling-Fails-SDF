import numpy as np
import open3d as o3d
import torch

def _voxel_curvature_weights(points, target_M, voxel_factor=8, min_pts=8):

    pts = points.astype(np.float64)
    mn = pts.min(0)
    mx = pts.max(0)
    diag = np.linalg.norm(mx - mn) + 1e-12

    num_voxels_target = max(voxel_factor * target_M, 1)
    cube_root = int(max(round(num_voxels_target ** (1/3)), 1))
    voxel_size = diag / cube_root

    idx3 = np.floor((pts - mn) / max(voxel_size, 1e-12)).astype(np.int32)
    buckets = {}
    for i, key in enumerate(map(tuple, idx3)):
        if key not in buckets:
            buckets[key] = []
        buckets[key].append(i)

    weights = np.zeros(len(pts), dtype=np.float64)
    for key, inds in buckets.items():
        if len(inds) < min_pts:
            weights[inds] = 0.05
            continue
        X = pts[inds]
        Xc = X - X.mean(0, keepdims=True)
        C = (Xc.T @ Xc) / (len(inds) - 1 + 1e-12)
        evals = np.linalg.eigvalsh(C)  # 已排序：小->大
        curv = float(evals[0] / (evals.sum() + 1e-12))
        weights[inds] = curv

    if weights.max() > 0:
        weights = (weights - weights.min()) / (weights.max() - weights.min() + 1e-12)
    return weights.astype(np.float32)


def _weighted_fps_numpy(points, M, weights, gamma=1.5, init='maxw', seed=42):
    rng = np.random.default_rng(seed)
    N = points.shape[0]
    selected = np.empty(M, dtype=np.int64)
    taken = np.zeros(N, dtype=bool)

    if init == 'maxw':
        selected[0] = int(np.argmax(weights))
    else:
        selected[0] = int(rng.integers(0, N))
    taken[selected[0]] = True

    dists = np.full(N, np.inf, dtype=np.float64)
    last = selected[0]
    diff = points - points[last]
    d2 = np.einsum('ij,ij->i', diff, diff)
    dists = np.minimum(dists, d2)

    wpow = np.power(np.clip(weights, 1e-6, 1.0), gamma).astype(np.float64)

    for i in range(1, M):
        score = dists * wpow
        score[taken] = -1.0
        idx = int(np.argmax(score))
        selected[i] = idx
        taken[idx] = True

        diff = points - points[idx]
        d2 = np.einsum('ij,ij->i', diff, diff)
        dists = np.minimum(dists, d2)

    return selected


def _weighted_fps_torch(points, M, weights, gamma=1.5, device='cuda', seed=42):

    torch.manual_seed(seed)
    dev = torch.device(device if torch.cuda.is_available() else 'cpu')
    P = torch.as_tensor(points, dtype=torch.float32, device=dev)
    W = torch.as_tensor(weights, dtype=torch.float32, device=dev).clamp_(1e-6, 1.0).pow_(gamma)

    N = P.shape[0]
    selected = torch.empty(M, dtype=torch.long, device=dev)
    taken = torch.zeros(N, dtype=torch.bool, device=dev)

    if torch.isnan(W).any():
        W = torch.nan_to_num(W, nan=1e-6)
    idx0 = torch.argmax(W) 
    selected[0] = idx0
    taken[idx0] = True

    dists = torch.full((N,), float('inf'), device=dev)
    diff = P - P[idx0]
    d2 = (diff * diff).sum(dim=1)
    dists = torch.minimum(dists, d2)

    for i in range(1, M):
        score = dists * W
        score[taken] = -1e9
        idx = torch.argmax(score)
        selected[i] = idx
        taken[idx] = True

        diff = P - P[idx]
        d2 = (diff * diff).sum(dim=1)
        dists = torch.minimum(dists, d2)

    return selected.detach().cpu().numpy()


def feature_preserving_sampling(point_cloud, down_sample, pre_factor=10,
                                voxel_factor=8, gamma=1.5, keep_ratio=0.15,
                                use_torch=True, seed=42):

    pts = np.asarray(point_cloud, dtype=np.float32)
    N = pts.shape[0]
    if N <= down_sample:
        return pts.copy()

    if N > pre_factor * down_sample:
        rng = np.random.default_rng(seed)
        idx = rng.choice(N, pre_factor * down_sample, replace=False)
        subset = pts[idx]
        subset_map = idx
    else:
        subset = pts
        subset_map = np.arange(N)

    M = down_sample
    weights = _voxel_curvature_weights(subset, target_M=M, voxel_factor=voxel_factor)

    k_keep = int(max(round(keep_ratio * M), 0))
    if k_keep > 0:
        keep_idx = np.argpartition(-weights, k_keep - 1)[:k_keep]
        mask = np.ones(len(subset), dtype=bool)
        mask[keep_idx] = False
        rem_pts = subset[mask]
        rem_wts = weights[mask]
        M_rem = M - k_keep

        if M_rem > 0:
            try:
                sel_rem = _weighted_fps_torch(rem_pts, M_rem, rem_wts, gamma=gamma, seed=seed) if use_torch else \
                          _weighted_fps_numpy(rem_pts, M_rem, rem_wts, gamma=gamma, seed=seed)
            except Exception:
                sel_rem = _weighted_fps_numpy(rem_pts, M_rem, rem_wts, gamma=gamma, seed=seed)
            chosen = np.concatenate([keep_idx, np.nonzero(mask)[0][sel_rem]], axis=0)
        else:
            chosen = keep_idx
    else:
        try:
            sel = _weighted_fps_torch(subset, M, weights, gamma=gamma, seed=seed) if use_torch else \
                  _weighted_fps_numpy(subset, M, weights, gamma=gamma, seed=seed)
        except Exception:
            sel = _weighted_fps_numpy(subset, M, weights, gamma=gamma, seed=seed)
        chosen = sel

    return subset[chosen]



def FPS_sampling(point_cloud, down_sample, pre_factor = 30, seed = 42):
    N = point_cloud.shape[0]
    if N <= down_sample:
        return point_cloud.copy()

    if N > pre_factor * down_sample:
        if seed is not None:
            rng = np.random.default_rng(seed)
            idx = rng.choice(N, pre_factor * down_sample, replace=False)
        else:
            idx = np.random.choice(N, pre_factor * down_sample, replace=False)
        subset = point_cloud[idx]
    else:
        subset = point_cloud

    # FPS
    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(subset))
    pcd_down = pcd.farthest_point_down_sample(down_sample)
    return np.asarray(pcd_down.points)

    



# def two_stage_fps(points, n_samples, pre_ratio = 6.0, max_iters = 5,):
#     N = points.shape[0]
#     if N <= n_samples:
#         return points

#     target_pre_k = int(pre_ratio * n_samples)
#     target_pre_k = max(n_samples, min(target_pre_k, N))

#     pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
#     bbox = pcd.get_axis_aligned_bounding_box()
#     diag = np.linalg.norm(bbox.get_max_bound() - bbox.get_min_bound())
#     voxel_size = diag / (target_pre_k ** (1 / 3))

#     for _ in range(max_iters):
#         pts_pre = np.asarray(pcd.voxel_down_sample(voxel_size).points)
#         if pts_pre.shape[0] >= target_pre_k:
#             break
#         voxel_size *= 0.7
#     else:
#         extra = target_pre_k - pts_pre.shape[0]
#         idx_extra = np.random.choice( N, extra, replace=True 
#         )
#         pts_pre = np.concatenate([pts_pre, points[idx_extra]], axis=0)

#     upper = min(2 * target_pre_k, N)
#     if pts_pre.shape[0] > upper:
#         idx_rand = np.random.choice(pts_pre.shape[0], upper, replace=False)
#         pts_pre = pts_pre[idx_rand]

#     if pts_pre.shape[0] > n_samples:
#         pcd_stage2 = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(pts_pre))
#         pts_final = np.asarray(
#             pcd_stage2.farthest_point_down_sample(n_samples).points
#         )
#     else:
#         idx = np.random.choice(pts_pre.shape[0], n_samples, replace=True)
#         pts_final = pts_pre[idx]

#     return pts_final.astype(points.dtype)




def two_stage_fps(points, n_samples, pre_ratio=3.0):
    N = points.shape[0]
    if N <= n_samples:
        return points

    # 第一阶段：体素降采样
    target_pre_k = int(pre_ratio * n_samples)
    target_pre_k = max(n_samples, min(target_pre_k, N))

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    bbox = pcd.get_axis_aligned_bounding_box()
    diag = np.linalg.norm(bbox.get_max_bound() - bbox.get_min_bound())
    voxel_size = diag / (target_pre_k ** (1 / 3))  # 一次性估算
    pts_pre = np.asarray(pcd.voxel_down_sample(voxel_size).points)

    # 调整点数
    if pts_pre.shape[0] < target_pre_k:
        extra = target_pre_k - pts_pre.shape[0]
        idx_extra = np.random.choice(N, extra, replace=True)
        pts_pre = np.concatenate([pts_pre, points[idx_extra]], axis=0)
    elif pts_pre.shape[0] > 2 * target_pre_k:
        idx_rand = np.random.choice(pts_pre.shape[0], 2 * target_pre_k, replace=False)
        pts_pre = pts_pre[idx_rand]

    # 第二阶段：随机采样（替换 FPS）
    if pts_pre.shape[0] > n_samples:
        idx_rand = np.random.choice(pts_pre.shape[0], n_samples, replace=False)
        pts_final = pts_pre[idx_rand]
    else:
        pts_final = pts_pre

    return pts_final.astype(points.dtype)


def voxel_quota_downsample_fast(points, target, voxel_len = 0.05, rng = None):

    if(points.shape[0]< target):
        return points
    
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



def random_sampling(points, target_num):

    m = points.shape[0]
    if m <= target_num:
        return points
    rand_idx = np.random.choice(m, target_num, replace=False)
    return points[rand_idx]

def voxel_grid_sampling(points, target_num = None, voxel_size = None, max_iter = 3, tol_ratio=0.2):

    if(target_num is None):
        down_points = voxel_down(points, voxel_size)
        return down_points

    if(points.shape[0] < target_num):
        return points
    
    if(points.shape[0] > target_num * 50):
        points = random_sampling(points, target_num * 50)
    
    if(voxel_size is None) or (voxel_size <= 0):
        voxel_size = auto_estimate_voxel_size(points, target_num)

    # down_points = voxel_down(points, voxel_size)


    # num_downpoints = down_points.shape[0]
    # if(num_downpoints * 0.8 > target_num):
    #     ratio = num_downpoints / target_num
    #     voxel_size_new = voxel_size * (ratio ** (1/3))
    #     down_points_new = voxel_down(points, voxel_size_new)
        
    #     return down_points_new

    # elif (num_downpoints < target_num * 0.8):
    #     ratio = (target_num / num_downpoints)
    #     voxel_size_new = voxel_size / (ratio ** (1/3)) 
    #     down_points_new = voxel_down(points, voxel_size_new)

    #     # # 依然可能过多，再裁剪
    #     # n_down_new = down_points_new.shape[0]
    #     # if n_down_new > target_num:
    #     #     selected_idx = np.random.choice(n_down_new, target_num, replace=False)
    #     #     down_points_new = down_points_new[selected_idx]

    #     return down_points_new
    
    # else:

    voxel_size_cur = voxel_size
    down_points = None
    for _ in range(max_iter):
        down_points = voxel_down(points, voxel_size_cur)
        n_down = down_points.shape[0]

        ratio = n_down / target_num
        if abs(ratio - 1.0) <= tol_ratio:
            break
        
        if ratio > 1.0:     # 大了就要减少
            voxel_size_cur *= ratio ** (1/3)
        else:               # 少了就要增加
            voxel_size_cur /= (1/ratio) ** (1/3)

    return down_points



def farthest_point_sampling(points, target_num):

    m = points.shape[0]
    if m <= target_num:
        return points

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    fps_pcd = pcd.farthest_point_down_sample(num_samples=target_num)
    fps_points = np.asarray(fps_pcd.points)
    return fps_points

def curvature_based_sampling(points, target_num, nb_neighbors):

    m = points.shape[0]
    if m <= target_num:
        return points

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=nb_neighbors))

    dists = pcd.compute_nearest_neighbor_distance() 
    importance = np.array(dists)

    idx_sorted = np.argsort(-importance)
    selected_idx = idx_sorted[:target_num]
    return points[selected_idx]


def auto_estimate_voxel_size(points, target_num, zoom = 0.5):

    if(target_num is None):
        raise ValueError("target num can not be none")
    
    min_bound = np.min(points, axis=0)
    max_bound = np.max(points, axis=0)
    bbox = max_bound - min_bound
    d = np.linalg.norm(bbox)

    voxel_size_init = d / (target_num ** (1/3)) * zoom

    return voxel_size_init

def voxel_down(points, voxel_size):

    if(voxel_size is None):
        raise ValueError("target num and voxel sze can not all be none")

    pcd = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    down_pcd = pcd.voxel_down_sample(voxel_size=voxel_size)
    down_points = np.asarray(down_pcd.points)

    return down_points



if __name__ == "__main__":

    # np.random.seed(42)
    # m = 50000
    # points = np.random.rand(m, 3)  

    # target_num = 10000

    # sampler = Sampler(method="random")
    # sampled_random = sampler.sample(points, target_num)
    # print("Random Sampling ->", sampled_random.shape)

    # sampler = Sampler(method="voxel", voxel_size=0.01)
    # sampled_voxel = sampler.sample(points, target_num)
    # print("Voxel Grid Sampling ->", sampled_voxel.shape)

    # sampler = Sampler(method="fps")
    # sampled_fps = sampler.sample(points, target_num)
    # print("Farthest Point Sampling ->", sampled_fps.shape)

    # sampler = Sampler(method="curvature", nb_neighbors=30)
    # sampled_curv = sampler.sample(points, target_num)
    # print("Curvature-Based Sampling ->", sampled_curv.shape)

    pass