import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import trimesh
import os
import open3d as o3d
import time
import torch.distributed as dist
import math
import mcubes
import time
from pathlib import Path
from tqdm import tqdm
import random
from .classifymodels import *
from .sdfmodels import *
from .sdfdataset import DatasetSDF
from .CFPS import feature_aware_cfps


from matplotlib.colors import ListedColormap, TwoSlopeNorm
from matplotlib import cm


def load_point_cloud(path, return_type):
    ext = Path(path).suffix.lower()
    if ext in {".ply", ".pcd"}:
        pcd = o3d.io.read_point_cloud(path)
    elif ext == ".npy":
        arr = np.load(path)
        if arr.ndim != 2 or arr.shape[1] != 3:
            raise ValueError(f".npy size should be [N,3], not {arr.shape}")
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(arr)
    else:
        raise ValueError(f"Unsupported file extension: {ext}")
    if return_type == "pcd":
        return pcd
    elif return_type == "array":
        return np.asarray(pcd.points)
    else:
        raise ValueError(f"return_type should be 'array' or 'pcd', not {return_type}")



def constraint_weight_scheduler(epoch, total_epochs, max_lambda=0.1):

    warmup_ratio = 0.15    # 预热阶段占比
    rampup_ratio = 0.35    # 升温阶段占比
    stable_ratio = 0.50    # 稳定阶段占比
    cooldown_ratio = 1 - warmup_ratio - rampup_ratio - stable_ratio  # 降温阶段占比
    
    warmup_end = int(total_epochs * warmup_ratio)
    rampup_end = warmup_end + int(total_epochs * rampup_ratio)
    stable_end = rampup_end + int(total_epochs * stable_ratio)
    
    if epoch < warmup_end:  # 预热阶段
        return 0.0
    
    elif epoch < rampup_end:  # 升温阶段
        progress = (epoch - warmup_end) / (rampup_end - warmup_end)
        return max_lambda * progress
    
    elif epoch < stable_end:  # 稳定阶段
        return max_lambda
    
    else:  
        cooldown_start = stable_end
        cooldown_end = total_epochs
        progress = (epoch - cooldown_start) / (cooldown_end - cooldown_start)

        return max_lambda * (1 + math.cos(math.pi * progress)) / 2


def random_rotation_matrices(n, device):
    q = torch.randn(n, 4, device=device)
    q = q / q.norm(dim=1, keepdim=True)  

    w, x, y, z = q[:,0], q[:,1], q[:,2], q[:,3]

    R = torch.zeros(n, 3, 3, device=device)
    R[:,0,0] = 1 - 2*(y**2 + z**2)
    R[:,0,1] = 2*(x*y - z*w)
    R[:,0,2] = 2*(x*z + y*w)
    R[:,1,0] = 2*(x*y + z*w)
    R[:,1,1] = 1 - 2*(x**2 + z**2)
    R[:,1,2] = 2*(y*z - x*w)
    R[:,2,0] = 2*(x*z - y*w)
    R[:,2,1] = 2*(y*z + x*w)
    R[:,2,2] = 1 - 2*(x**2 + y**2)
    return R



def top_n_abs_sdf(querypoints, sdf_val, n, shuffle = True):

    assert querypoints.dim() == 2 and querypoints.size(1) == 3, \
        "querypoints should be (K, 3)"
    assert sdf_val.dim() == 1 and sdf_val.size(0) == querypoints.size(0), \
        "sdf_val should be (K,) ,share same K with querypoints"
    K = sdf_val.size(0)
    assert 0 < n <= K, "n must be 0 < n <= K。"

    abs_sdf = sdf_val.abs() 

    indices = torch.argsort(abs_sdf)[:n]
    selected_points = querypoints[indices]  # (n, 3)
    selected_sdf    = sdf_val[indices]      # (n,)

    if shuffle:
        perm = torch.randperm(n, device=querypoints.device)
        selected_points = selected_points[perm]
        selected_sdf    = selected_sdf[perm]

    return selected_points, selected_sdf



def sample_surface_points(centers, axes, rotations, n_per_ellipsoid, noise_std=0.01):
    M = centers.shape[0]
    device = centers.device

    u_raw = torch.randn(M, n_per_ellipsoid, 3, device=device)
    u_norm = u_raw / u_raw.norm(dim=2, keepdim=True)
    p_local = u_norm * axes.unsqueeze(1)
    p_world = torch.einsum('mni,mij->mnj', p_local, rotations.transpose(1,2))

    p_world = p_world + centers.unsqueeze(1)
    pts = p_world.reshape(-1, 3)

    if noise_std > 0:
        noise = torch.randn_like(pts) * noise_std
        pts = pts + noise

    mask = (pts >= -1.0) & (pts <= 1.0)       
    mask_all = mask.all(dim=1)               
    pts_clamped = pts[mask_all]
    
    idx = torch.randperm(pts_clamped.size(0), device=pts.device) 
    pts_clamped = pts_clamped[idx]  

    return pts_clamped


def compute_sdf_points_vs_ellipsoids(
    pts: torch.Tensor,          # (K, 3)  所有点，K = n * m
    centers: torch.Tensor,      # (m, 3)  m 个椭球的中心
    axes: torch.Tensor,         # (m, 3)  m 个椭球的长半轴 (a, b, c)
    rotations: torch.Tensor     # (m, 3, 3)  m 个椭球从局部到世界的旋转矩阵 R_j
):

    K = pts.shape[0]
    m = centers.shape[0]
    device = pts.device

    P_centered = pts.unsqueeze(1) - centers.unsqueeze(0)

    R_transpose = rotations.transpose(1, 2) 
    P_local = torch.einsum('imk,mkl->iml', P_centered, R_transpose)


    axes_exp = axes.unsqueeze(0)
    P_scaled = P_local / axes_exp
    squared = P_scaled.pow(2).sum(dim=2)

    sqrt_term = torch.sqrt(squared)
    sdf_all = sqrt_term - 1.0 

    min_sdf, _ = torch.min(sdf_all, dim=1, keepdim=True) 

    return sdf_all, min_sdf

  
def euler_to_matrix(alpha, beta, gamma):
    ca, sa = np.cos(alpha), np.sin(alpha)
    cb, sb = np.cos(beta),  np.sin(beta)
    cg, sg = np.cos(gamma), np.sin(gamma)
    Rx = np.array([
        [1,  0,   0 ],
        [0,  ca, -sa],
        [0,  sa,  ca ]
    ])
    Ry = np.array([
        [ cb, 0, sb],
        [  0, 1,  0],
        [-sb, 0, cb]
    ])
    Rz = np.array([
        [ cg, -sg, 0],
        [ sg,  cg, 0],
        [  0,   0, 1]
    ])
    return Rx @ Ry @ Rz

def random_rotation_matrix():
    alpha, beta, gamma = np.random.uniform(0, 2*np.pi, size=3)
    return euler_to_matrix(alpha, beta, gamma)

def sdf_ellipsoid_transformed(point, center, rotation, axes):
    p_local = rotation.T @ (point - center)
    x, y, z = p_local
    a, b, c = axes
    return np.sqrt((x/a)**2 + (y/b)**2 + (z/c)**2) - 1.0

def sdf_ellipsoid(point, axes=(1.0, 1.0, 1.0)):
    x, y, z = point
    a, b, c = axes
    return np.sqrt((x/a)**2 + (y/b)**2 + (z/c)**2) - 1.0

def sdf_union_of_rotated_ellipsoids(point, ellipsoid_list):
    return min(
        sdf_ellipsoid_transformed(point, center, rot, axes)
        for (center, rot, axes) in ellipsoid_list
    )

def sample_points_and_sdf(num_points, sdf_func, zoom = 1):
    points = np.random.uniform(-zoom, zoom, size=(num_points, 3))
    sdf_values = np.array([sdf_func(p) for p in points])
    return points, sdf_values

def sdf_tetrahedron(point):

    v0 = np.array([1, 1, 1])
    v1 = np.array([-1, -1, 1])
    v2 = np.array([-1, 1, -1])
    v3 = np.array([1, -1, -1])
    
    def distance_to_plane(p, a, b, c):
        normal = np.cross(b - a, c - a)
        normal = normal / np.linalg.norm(normal)
        return np.dot(p - a, normal)
    
    d1 = distance_to_plane(point, v0, v1, v2)
    d2 = distance_to_plane(point, v0, v1, v3)
    d3 = distance_to_plane(point, v0, v2, v3)
    d4 = distance_to_plane(point, v1, v2, v3)
    
    return max(d1, d2, d3, d4)



class SDFRunner:
    def __init__(self, args, outdir, device, mysdfcreate_ext):
        self.args = args

        self.device = device
        self.outdir = outdir
        os.makedirs(self.outdir, exist_ok=True)

        self.loss_sdfjudge = args.sdfjudge

        if(self.args.useedge):
            input_pointcloud_path = os.path.join(args.inputpath, 'slice2pointclouds', 'edge_recons.ply')
            self.input_pointcloud = load_point_cloud(input_pointcloud_path, return_type='array')
        else:
            input_pointcloud_path = os.path.join(args.inputpath, 'slice2pointclouds', 'full.ply')
            self.input_pointcloud = load_point_cloud(input_pointcloud_path, return_type='array')

        if(self.args.coordinate_range is not None):
            coordinate_range = float(self.args.coordinate_range)                                                                                                                                                     
            if(coordinate_range < 0):
                raise ValueError("coordinate_range must be non-negative.")


            mn = self.input_pointcloud.min(axis=0)
            mx = self.input_pointcloud.max(axis=0)

            center = (mx + mn) / 2.0
            half_range = (mx - mn) / 2.0

            s = float(half_range.max())
            if s <= 0:
                s = 1.0
            scale = coordinate_range / s

            for a in self.input_pointcloud:
                a -= center
                a *= scale

        self.dataset_roco = DatasetSDF(pointCloud = self.input_pointcloud, 
                                       device = self.device, 
                                       use_negative = self.args.usenegative, 
                                       use_edge = self.args.useedge, 
                                       inputpath= args.inputpath)
        print("Dataset initialization complete.")

        # 关键点 提取  full_fa
        if(self.args.injectlayer):
            print("Preparing key points...")
            input_keypointcloud_path = os.path.join(args.inputpath, 'slice2pointclouds', 'full_fa.ply')
            if(os.path.exists(input_keypointcloud_path)):
                input_keypoint = load_point_cloud(input_keypointcloud_path, return_type='array')
            else:
                input_point_pcd = o3d.geometry.PointCloud()
                input_point_pcd.points = o3d.utility.Vector3dVector(self.input_pointcloud)
                input_keypoint, _ = feature_aware_cfps(input_point_pcd, 300, 0.9, 1.3, 0.3)
                input_keypoint = np.asarray(input_keypoint.points, dtype=np.float32)

            if(self.args.coordinate_range is not None):
                for a in input_keypoint:
                    a -= center
                    a *= scale

            self.input_keypoint_torch = torch.from_numpy(input_keypoint).float().to(self.device) 
            self.input_keypoint_torch.requires_grad_(False)



        # if(self.args.useedge == 0 and self.args.sdfjudge):
        #     print("wait a minte, preparing input_keypoint")
        #     negative_point_pcd = o3d.geometry.PointCloud()
        #     negative_point_pcd.points = o3d.utility.Vector3dVector(self.dataset_roco.out_pts)
        #     self.negative_keypoint, _ = feature_aware_cfps(negative_point_pcd, 300, 0.9, 1.3, 0.3)
        #     self.negative_keypoint = np.asarray(self.negative_keypoint.points, dtype=np.float32)
        #     self.negative_keypoint_torch = torch.from_numpy(self.negative_keypoint).float().to(self.device) 
        #     self.negative_keypoint_torch.requires_grad_(False)

        # for UNSR-ADL



        self.betas = (0.9, 0.999)
        self.maxiter = self.args.epoch
        self.save_freq = 1000
        self.report_freq = 1000
        self.val_freq = getattr(self.args, "val_freq", 1000)
        self.mesh_resolution = getattr(self.args, "mesh_resolution", 256)

        self.batch_size = 5000
        self.learning_rate = 0.001
        self.warm_up_end = 200

        self.eval_num_points = 10000
        self.labmda_scc = 0.01
        self.labmda_adl = 0.01
        self.labmda_non_mfd = 100
        self.labmda_mfd = 0.4

        self.iter_step = 0

        self.mode = 'train'
        self.cube_threshold = 0   

        # 关键点 编码 全局特征信息的注入
        classify_pt_path = os.path.join(self.args.inputpath, 'out', 'classify', 'best_classify_cfps_model.pt')
        if(os.path.exists(classify_pt_path)):
            self.classify_pt = torch.load(classify_pt_path)
        else:
            self.classify_pt = {
                "keypoint_enclevel": 0,
                "keyhidden": 256,
                "keypoint_outdim": 128,
            }

        self.key_enc = KeyEncoderPointNet(
            L=self.classify_pt["keypoint_enclevel"], 
            hidden=self.classify_pt["keyhidden"], 
            out_dim=self.classify_pt["keypoint_outdim"]
            ).to(self.device)
        

        self.sdf_network = SDFNetwork(
            injectdim = self.classify_pt["keypoint_outdim"], 
            inject_at = self.args.injectlayer
            ).to(self.device)
        
        if(os.path.exists(classify_pt_path) and self.args.injectlayer):
            self.key_enc.load_state_dict(self.classify_pt["key_enc"])
        if(self.args.keyopt == 0 and self.args.injectlayer and os.path.exists(classify_pt_path)):
            self.key_enc.eval()
        elif(self.args.keyopt == 0 and self.args.injectlayer and os.path.exists(classify_pt_path) == False):
            raise FileNotFoundError(
                f"Classifier checkpoint not found: {classify_pt_path}"
            )

        
        if(self.args.injectlayer and self.args.keyopt):
            self.sdfoptimizer = torch.optim.Adam(list(self.sdf_network.parameters()) + list(self.key_enc.parameters()), lr=self.learning_rate)
        else:
            self.sdfoptimizer = torch.optim.Adam(self.sdf_network.parameters(), lr=self.learning_rate)

        if(args.ellipse):
            self.discriminator = Discriminator().to(self.device)
        else:
            self.discriminator = DiscriminatorOld().to(self.device)
        self.dis_optimizer = torch.optim.Adam(self.discriminator.parameters(), lr=self.learning_rate, betas=self.betas)


        if(args.sdfjudge):
            # self.judgediscriminator = Discriminator(inputdim = 1, hidden_dim = 64).to(self.device)
            self.judgediscriminator = DiscriminatorOld().to(self.device)
            self.judge_dis_optimizer = torch.optim.Adam(self.judgediscriminator.parameters(), lr=self.learning_rate, betas=self.betas)

        

        # 保存权重
        self.weights = []
        self.sdfcreate = mysdfcreate_ext

        if(self.args.injectlayer and self.args.keyopt == 0):
            self.keyenc_emb = self.key_enc(self.input_keypoint_torch)
            self.keyenc_emb = self.keyenc_emb.detach()
        else:
            self.keyenc_emb = None


    def train(self):
        print("Training started.")
        logfilename =  os.path.join(os.path.join(self.outdir), 'train_sdf.txt')
        batch_size = self.batch_size
        res_step = self.maxiter - self.iter_step
        bce_loss = nn.BCELoss(reduction='mean')


        for iter_i in tqdm(range(res_step)):

            time_start = time.time()
            self.update_learning_rate_np(iter_i)
            points, samples, label = self.dataset_roco.train_data(batch_size)            # points原始点 
            self.sdfoptimizer.zero_grad()  

            if(self.args.injectlayer and self.args.keyopt):
                self.keyenc_emb = self.key_enc(self.input_keypoint_torch)

            samples.requires_grad = True
            gradients_sample = self.sdf_network.gradient(samples, self.keyenc_emb).squeeze()        # 5000x3
            sdf_sample = self.sdf_network.forward(samples, self.keyenc_emb)                                          # 5000x1

            # 用梯度的方向做投影
            grad_norm = F.normalize(gradients_sample, dim=1)                                        # 5000x3
            sample_moved = samples - grad_norm * sdf_sample                                         # 5000x3


            loss_sdf = torch.linalg.norm((points - sample_moved), ord=2, dim=-1).mean()

            # consistency constraint + Non-manifold 约束 (loss_SCC)

            
            if(self.args.usesign):
                sign = torch.sign(sdf_sample)
                consis_constraint = (1.0 - F.cosine_similarity(grad_norm * (-sign), sample_moved-points, dim=1))
            else:
                consis_constraint = (1.0 - F.cosine_similarity(grad_norm, sample_moved-points, dim=1))

            R_non_mfd = torch.exp(-self.labmda_non_mfd * torch.abs(sdf_sample)).reshape(-1,consis_constraint.shape[-1])
            # R_non_mfd = 1
            loss_SCC = consis_constraint * R_non_mfd

            G_loss = loss_sdf + loss_SCC.mean()*self.labmda_scc   
            # G_loss = loss_sdf

            ############# Train ADL Discriminator #################
            self.dis_optimizer.zero_grad()
            
            if (self.args.ellipse):
                # create sdf      real_sdf
                num_points = 5000
                num_ellipsoids = 128
                n_per_ellipsoid = 300
                noise_std = 0.0002

                centers = torch.rand(num_ellipsoids, 3, device = self.device) * 1.0 - 0.5
                axes = torch.rand(num_ellipsoids, 3, device=self.device) * 0.55 + 0.005 
                rotations = random_rotation_matrices(num_ellipsoids, self.device)

                if(self.args.useedge):
                    querypoints = sample_surface_points(centers, axes, rotations, n_per_ellipsoid, noise_std=noise_std)
                else:
                    querypoints = (torch.rand(num_points, 3) * 2 - 1).to(self.device)

                # querypoints = sample_surface_points(centers, axes, rotations, n_per_ellipsoid, noise_std=noise_std)
                # querypoints = (torch.rand(num_points, 3) * 2 - 1).to(self.device)
                sdf_all = self.sdfcreate.mysdfcreate(
                    centers, axes, rotations, querypoints
                )
                sdf_val, _ = sdf_all.min(dim=0)
                querypoints, sdf_val = top_n_abs_sdf(querypoints, sdf_val, num_points, False)

                sdf_val = sdf_val.unsqueeze(-1)
                ellipsoid_tensor = torch.cat((querypoints, sdf_val), dim=1) 

                pos_sdf = torch.cat((samples, sdf_sample), dim=1) 

                fake_input = pos_sdf.unsqueeze(0)
                real_input = ellipsoid_tensor.detach().unsqueeze(0)


            
            else:
                fake_input = sdf_sample
                real_input = torch.zeros(points.size(0), 1).to(self.device)


            # d_fake_output = self.discriminator.sdf(sdf_sample.detach())
            d_fake_output = self.discriminator.sdf(fake_input.detach())
            d_fake_loss=self.get_discriminator_loss_single(d_fake_output,label=False)
            
            # real_sdf = torch.zeros(points.size(0), 1).to(self.device)
            d_real_output = self.discriminator.sdf(real_input)
            d_real_loss=self.get_discriminator_loss_single(d_real_output,label=True)
            dis_loss = d_real_loss + d_fake_loss
            dis_loss.backward()
            self.dis_optimizer.step()

            ################ Total Loss ################


            d_fake_output = self.discriminator.sdf(fake_input)
            gan_loss=self.get_generator_loss(d_fake_output)


            if(self.args.sdfjudge and self.args.useedge == 0 and self.args.usenegative):

                constraint_weight = constraint_weight_scheduler(iter_i , res_step, max_lambda = 1)    # 0.1

                margin = 0.0                          # 若真想“全部 ≥0”，margin 就写 0
                mask_pos = (label > 0).float().unsqueeze(-1)
                n_valid  = mask_pos.sum().clamp(min=1e-8)

                # 平滑惩罚：违例越大越线性，满足约束时严格为 0
                violations = (F.softplus(margin - sdf_sample) - math.log(2)).clamp(min=0) * mask_pos
                constraint_loss = violations.sum() / n_valid



                # self.judge_dis_optimizer.zero_grad()                #0.04
                # mask = (label > 0).squeeze(-1)     
                # sdf_pos = sdf_sample[mask]                      # [M]，被展平成 1-D
                # sdf_pos_fake_input = sdf_pos.unsqueeze(0)      # [M, 1]

                # sdf_pos_fake_output = self.judgediscriminator.sdf(sdf_pos_fake_input.detach())
                # sdf_pos_fake_loss=self.get_discriminator_loss_single(sdf_pos_fake_output,label=False)
                
                # # real_sdf = torch.zeros(points.size(0), 1).to(self.device)
                
                # M = sdf_pos.size(0)
                # device = sdf_pos.device
                # upper = 0.1 + torch.rand(M, 1, device=device) * 1.0 
                # sdf_pos_real_input = (torch.rand(M, 1, device=device) * upper).unsqueeze(0)


                # sdf_pos_real_output = self.judgediscriminator.sdf(sdf_pos_real_input)
                # sdf_pos_real_loss=self.get_discriminator_loss_single(sdf_pos_real_output,label=True)
                # judge_dis_loss = sdf_pos_real_loss + sdf_pos_fake_loss
                # judge_dis_loss.backward()
                # self.judge_dis_optimizer.step()

                # sdf_pos_fake_output = self.judgediscriminator.sdf(sdf_pos_fake_input)
                # constraint_loss=self.get_generator_loss(sdf_pos_fake_output)

       
                total_loss = gan_loss* self.labmda_adl + G_loss + constraint_weight * (constraint_loss)
            else:
                total_loss = gan_loss* self.labmda_adl + G_loss

            total_loss.backward()
            self.sdfoptimizer.step()



            ##############################
            time_end = time.time()
            time_perepoch = time_end - time_start

            G_loss_value = G_loss.item() if hasattr(G_loss, "item") else G_loss
            with open(logfilename, "a") as file:
                file.write(f"{iter_i},{G_loss_value:.4f},{time_perepoch:.4f}\n")
            #############################
            
            self.iter_step += 1
            # if self.iter_step % self.report_freq == 0:
            #     if(self.args.sdfjudge and self.args.useedge == 0):
            #         tqdm.write('iter:{:8>d} G_loss = {}, loss_sdf = {}, constraint_loss={}, lr={}'.format(self.iter_step, G_loss, loss_sdf, constraint_loss, self.sdfoptimizer.param_groups[0]['lr']))
            #     else:
            #         tqdm.write('iter:{:8>d} G_loss = {}, loss_sdf = {}, lr={}'.format(self.iter_step, G_loss, loss_sdf, self.sdfoptimizer.param_groups[0]['lr']))

            if self.iter_step % self.val_freq == 0 and self.iter_step!=0: 
                # tqdm.write('Creating mesh with threshold: {}'.format(self.cube_threshold))
                self.reconstruct_mesh(resolution=self.mesh_resolution, threshold=self.cube_threshold, point_gt=None, iter_step=self.iter_step, netNumber=1)
                self.visualize_sdf_slices(query_func=None, threshold=0.0, slice_res=512, with_points=None, with_cbar=True,)
    
            if self.iter_step % self.save_freq == 0 and self.iter_step!=0: 
                self.save_checkpoint()

    ############# ADL Loss ##############################
    def get_generator_loss(self,pred_fake):
        fake_loss=torch.mean((pred_fake-1)**2)
        return fake_loss
    
    def get_discriminator_loss_single(self,pred,label=True):
        if label==True:
            loss=torch.mean((pred-1)**2)
            return loss
        else:
            loss=torch.mean((pred)**2)
            return loss

    # create cube from (-1,-1,-1) to (1,1,1) and uniformly sample points for marching cube
    def create_cube(self,N):

        overall_index = torch.arange(0, N ** 3, 1, out=torch.LongTensor())
        samples = torch.zeros(N ** 3, 4)

        b=1.0
        voxel_origin = [-b, -b, -b]
        voxel_size = 2.0 * b / (N - 1)
        
        # transform first 3 columns
        # to be the x, y, z index
        samples[:, 2] = overall_index % N
        samples[:, 1] = (overall_index.long().float() / N) % N
        samples[:, 0] = ((overall_index.long().float() / N) / N) % N

        # transform first 3 columns
        # to be the x, y, z coordinate
        samples[:, 0] = (samples[:, 0] * voxel_size) + voxel_origin[2]
        samples[:, 1] = (samples[:, 1] * voxel_size) + voxel_origin[1]
        samples[:, 2] = (samples[:, 2] * voxel_size) + voxel_origin[0]

        samples.requires_grad = False
        return samples


    def reconstruct_mesh(self, resolution=64, threshold=0.0, point_gt= None, iter_step=0,netNumber = None, z = None):

        dir_name = os.path.basename(self.outdir)

        os.makedirs(os.path.join(self.outdir, 'visualresults'), exist_ok=True)
        mesh, vertices = self.extract_geometry(resolution=resolution, threshold=threshold, query_func=lambda pts: -self.sdf_network.forward(pts, self.keyenc_emb))
        mesh.export(os.path.join(self.outdir, 'visualresults', '{}_{:0>8d}_{}.ply'.format(dir_name, self.iter_step, str(threshold))))
        np.save(os.path.join(self.outdir, 'visualresults', '{}_{:0>8d}_{}.npy'.format(dir_name, self.iter_step, str(threshold))), vertices)


    def query_function(self):
        query_func=lambda pts: self.sdf_network.sdf(pts, self.keyenc_emb)
        return query_func

    def update_learning_rate_np(self, iter_step):
        warn_up = self.warm_up_end
        max_iter = self.maxiter
        init_lr = self.learning_rate
        lr =  (iter_step / warn_up) if iter_step < warn_up else 0.5 * (math.cos((iter_step - warn_up)/(max_iter - warn_up) * math.pi) + 1) 
        lr = lr * init_lr

        for g in self.sdfoptimizer.param_groups:
            g['lr'] = lr


    def extract_fields_grad(self, bound_min, bound_max, resolution, query_func,grad_func):
        N = 32
        X = torch.linspace(bound_min[0], bound_max[0], resolution).split(N)
        Y = torch.linspace(bound_min[1], bound_max[1], resolution).split(N)
        Z = torch.linspace(bound_min[2], bound_max[2], resolution).split(N)

        u = np.zeros([resolution, resolution, resolution], dtype=np.float32)
        g = np.zeros([resolution, resolution, resolution, 3], dtype=np.float32)

        # with torch.no_grad():
        for xi, xs in enumerate(X):
            for yi, ys in enumerate(Y):
                for zi, zs in enumerate(Z):
                    xx, yy, zz = torch.meshgrid(xs, ys, zs)
                    pts = torch.cat([xx.reshape(-1, 1), yy.reshape(-1, 1), zz.reshape(-1, 1)], dim=-1).cuda()
                    val = query_func(pts).reshape(len(xs), len(ys), len(zs)).detach().cpu().numpy()
                    grad = grad_func(pts).reshape(len(xs), len(ys), len(zs), 3).detach().cpu().numpy()
                                        
                    u[xi * N: xi * N + len(xs), yi * N: yi * N + len(ys), zi * N: zi * N + len(zs)] = val
                    g[xi * N: xi * N + len(xs), yi * N: yi * N + len(ys), zi * N: zi * N + len(zs)] = grad
                        
        return u,g

    def extract_fields(self, resolution, query_func):
        N = resolution
        max_batch = 1000000
        # the voxel_origin is the (bottom, left, down) corner, not the middle
        cube = self.create_cube(resolution).cuda()
        cube_points = cube.shape[0]

        with torch.no_grad():
            head = 0
            while head < cube_points:
                
                query = cube[head : min(head + max_batch, cube_points), 0:3]
                
                # inference defined in forward function per pytorch lightning convention
                pred_sdf = query_func(query)

                cube[head : min(head + max_batch, cube_points), 3] = pred_sdf.squeeze()
                    
                head += max_batch

        sdf_values = cube[:, 3]
        sdf_values = sdf_values.reshape(N, N, N).detach().cpu()


        return sdf_values

    def extract_geometry(self, resolution, threshold, query_func):
        # print('Creating mesh with threshold: {}'.format(threshold))
        u = self.extract_fields( resolution, query_func).numpy()
        vertices, triangles = mcubes.marching_cubes(u, threshold)
        
        
        # #### 
        # pad = 2
        # thr = threshold
        # # 生成略低于阈值的带噪声填充值
        # noise_scale = 0.2  # 控制粗糙程度
        # outside_base = float(u.min())
        # noise = np.random.normal(scale=noise_scale, size=(u.shape[0] + 2*pad,
        #                                                 u.shape[1] + 2*pad,
        #                                                 u.shape[2] + 2*pad))
        # # 只在 padding 区域加噪声，内部保持原样
        # u_pad = np.full_like(noise, outside_base)  # 先全填 outside_base
        # u_pad[pad:-pad, pad:-pad, pad:-pad] = u   # 中间放原始数据
        # u_pad += noise * (u_pad == outside_base)  # 只给 padding 区域加噪声

        # vertices, triangles = mcubes.marching_cubes(u_pad, thr)
        # vertices -= pad


        b=1.0
        voxel_origin = [-b, -b, -b]
        voxel_size = (2.0 * b) / (resolution - 1)

        vertices[:,0] = vertices[:,0]*voxel_size + voxel_origin[0]
        vertices[:,1] = vertices[:,1]*voxel_size + voxel_origin[1]
        vertices[:,2] = vertices[:,2]*voxel_size + voxel_origin[2]

        mesh = trimesh.Trimesh(vertices, triangles)

        return mesh, vertices


    def reconstruct_mesh_CSG(self, resolution=64, threshold=0.0, intersactionSDF = None):

        bound_min = torch.tensor(self.dataset_roco.object_bbox_min, dtype=torch.float32)
        bound_max = torch.tensor(self.dataset_roco.object_bbox_max, dtype=torch.float32)
        os.makedirs(os.path.join(self.outdir, 'visualresults'), exist_ok=True)
        mesh = self.extract_geometry_CSG(bound_min, bound_max, resolution=resolution, threshold=threshold, u = intersactionSDF)

        mesh.export(os.path.join(self.outdir, 'visualresults', '{:0>8d}_{}_intersactSDF.ply'.format(self.iter_step,str(threshold))))

    def extract_geometry_CSG(self, bound_min, bound_max, resolution, threshold, u):
        # print('Creating mesh with threshold: {}'.format(threshold))
        vertices, triangles = mcubes.marching_cubes(u, threshold)

        b=1.0
        voxel_origin = [-b, -b, -b]
        voxel_size = (2.0 * b) / (resolution - 1)

        vertices[:,0] = vertices[:,0]*voxel_size + voxel_origin[0]
        vertices[:,1] = vertices[:,1]*voxel_size + voxel_origin[0]
        vertices[:,2] = vertices[:,2]*voxel_size + voxel_origin[0]

        mesh = trimesh.Trimesh(vertices, triangles)     
        return mesh


    def load_checkpoint(self, idx = -1, path = None):

        if(path == None):
            if(len(self.weights)==0):
                raise ValueError("No SDF weights are available.")

            checkpoint = self.weights[idx]
            self.sdf_network.load_state_dict(checkpoint['sdf_network_fine'])
            self.iter_step = checkpoint['iter_step']

        else:
            pt_path = os.path.join(path, 'sdf', 'sdf_ckpt.pth')
            if not os.path.exists(pt_path):
                raise FileNotFoundError(f"Checkpoint not found: {pt_path}")

            sdf_ckpt = torch.load(pt_path)
            self.sdf_network.load_state_dict(sdf_ckpt['sdf_network_fine'])


    def save_checkpoint(self, path = None):
        checkpoint = {
            'sdf_network_fine': self.sdf_network.state_dict(),
            'iter_step': self.iter_step,
        }

        if(path == None):
            (self.weights).append(checkpoint)

        if(path != None):

            checkpoint = {
            'sdf_network_fine': self.sdf_network.state_dict(),
            'iter_step': self.iter_step,
            }

            save_path = os.path.join(path, 'sdf')
            os.makedirs(save_path, exist_ok=True)
            torch.save(checkpoint, os.path.join(save_path, 'sdf_ckpt.pth'))



    def visualize_sdf_slices(
        self,
        query_func=None,
        threshold=0.0,
        slice_res=512,
        with_points=None,
        with_cbar=True,

        tick_size=16,         # 坐标轴刻度字号
        cbar_tick_size=24,    # 颜色条刻度字号

        label_size=20,        # 坐标轴标签字号
        title_size=None,      # 标题字号（若启用标题）
        cbar_label=None,      # 颜色条标签文本（可选）
        cbar_label_size=10,   # 颜色条标签字号
        fontname=None,       
    ):
        """
        绘制 x=0  y=0  z=0 三个平面的 SDF 切片图，并存为 PNG。
        返回 list[str]，每张图的输出路径。
        """
        dir_name = os.path.basename(self.outdir)
        out_dir = os.path.join(self.outdir, 'visualresults')
        os.makedirs(out_dir, exist_ok=True)
        base = f"{dir_name}_{int(getattr(self, 'iter_step', 0)):08d}_{str(threshold)}"

        try:
            device = next(self.sdf_network.parameters()).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 查询函数
        if query_func is None:
            # 和你已有的 query_function 保持一致：0等值面
            query_func = lambda pts: self.sdf_network.sdf(pts, self.keyenc_emb)

        # 颜色设定（优先使用你类里已有的设置）
        cmap_name = getattr(self, "cmap_name", "RdBu_r")
        cmap_min  = getattr(self, "cmap_min", None)
        cmap_max  = getattr(self, "cmap_max", None)
        cmap_norm = getattr(self, "cmap_norm", None)  # 如果你手动给过 TwoSlopeNorm，就直接用

        # 采样1D坐标
        lin = torch.linspace(-1.0, 1.0, int(slice_res), device=device)
        xv = lin.detach().cpu().numpy()
        yv = lin.detach().cpu().numpy()

        # 三个平面：('后缀', 固定轴id, x轴标签, y轴标签, 构点函数)
        planes = [
            ("_x", 0, "y", "z", lambda X, Y: torch.stack([torch.zeros_like(X), X, Y], dim=-1)),  # x=0，图像横轴y、纵轴z
            ("_y", 1, "x", "z", lambda X, Y: torch.stack([X, torch.zeros_like(X), Y], dim=-1)),  # y=0，横轴x、纵轴z
            ("_z", 2, "x", "y", lambda X, Y: torch.stack([X, Y, torch.zeros_like(X)], dim=-1)),  # z=0，横轴x、纵轴y
        ]

        # 通用网格（XY顺序与imshow一致）
        Xg, Yg = torch.meshgrid(lin, lin, indexing="xy")  # shape: (H, W)

        # 批量计算的上限
        max_batch = 1_000_000

        saved_paths = []
        if title_size is None:
            title_size = label_size + 1

        for suffix, fixed_axis, xlabel, ylabel, make_pts in planes:
            # 组装平面上的3D查询点
            pts = make_pts(Xg, Yg).reshape(-1, 3)

            # 批量跑SDF
            with torch.no_grad():
                vals = []
                head = 0
                total = pts.shape[0]
                while head < total:
                    q = pts[head: head + max_batch]
                    v = query_func(q).reshape(-1)  # 形状：[B]
                    vals.append(v.detach().cpu())
                    head += max_batch

            sdf = torch.cat(vals).numpy().reshape(slice_res, slice_res)  # (H, W)

            # 自动/手动的颜色规范：零为中心，但两侧范围独立
            if cmap_norm is None:
                q = 99.0  # 分位裁剪，抑制极端值
                s = sdf.reshape(-1)
                neg = s[s < 0]
                pos = s[s > 0]

                has_neg = neg.size > 0
                has_pos = pos.size > 0

                vmin_raw = float(np.min(s)) if s.size else -1.0
                vmax_raw = float(np.max(s)) if s.size else 1.0

                if has_neg:
                    vmin_clip = float(np.percentile(neg, 100 - q))  # 1百分位
                else:
                    vmin_clip = vmin_raw

                if has_pos:
                    vmax_clip = float(np.percentile(pos, q))        # 99百分位
                else:
                    vmax_clip = vmax_raw

                vmin = min(vmin_clip, 0.0)
                vmax = max(vmax_clip, 0.0)

                # TwoSlopeNorm 要求 vmin < 0 < vmax；若单侧缺失，轻微扩张另一侧
                eps = 1e-6
                if not has_neg:  # 全非负
                    vmin = min(0.0 - eps, vmin_raw if vmin_raw < 0 else -eps)
                if not has_pos:  # 全非正
                    vmax = max(0.0 + eps, vmax_raw if vmax_raw > 0 else eps)
                if vmin >= 0.0:
                    vmin = 0.0 - eps
                if vmax <= 0.0:
                    vmax = 0.0 + eps

                norm = TwoSlopeNorm(vmin=vmin, vcenter=0.0, vmax=vmax)

                # 刻度：按两侧比例分配数量，并确保包含 0
                total_span = vmax - vmin
                left_ratio = (0.0 - vmin) / total_span
                n_tot = 5  # 你可以改成 7 等
                n_left = max(1, int(round(left_ratio * (n_tot - 1))))
                n_right = (n_tot - 1) - n_left

                ticks_left = np.linspace(vmin, 0.0, num=n_left + 1, endpoint=False) if n_left > 0 else np.array([])
                ticks_right = np.linspace(0.0, vmax, num=n_right + 1) if n_right > 0 else np.array([0.0, vmax])
                # 合并并去重（避免 0 重复）
                ticks = np.unique(np.concatenate([ticks_left, ticks_right]))
            else:
                norm = cmap_norm
                try:
                    vmin, vmax = float(norm.vmin), float(norm.vmax)
                    if vmin < 0.0 < vmax:
                        total_span = vmax - vmin
                        left_ratio = (0.0 - vmin) / total_span
                        n_tot = 4
                        n_left = max(1, int(round(left_ratio * (n_tot - 1))))
                        n_right = (n_tot - 1) - n_left
                        ticks_left = np.linspace(vmin, 0.0, num=n_left + 1, endpoint=False) if n_left > 0 else np.array([])
                        ticks_right = np.linspace(0.0, vmax, num=n_right + 1) if n_right > 0 else np.array([0.0, vmax])
                        ticks = np.unique(np.concatenate([ticks_left, ticks_right]))
                    else:
                        ticks = np.linspace(vmin, vmax, 2)
                except Exception:
                    ticks = None

            # 画图
            fig, ax = plt.subplots(figsize=(5.0, 4.5), dpi=160)
            im = ax.imshow(
                sdf,
                extent=[-1.0, 1.0, -1.0, 1.0],  # 其他两维范围固定为[-1,1]
                origin="lower",
                cmap=cmap_name,
                norm=norm,
                interpolation="nearest",
            )
            # 等值线：sdf=0
            XX, YY = np.meshgrid(xv, yv, indexing="xy")
            cs = ax.contour(XX, YY, sdf, levels=[0.0], colors="k", linewidths=1.0)

            # 可选：投影散点（把接近平面的点画出来）
            if with_points is not None and isinstance(with_points, np.ndarray) and with_points.shape[1] == 3:
                eps_proj = 2.0 / float(slice_res)  # 距离阈值：按像素大小
                sel = np.where(np.abs(with_points[:, fixed_axis]) <= eps_proj)[0]
                if sel.size > 0:
                    if fixed_axis == 0:   # x=0 -> (y,z)
                        px, py = with_points[sel, 1], with_points[sel, 2]
                    elif fixed_axis == 1: # y=0 -> (x,z)
                        px, py = with_points[sel, 0], with_points[sel, 2]
                    else:                 # z=0 -> (x,y)
                        px, py = with_points[sel, 0], with_points[sel, 1]
                    ax.scatter(px, py, s=3, c="k", alpha=0.30, linewidths=0)

            # ===== 字体控制（局部）=====
            # 坐标轴标签
            if fontname is None:
                ax.set_xlabel(xlabel, fontsize=label_size)
                ax.set_ylabel(ylabel, fontsize=label_size)
                # ax.set_title(f"SDF slice @{['x','y','z'][fixed_axis]}=0", fontsize=title_size)
            else:
                ax.set_xlabel(xlabel, fontsize=label_size, fontname=fontname)
                ax.set_ylabel(ylabel, fontsize=label_size, fontname=fontname)
                # ax.set_title(f"SDF slice @{['x','y','z'][fixed_axis]}=0", fontsize=title_size, fontname=fontname)

            # 坐标轴刻度
            ax.tick_params(axis="both", which="both", labelsize=tick_size)
            if fontname is not None:
                for ticklab in ax.get_xticklabels() + ax.get_yticklabels():
                    ticklab.set_fontname(fontname)

            ax.set_aspect("equal")

            # 颜色条
            if with_cbar:
                cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                if ticks is not None:
                    cbar.set_ticks(ticks)
                cbar.ax.tick_params(labelsize=cbar_tick_size)
                if fontname is not None:
                    for tl in cbar.ax.get_yticklabels():
                        tl.set_fontname(fontname)
                if cbar_label is not None:
                    if fontname is None:
                        cbar.set_label(cbar_label, fontsize=cbar_label_size)
                    else:
                        cbar.set_label(cbar_label, fontsize=cbar_label_size, fontname=fontname)


            out_png = os.path.join(out_dir, f"{base}{suffix}.png")
            fig.savefig(out_png, bbox_inches="tight")
            plt.close(fig)
            saved_paths.append(out_png)

        return saved_paths


