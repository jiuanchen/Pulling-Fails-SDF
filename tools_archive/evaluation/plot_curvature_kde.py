
import argparse
from pathlib import Path

import numpy as np
import trimesh
from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

def compute_gaussian_curvature(mesh: trimesh.Trimesh) -> np.ndarray:
    verts = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.faces)
    angle_sum = np.zeros(len(verts))
    vert_area = np.zeros(len(verts))
    for tri in faces:
        i0, i1, i2 = tri
        v0, v1, v2 = verts[tri]
        # 边长
        a = np.linalg.norm(v1 - v2)
        b = np.linalg.norm(v0 - v2)
        c = np.linalg.norm(v0 - v1)
        # 角度
        angle0 = np.arccos(np.clip((b*b + c*c - a*a)/(2*b*c), -1,1))
        angle1 = np.arccos(np.clip((a*a + c*c - b*b)/(2*a*c), -1,1))
        angle2 = np.arccos(np.clip((a*a + b*b - c*c)/(2*a*b), -1,1))
        angle_sum[[i0,i1,i2]] += [angle0, angle1, angle2]
        area = 0.5 * np.linalg.norm(np.cross(v1-v0, v2-v0))
        vert_area[[i0,i1,i2]] += area/3.0
    return (2*np.pi - angle_sum) / (vert_area + 1e-12)

def plot_kdes(configs, threshold, output, auto_p, xlim):
    plt.figure(figsize=(8,5))

    # 先加载所有曲率并统计范围或百分位
    all_K = []
    for label, (folder, it) in configs.items():
        mesh_path = folder / 'visualresults' / f"{it:08d}_{threshold}.ply"
        mesh = trimesh.load(mesh_path, force='mesh')
        K = compute_gaussian_curvature(mesh)
        all_K.append(K[np.isfinite(K)])

    # 确定 x 轴范围
    if xlim is not None:
        xmin, xmax = xlim
    elif auto_p is not None:
        p = auto_p
        lows = [np.percentile(K, p) for K in all_K]
        highs = [np.percentile(K, 100-p) for K in all_K]
        xmin, xmax = min(lows), max(highs)
    else:
        # 默认：对称最大值
        minv = min(K.min() for K in all_K)
        maxv = max(K.max() for K in all_K)
        bound = max(abs(minv), abs(maxv))
        xmin, xmax = -bound, bound

    # 生成绘图网格
    grid = np.linspace(xmin, xmax, 1024)

    # 绘制 KDE 曲线
    for (label,_), K in zip(configs.items(), all_K):
        kde = gaussian_kde(K)
        plt.plot(grid, kde(grid), label=label)

    plt.xlabel("Gaussian Curvature")
    plt.ylabel("Density")
    plt.xlim(xmin, xmax)
    plt.legend()
    plt.tight_layout()
    
    plt.savefig(output, dpi=500)
    print(f"[Done] Figure saved to {output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Plot curvature KDE with controllable x-axis limits")
    parser.add_argument(
        '--threshold', type=int, default=0,
        help="PLY 文件名中的阈值后缀，比如 00000200_0.ply 中的 0")
    
    parser.add_argument(
        '--config', nargs='*',
        default=[
        'sdf_e_500:./data/spine/out/sdf_e:500',
        'sdf_ei_400:./data/spine/out/sdf_e_i:400',
        'rosdf_800:./data/spine/out/sdf_old:800',
        ],
        help="格式：label:folder:iter_step，比如 a:/path/to/a:200"
    )
    parser.add_argument(
        '--auto-percentile', '-p', type=float, default= 1,
        help="自动用第 p 和第 (100-p) 百分位值限制 x 轴（优先于手动 --xlim）")
    parser.add_argument(
        '--xlim', type=float, nargs=2, default=None,
        metavar=('XMIN','XMAX'),
        help="手动指定 x 轴范围，如 --xlim -0.5 0.5")
    parser.add_argument(
        '--output', '-o', default='./data/spine/evalue/kde.png',
        help="输出文件名，如 out.png 或 out.pdf")
    args = parser.parse_args()

    # 解析 config
    cfg = {}
    for item in args.config:
        lbl, fld, it = item.split(':', 2)
        cfg[lbl] = (Path(fld), int(it))

    plot_kdes(cfg, args.threshold, args.output,
              args.auto_percentile, args.xlim)
