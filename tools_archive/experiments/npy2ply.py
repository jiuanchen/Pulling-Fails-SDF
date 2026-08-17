# npy2ply.py
import os
import argparse
import numpy as np

def load_points(npy_path):
    pts = np.load(npy_path)
    if pts.ndim != 2 or pts.shape[1] < 3:
        raise ValueError(f"{npy_path} 形状应为 [N,3] 或 [N,>=3]，实际为 {pts.shape}")
    pts = np.asarray(pts[:, :3], dtype=np.float32)  # 只取 XYZ，转为 float32
    return pts

def clean_points(pts, drop_invalid=True):
    mask = np.isfinite(pts).all(axis=1)
    if drop_invalid:
        return pts[mask]
    # 否则将无效值置 0（不建议，但可保留点数）
    pts = pts.copy()
    pts[~mask] = 0.0
    return pts

def write_ply_ascii(points, ply_path):
    n = int(points.shape[0])
    header = (
        "ply\n"
        "format ascii 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(ply_path, "w", encoding="ascii") as f:
        f.write(header)
        # 一行一个点：x y z
        np.savetxt(f, points, fmt="%.6f %.6f %.6f")

def write_ply_binary(points, ply_path):
    n = int(points.shape[0])
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "end_header\n"
    )
    with open(ply_path, "wb") as f:
        f.write(header.encode("ascii"))
        # 按小端 float32 写入
        f.write(points.astype("<f4").tobytes())

def npy_to_ply(npy_path, ply_path, binary=True, drop_invalid=True):
    pts = load_points(npy_path)
    pts = clean_points(pts, drop_invalid=drop_invalid)
    if binary:
        write_ply_binary(pts, ply_path)
    else:
        write_ply_ascii(pts, ply_path)
    return pts.shape[0]

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert .npy [N,3] to .ply point cloud")
    parser.add_argument("--npy", type=str, default = './box/inner_norm.npy', help="输入 .npy 文件（[N,3]）")
    parser.add_argument("--ply", type=str, default='./box/inner_norm.ply', help="输出 .ply 文件路径")
    parser.add_argument("--ascii", action="store_true", help="写为 ASCII PLY（默认二进制）")
    parser.add_argument("--keep-invalid", action="store_true",
                        help="保留 NaN/Inf（置为0）；默认直接丢弃无效点")
    args = parser.parse_args()

    n = npy_to_ply(args.npy, args.ply, binary=not args.ascii, drop_invalid=not args.keep_invalid)
    print(f"Done. Wrote {n} points → {args.ply}")
