#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import sys
from pathlib import Path
import open3d as o3d

def main():
    ap = argparse.ArgumentParser(
        description="在 <root>/**/<subdir> 下批量：若有 <in_name> 且没有 <out_name>，则计算法向并写出 <out_name>。"
    )
    ap.add_argument("-r", "--root", default='./data/vertebrae_interval25/vertebrae06', help="根目录（会递归搜索）")
    ap.add_argument("--subdir", default="slice2pointclouds", help="子目录名（默认：slice2pointclouds）")
    ap.add_argument("--in-name", default="edge_recons.ply", help="输入网格文件名（默认：edge_recons.ply）")
    ap.add_argument("--out-name", default="edge_recons_norm.ply", help="输出网格文件名（默认：edge_recons_norm.ply）")
    ap.add_argument("--ascii", action="store_true", help="以 ASCII 文本格式写出（默认二进制）")
    args = ap.parse_args()

    root = Path(args.root).expanduser().resolve()
    if not root.exists() or not root.is_dir():
        print(f"[错误] 根目录不存在或不是目录：{root}", file=sys.stderr)
        sys.exit(1)

    todo = []
    for dirpath, dirnames, filenames in os.walk(root):
        if os.path.basename(dirpath) != args.subdir:
            continue
        d = Path(dirpath)
        in_mesh = d / args.in_name
        out_mesh = d / args.out_name
        if in_mesh.exists() and not out_mesh.exists():
            todo.append((in_mesh, out_mesh))

    print(f"[信息] 根目录：{root}")
    print(f"[信息] 目标子目录名：{args.subdir}")
    print(f"[信息] 待处理条目：{len(todo)}（存在 {args.in_name} 且不存在 {args.out_name}）")

    ok, fail = 0, 0
    for i, (in_mesh, out_mesh) in enumerate(todo, 1):
        try:
            print(f"[{i:03d}/{len(todo)}] 处理：{in_mesh} -> {out_mesh}")
            mesh = o3d.io.read_triangle_mesh(str(in_mesh))
            if mesh.is_empty():
                raise RuntimeError("读取到空网格")

            # —— 基于你的原始逻辑 —— #
            mesh.compute_vertex_normals()  # 自动按拓扑取平均法向
            out_mesh.parent.mkdir(parents=True, exist_ok=True)
            ok_write = o3d.io.write_triangle_mesh(
                str(out_mesh),
                mesh,
                write_ascii=args.ascii,
                write_vertex_normals=True
            )
            if not ok_write:
                raise RuntimeError("写出失败")
            ok += 1
        except Exception as e:
            print(f"[错误] {in_mesh} 失败：{e}", file=sys.stderr)
            fail += 1

    print(f"[完成] 成功 {ok}，失败 {fail}。")

if __name__ == "__main__":
    main()
