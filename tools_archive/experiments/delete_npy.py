#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import os
import re
from pathlib import Path
from typing import List


def find_sdf_dirs(root: Path) -> List[Path]:
    """
    在 root 下查找满足：
      - 当前目录名以 'sdf_' 开头
      - 父目录名为 'out'
    的目录，例如： xxx/out/sdf_xxx/
    实际返回的是其中的 xxx/out/sdf_xxx/visualresults/ 目录
    """
    target_dirs = []
    for dirpath, dirnames, filenames in os.walk(root):
        p = Path(dirpath)
        if p.name.startswith("sdf_") and p.parent.name == "out":
            vdir = p / "visualresults"
            if vdir.is_dir():          # 只收真正存在的 visualresults
                target_dirs.append(vdir)
    return target_dirs


def delete_npy_in_dir(d: Path, dry_run: bool = True) -> int:
    """
    删除目录 d 中所有 .npy 文件。
    返回删除/将删除的文件数量。
    """
    cnt = 0
    for f in d.glob("*.npy"):
        if f.is_file():
            if dry_run:
                print(f"[DRY-RUN][NPY] 将删除: {f}")
            else:
                try:
                    f.unlink()
                    print(f"[删除][NPY] {f}")
                except Exception as e:
                    print(f"[失败][NPY] {f} -> {e}")
            cnt += 1
    return cnt


def clean_ply_in_dir(d: Path, dry_run: bool = True) -> int:
    """
    在目录 d 中：
      - 找到所有 以 'sdf' 开头 的 .ply 文件
      - 解析文件名中的数字（例如 sdf_xxx_00001000_0.ply 中的 1000 / 0）
      - 只保留“数字最大的”那几个文件，其余 .ply 删除

    返回删除/将删除的 .ply 文件数量。
    """
    # 收集 sdf 开头的 ply 文件
    files = [f for f in d.glob("*.ply") if f.is_file() and f.name.startswith("sdf")]
    if not files:
        return 0

    def extract_score(p: Path) -> int:
        """
        从文件名（不含后缀）中提取所有整数，取最大值作为 score。
        例如:
          'sdf_e_io_j_n_full_00001000_0' -> [1000, 0] -> 1000
        如果没有数字，返回 -1（视为无效）。
        """
        nums = [int(m.group(0)) for m in re.finditer(r"\d+", p.stem)]
        return max(nums) if nums else -1

    scored = [(extract_score(f), f) for f in files]
    # 过滤掉没有任何数字的
    valid = [(s, f) for s, f in scored if s >= 0]
    if not valid:
        return 0

    max_score = max(s for s, _ in valid)
    keep_files = [f for s, f in valid if s == max_score]
    keep_set = {f.resolve() for f in keep_files}

    print(f"[信息][PLY] 目录 {d} 中最大数值为 {max_score}，保留文件：")
    for f in keep_files:
        print(f"    [保留][PLY] {f}")

    deleted = 0
    for s, f in valid:
        if f.resolve() in keep_set:
            continue
        if dry_run:
            print(f"[DRY-RUN][PLY] 将删除: {f} (score={s})")
        else:
            try:
                f.unlink()
                print(f"[删除][PLY] {f} (score={s})")
            except Exception as e:
                print(f"[失败][PLY] {f} -> {e}")
        deleted += 1

    return deleted


def main():
    parser = argparse.ArgumentParser(
        description=(
            "遍历目录，找到 xxx/out/sdf_xxx/visualresults/ 这样的目录：\n"
            "  1) 删除其中所有 .npy 文件\n"
            "  2) 对 .ply 文件：只保留 sdf* 且数值最大的文件，其余删除"
        )
    )
    parser.add_argument(
        "--root",
        type=str,
        default='./data',
        help="要遍历的根目录，例如 /path/to/root",
    )
    parser.add_argument(
        "--dry-run",
        type=int,
        default=1,
        help="仅打印将要删除的文件，不真正删除（建议先试一次，1 表示开启）",
    )

    args = parser.parse_args()
    root = Path(args.root).expanduser().resolve()
    dry_run = bool(args.dry_run)

    if not root.exists() or not root.is_dir():
        print(f"[错误] 根目录不存在或不是目录: {root}")
        return

    print(f"[信息] 根目录: {root}")
    sdf_dirs = find_sdf_dirs(root)
    if not sdf_dirs:
        print("[信息] 没有找到任何满足条件的目录（倒数第二级为 out，最后一级以 sdf_ 开头，且含 visualresults）")
        return

    print(f"[信息] 找到 {len(sdf_dirs)} 个 visualresults 目录：")
    for d in sdf_dirs:
        print(f"  - {d}")

    total_npy = 0
    total_ply = 0
    for d in sdf_dirs:
        print(f"\n[处理目录] {d}")
        cnt_npy = delete_npy_in_dir(d, dry_run=dry_run)
        cnt_ply = clean_ply_in_dir(d, dry_run=dry_run)
        print(f"[目录统计] {d} 中 .npy 将删除/已删除: {cnt_npy}，.ply 将删除/已删除: {cnt_ply}")
        total_npy += cnt_npy
        total_ply += cnt_ply

    if dry_run:
        print(f"\n[汇总][DRY-RUN] 将删除 .npy: {total_npy} 个，.ply: {total_ply} 个（实际上未删除）。")
    else:
        print(f"\n[汇总] 实际删除 .npy: {total_npy} 个，.ply: {total_ply} 个。")


if __name__ == "__main__":
    main()
