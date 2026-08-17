#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ========== 配置 ==========
# 每个元素是单次对比脚本的输出目录
base_dirs = [
    "data/longspine/new_slices/sdf_e/400",
    "data/longspine/new_slices/sdf_e_i/500",
    "data/longspine/new_slices/sdf_old/1000",
]
labels  = ["sdf_A_400", "sdf_A_B_400", "rocosdf_1000"]  # 对应标签
out_dir = "data/longspine/new_slices"
# ==========================

def main():
    os.makedirs(out_dir, exist_ok=True)
    summary = []

    plt.figure(figsize=(8,4))
    for d, label in zip(base_dirs, labels):
        # 1. 读取 stats.csv
        stat_csv = os.path.join(d, "stats.csv")
        if not os.path.isfile(stat_csv):
            print(f"⚠️ 目录 {d} 下找不到 stats.csv，已跳过")
            continue
        stats_df = pd.read_csv(stat_csv)
        # 假设列名是 'Mean Dice' 和 'Std Dice'
        mean_d = float(stats_df.loc[0, "Mean Dice"])
        std_d  = float(stats_df.loc[0, "Std Dice"])
        summary.append({
            "Set":        label,
            "Mean Dice":  mean_d,
            "Std Dice":   std_d
        })

        # 2. 读取 KDE 数据
        npz_path = os.path.join(d, "kde_data.npz")
        if os.path.isfile(npz_path):
            data = np.load(npz_path)
            x = data["x_grid"]
            y = data["y_vals"]
            plt.plot(x, y, label=label)
        else:
            print(f"⚠️ 目录 {d} 下找不到 kde_data.npz，跳过 KDE 绘制")

    # 3. 保存 KDE 对比图
    plt.title("Dataset1 Dice Distribution Comparison (KDE)")
    plt.xlabel("Dice coefficient")
    plt.ylabel("Density")
    plt.legend()
    plt.tight_layout()
    out_png = os.path.join(out_dir, "compare_kde_all.png")
    plt.savefig(out_png); plt.close()
    print(f"KDE 对比图已保存：{out_png}")

    # 4. 导出汇总统计表
    df_sum = pd.DataFrame(summary)
    csv_out = os.path.join(out_dir, "summary_stats.csv")
    df_sum.to_csv(csv_out, index=False)
    txt_out = os.path.join(out_dir, "summary_stats.txt")
    with open(txt_out, 'w') as f:
        f.write(df_sum.to_string(index=False))
    print(f"汇总表已保存为：{csv_out} 和 {txt_out}")

if __name__ == "__main__":
    main()
