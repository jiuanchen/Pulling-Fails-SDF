import os
import numpy as np
import pandas as pd
import imageio.v2 as imageio
import scipy.stats as st

import matplotlib
matplotlib.use('Agg')   # 无界面后端
import matplotlib.pyplot as plt

import re

def natural_sort_key(s: str):
    # 按数字分割：["slice_", 123, ".png"]
    return [int(text) if text.isdigit() else text
            for text in re.split(r'(\d+)', s)]


# ========== 配置 ==========
folderGT   = "./data/vessel_tree/vessel_tree01/slices/images"                # GT mask 文件夹
folderPred = "./data/vessel_tree/vessel_tree01/new_slices/sdf_e_io_j_n_full_00015000_0/images" # Pred mask 文件夹
output_dir = "./temp"        # 输出目录
interval = 1

# 新增：如果预测是概率图（0~1 或 0~255），请设为 True，并设定阈值
PRED_IS_PROB = False
PROB_THRESH  = 0.5   # PRED_IS_PROB=True 时生效

# 新增：两者都空白帧如何处理：'ignore'（推荐） | 'perfect' | 'zero'
BOTH_EMPTY_POLICY = "ignore"
# ==========================

def _read_mask_bool(path: str, is_prob: bool, prob_thresh: float) -> np.ndarray:
    """
    统一转为布尔掩码：
    - 概率图：归一化到[0,1]，与 prob_thresh 比较
    - 二值/标签：>0 为前景
    - 多通道：取首通道（灰度化）
    """
    m = imageio.imread(path)
    if m.ndim == 3:
        m = m[..., 0]
    arr = m.astype(np.float32, copy=False)
    if is_prob:
        if arr.max() > 1.0:
            arr = arr / 255.0
        return arr >= float(prob_thresh)
    else:
        return arr > 0

def _metrics_from_masks(gt: np.ndarray, pr: np.ndarray, both_empty_policy: str):
    """
    返回：dice, iou, precision, recall, tp, fp, fn, tn
    - both_empty_policy: 'ignore' | 'perfect' | 'zero'
    """
    gt = gt.astype(bool)
    pr = pr.astype(bool)

    tp = int(np.logical_and(gt, pr).sum())
    fp = int(np.logical_and(~gt, pr).sum())
    fn = int(np.logical_and(gt, ~pr).sum())
    tn = int(np.logical_and(~gt, ~pr).sum())

    s1 = int(gt.sum())
    s2 = int(pr.sum())

    # 处理 both-empty
    if s1 == 0 and s2 == 0:
        if both_empty_policy == "ignore":
            return (np.nan, np.nan, np.nan, np.nan, tp, fp, fn, tn)
        elif both_empty_policy == "zero":
            dice = 0.0; iou = 0.0; precision = 1.0; recall = 1.0
            return (dice, iou, precision, recall, tp, fp, fn, tn)
        else:  # perfect
            dice = 1.0; iou = 1.0; precision = 1.0; recall = 1.0
            return (dice, iou, precision, recall, tp, fp, fn, tn)

    # 正常计算
    denom_dice = s1 + s2
    dice = 0.0 if denom_dice == 0 else (2.0 * tp / denom_dice)

    denom_iou = (tp + fp + fn)
    iou = 0.0 if denom_iou == 0 else (tp / denom_iou)

    precision = tp / (tp + fp) if (tp + fp) > 0 else np.nan
    recall    = tp / (tp + fn) if (tp + fn) > 0 else np.nan

    return (dice, iou, precision, recall, tp, fp, fn, tn)

def main():
    os.makedirs(output_dir, exist_ok=True)

    # 1. 列表与排序（自然排序，解决 3 位/4 位编号混排问题）
    exts = ('.png', '.jpg', '.bmp', '.tif', '.tiff')
    files1 = sorted([f for f in os.listdir(folderGT)   if f.lower().endswith(exts)], key=natural_sort_key)
    files2 = sorted([f for f in os.listdir(folderPred) if f.lower().endswith(exts)], key=natural_sort_key)

    assert len(files1) == len(files2), "两个文件夹中图片数量不一致！"

    # 2. 计算各指标
    dice_scores = []
    iou_scores  = []
    prec_scores = []
    rec_scores  = []
    tps, fps, fns, tns = [], [], [], []

    sel_files1, sel_files2 = [], []

    for idx, (f1, f2) in enumerate(zip(files1, files2)):
        if idx % interval != 0:
            continue

        m1 = _read_mask_bool(os.path.join(folderGT,   f1), is_prob=False,          prob_thresh=0.5)
        m2 = _read_mask_bool(os.path.join(folderPred, f2), is_prob=PRED_IS_PROB,   prob_thresh=PROB_THRESH)

        if m1.shape != m2.shape:
            raise ValueError(f"shape mismatch: {f1} {m1.shape} vs {f2} {m2.shape}")

        dice, iou, precision, recall, tp, fp, fn, tn = _metrics_from_masks(m1, m2, BOTH_EMPTY_POLICY)

        dice_scores.append(dice)
        iou_scores.append(iou)
        prec_scores.append(precision)
        rec_scores.append(recall)
        tps.append(tp); fps.append(fp); fns.append(fn); tns.append(tn)
        sel_files1.append(f1); sel_files2.append(f2)

    # 3. 整体统计（忽略 NaN）
    def _nan_stats(arr):
        return np.nanmean(arr), np.nanmedian(arr), np.nanstd(arr)

    N = len(dice_scores)
    d_mean, d_med, d_std = _nan_stats(dice_scores)
    i_mean, i_med, i_std = _nan_stats(iou_scores)
    p_mean, p_med, p_std = _nan_stats(prec_scores)
    r_mean, r_med, r_std = _nan_stats(rec_scores)

    print(f"Images paired: {N}")
    print(f"Mean Dice   : {d_mean:.4f} | Median: {d_med:.4f} | Std: {d_std:.4f}")
    print(f"Mean IoU    : {i_mean:.4f} | Median: {i_med:.4f} | Std: {i_std:.4f}")
    print(f"Mean Prec   : {p_mean:.4f} | Median: {p_med:.4f} | Std: {p_std:.4f}")
    print(f"Mean Recall : {r_mean:.4f} | Median: {r_med:.4f} | Std: {r_std:.4f}")

    # 4. 导出每张结果（CSV）
    df = pd.DataFrame({
        'filename_GT':   sel_files1,
        'filename_Pred': sel_files2,
        'dice':          dice_scores,
        'iou':           iou_scores,
        'precision':     prec_scores,
        'recall':        rec_scores,
        'tp':            tps,
        'fp':            fps,
        'fn':            fns,
        'tn':            tns
    })
    csv_scores = os.path.join(output_dir, 'slice_metrics.csv')
    df.to_csv(csv_scores, index=False)
    print(f"逐帧指标已保存：{csv_scores}")

    # 5. 导出总体统计
    stats_df = pd.DataFrame([{
        'Images paired': N,

        'Mean Dice':     f"{d_mean:.4f}",
        'Median Dice':   f"{d_med:.4f}",
        'Std Dice':      f"{d_std:.4f}",

        'Mean IoU':      f"{i_mean:.4f}",
        'Median IoU':    f"{i_med:.4f}",
        'Std IoU':       f"{i_std:.4f}",

        'Mean Precision':f"{p_mean:.4f}",
        'Median Precision':f"{p_med:.4f}",
        'Std Precision': f"{p_std:.4f}",

        'Mean Recall':   f"{r_mean:.4f}",
        'Median Recall': f"{r_med:.4f}",
        'Std Recall':    f"{r_std:.4f}",

        'Both-empty policy': BOTH_EMPTY_POLICY,
        'Pred is prob': PRED_IS_PROB,
        'Prob thresh':  PROB_THRESH,
        'Interval':     interval
    }])
    csv_stats = os.path.join(output_dir, 'summary_stats.csv')
    stats_df.to_csv(csv_stats, index=False)
    print(f"统计指标已保存：{csv_stats}")

    # 6. KDE 数据（Dice）
    arr = np.array(dice_scores, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size > 1:
        x_grid = np.linspace(0, 1, 200)
        kde    = st.gaussian_kde(arr)
        y_vals = kde(x_grid)

        kde_npz = os.path.join(output_dir, 'dice_kde_data.npz')
        np.savez(kde_npz, x_grid=x_grid, y_vals=y_vals)
        print(f"KDE 数据已保存：{kde_npz}")

        # 7. 直方图（Dice）
        plt.figure(figsize=(6,4))
        plt.hist(arr, bins=30)
        plt.title("Dice Distribution - Histogram")
        plt.xlabel("Dice coefficient")
        plt.ylabel("Frequency")
        plt.tight_layout()
        hist_png = os.path.join(output_dir, 'dice_hist.png')
        plt.savefig(hist_png); plt.close()
        print(f"直方图保存为：{hist_png}")

        # 8. 箱线图（Dice）
        plt.figure(figsize=(6,3))
        plt.boxplot(arr, vert=False, whis=[2,98])
        plt.title("Dice Distribution - Boxplot")
        plt.xlabel("Dice coefficient")
        plt.tight_layout()
        box_png = os.path.join(output_dir, 'dice_box.png')
        plt.savefig(box_png); plt.close()
        print(f"箱线图保存为：{box_png}")

        # 9. KDE 曲线（Dice）
        plt.figure(figsize=(6,3))
        plt.plot(x_grid, y_vals, label='KDE')
        plt.title("Dice KDE")
        plt.xlabel("Dice coefficient")
        plt.ylabel("Density")
        plt.tight_layout()
        kde_png = os.path.join(output_dir, 'dice_kde.png')
        plt.savefig(kde_png); plt.close()
        print(f"KDE 曲线图保存：{kde_png}")
    else:
        print("[WARN] 有效 Dice 样本过少，跳过 KDE/直方图/箱线图绘制。")

if __name__ == "__main__":
    main()
