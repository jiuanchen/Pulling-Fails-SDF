#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, re, sys
from pathlib import Path
import pandas as pd

# ---------- stem 归一化 ----------
def normalize_stem(stem: str) -> str:
    s = str(stem)
    parts = s.split('_')
    while parts and re.fullmatch(r'\d+(?:\.\d+)?', parts[-1]):
        parts.pop()
    return '_'.join(parts) if parts else s

def is_numeric_series(colname: str, s: pd.Series) -> bool:
    if colname in ('stem', 'method', 'case'):
        return False
    try:
        pd.to_numeric(s.dropna(), errors='raise')
        return True
    except Exception:
        return False

def select_one_per_case_method(df_grp: pd.DataFrame, strategy: str) -> pd.Series:
    if strategy == 'first':
        return df_grp.iloc[0]
    if strategy.startswith('min:') or strategy.startswith('max:'):
        metric = strategy.split(':', 1)[1].strip()
        if metric in df_grp.columns:
            s_numeric = pd.to_numeric(df_grp[metric], errors='coerce')
            if s_numeric.notna().any():
                idx = s_numeric.idxmin() if strategy.startswith('min:') else s_numeric.idxmax()
                return df_grp.loc[idx]
    return df_grp.iloc[0]  # 兜底

def format_value(mean, std, style='pm', decimals=4):
    if pd.isna(mean):
        return ''
    m = f"{mean:.{decimals}f}"
    if style == 'paren':
        s = f"{std:.{decimals}f}" if not pd.isna(std) else ''
        return f"{m} ({s})" if s else m
    else:
        s = f"{std:.{decimals}f}" if not pd.isna(std) else ''
        return f"{m} ± {s}" if s else m

def format_value_median_iqr(median, iqr_low, iqr_high, decimals=4):
    if pd.isna(median): return ''
    md = f"{median:.{decimals}f}"
    l  = f"{iqr_low:.{decimals}f}" if not pd.isna(iqr_low) else ''
    h  = f"{iqr_high:.{decimals}f}" if not pd.isna(iqr_high) else ''
    return f"{md} [{l}, {h}]" if l and h else md

def maybe_strip_mean_suffix(df: pd.DataFrame, strip: bool) -> pd.DataFrame:
    """把 *_mean 重命名为不带后缀（如 cd_l1_mean -> cd_l1）。"""
    if not strip:
        return df
    ren = {}
    for c in df.columns:
        if c.endswith('_mean'):
            base = c[:-5]
            if base not in df.columns:  # 避免覆盖
                ren[c] = base
    return df.rename(columns=ren)

def parse_list_arg(s: str) -> list[str]:
    return [t.strip() for t in s.split(',') if t.strip()]

def apply_selection_order(df: pd.DataFrame, rows: list[str] | None, cols: list[str] | None,
                          df_name_for_log: str):
    df2 = df.copy()
    if rows:
        missing = [r for r in rows if r not in df2.index]
        if missing:
            print(f"[WARN] {df_name_for_log}: 缺少这些方法(行)，将跳过: {missing}", file=sys.stderr)
        df2 = df2.reindex(index=[r for r in rows if r in df2.index])
    if cols:
        missing_c = [c for c in cols if c not in df2.columns]
        if missing_c:
            print(f"[WARN] {df_name_for_log}: 缺少这些指标(列)，将跳过: {missing_c}", file=sys.stderr)
        df2 = df2.reindex(columns=[c for c in cols if c in df2.columns])
    return df2

# ---------- 主程序 ----------
def main():
    ap = argparse.ArgumentParser("汇总 ./<root>/*/evalue/all_results.csv（可指定行/列且自定义顺序）")
    ap.add_argument('--root',   type=str, default='./data/vertecol/vertecol_interval40', help='根目录（包含各 case 子目录）')
    ap.add_argument('--outdir', type=str, default='./data/vertecol/vertecol_interval40', help='输出目录')
    ap.add_argument('--decimals', type=int, default=6)
    ap.add_argument('--style', type=str, default='pm', choices=['pm','paren','median_iqr'])

    ap.add_argument('--normalize-stem', type=int, default=1)
    ap.add_argument('--strategy', type=str, default='first')
    ap.add_argument('--metrics', type=str, default='')  # 留空=自动挑数值列
    ap.add_argument('--exclude', type=str, default='')
    ap.add_argument('--strip-mean-suffix', type=int, default=1)

    # 只留这些方法(行)并按顺序
    ap.add_argument('--row-order', type=str, default='DiGS,StEiK,NP_edge,neuraltps,sdf_full,sdf_e_full,sdf_e_n_full,sdf_e_j_n_full,sdf_e_io_n_full,sdf_e_io_j_n_full',
                        help='只保留并按此顺序输出的方法(行)，逗号分隔；也可用 --row-order-file')
    # 只留这些指标(列)并按顺序（按基础名，如 cd_l1、dice2d；默认取 mean）
    ap.add_argument('--col-order', type=str, default='cd_l1,cd_l2,hd95,hd,nc,curv_kde0,dice2d,dice3d',
                        help='只保留并按此顺序输出的指标(列)，逗号分隔；也可用 --col-order-file')

    ap.add_argument('--xlsx', action='store_true')
    args = ap.parse_args()

    root = Path(args.root); outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # === 新增：基于 --root 生成文件名前缀，并封装输出路径 ===
    root_tag = root.resolve().name  # --root 的最后一级目录名
    def outpath(filename: str) -> Path:
        return outdir / f"{root_tag}_{filename}"

    # 1) 收集所有 all_results.csv
    rows = []
    for sub in sorted(root.glob('*')):
        if not sub.is_dir(): continue
        csv_path = sub / 'evalue' / 'all_results.csv'
        if not csv_path.is_file(): continue
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"[WARN] 读取失败 {csv_path}: {e}", file=sys.stderr)
            continue
        if 'stem' not in df.columns:
            print(f"[WARN] 缺少 'stem' 列，跳过 {csv_path}", file=sys.stderr)
            continue
        df = df.copy()
        df['case'] = sub.name
        rows.append(df)
    if not rows:
        print(f"[ERROR] 在 {root} 下没有找到任何 all_results.csv", file=sys.stderr)
        sys.exit(2)
    all_df = pd.concat(rows, ignore_index=True)

    # 2) method
    all_df['method'] = (all_df['stem'].astype(str).map(normalize_stem)
                        if int(args.normalize_stem)==1 else all_df['stem'].astype(str))

    # 3) 每 (case, method) 一行
    kept = []
    for (case, method), g in all_df.groupby(['case','method'], sort=False):
        kept.append(select_one_per_case_method(g, args.strategy))
    kept_df = pd.DataFrame(kept).reset_index(drop=True)

    # 4) 去 *_mean 后缀（便于挑列）
    kept_df = maybe_strip_mean_suffix(kept_df, strip=bool(args.strip_mean_suffix))

    # 5) 选指标列
    exclude = {c.strip() for c in args.exclude.split(',') if c.strip()}
    if args.metrics.strip():
        metrics = parse_list_arg(args.metrics)
    else:
        metrics = [c for c in kept_df.columns if (c not in exclude and is_numeric_series(c, kept_df[c]))]
    for m in metrics:
        kept_df[m] = pd.to_numeric(kept_df[m], errors='coerce')

    # 6) 跨 case 聚合
    g = kept_df.groupby('method', sort=False)
    mean_df   = g[metrics].mean(numeric_only=True)
    std_df    = g[metrics].std(ddof=1, numeric_only=True)
    median_df = g[metrics].median(numeric_only=True)
    q1_df     = g[metrics].quantile(0.25, numeric_only=True)
    q3_df     = g[metrics].quantile(0.75, numeric_only=True)
    counts    = g.size().rename('n_cases')

    # 7) 全量数值版（MultiIndex: (metric, mean/std)）
    pairs = []
    for m in metrics:
        pairs.append((m, 'mean')); pairs.append((m, 'std'))
    stacked = pd.DataFrame(index=mean_df.index, columns=pd.MultiIndex.from_tuples(pairs))
    for m in metrics:
        stacked[(m, 'mean')] = mean_df[m]
        stacked[(m, 'std')]  = std_df[m]
    stacked.sort_index(axis=1, level=0, inplace=True)
    stacked.to_csv(outpath('summary_stats_mean_std.csv'), encoding='utf-8-sig')

    # 8) 字符版（全量）
    if args.style == 'median_iqr':
        formatted = pd.DataFrame(index=median_df.index)
        for m in metrics:
            formatted[m] = [
                format_value_median_iqr(median_df.loc[idx, m],
                                        q1_df.loc[idx, m], q3_df.loc[idx, m],
                                        decimals=args.decimals)
                for idx in median_df.index
            ]
        formatted.to_csv(outpath('summary_formatted_median_iqr.csv'), encoding='utf-8-sig')
        formatted_suffix = 'median_iqr'
    else:
        formatted = pd.DataFrame(index=mean_df.index)
        for m in metrics:
            formatted[m] = [
                format_value(mean_df.loc[idx, m], std_df.loc[idx, m],
                             style=args.style, decimals=args.decimals)
                for idx in mean_df.index
            ]
        formatted_suffix = 'pm' if args.style == 'pm' else 'paren'
        formatted.to_csv(outpath(f'summary_formatted_{formatted_suffix}.csv'), encoding='utf-8-sig')

    # 9) 参与 case 数
    counts.to_csv(outpath('cases_per_method.csv'), header=True, encoding='utf-8-sig')

    # 10) 选择版（行/列白名单 + 顺序）
    row_order = parse_list_arg(args.row_order)
    col_order = parse_list_arg(args.col_order)

    if row_order or col_order:
        # —— 数值：只导出“均值”的选择版（避免重复列问题）——
        means_selected = apply_selection_order(mean_df, row_order, col_order, 'summary_means')
        means_selected.to_csv(outpath('summary_means_selected.csv'), encoding='utf-8-sig')

        # —— 字符：同样按白名单筛选 —— 
        formatted_selected = apply_selection_order(formatted, row_order, col_order,
                                                   f'summary_formatted_{formatted_suffix}')
        formatted_selected.to_csv(outpath(f'summary_formatted_{formatted_suffix}_selected.csv'),
                                  encoding='utf-8-sig')

    # 11) 可选 XLSX
    if args.xlsx:
        xlsx_path = outpath('summary.xlsx')
        with pd.ExcelWriter(xlsx_path, engine='xlsxwriter') as w:
            kept_df.to_excel(w, sheet_name='raw_selected', index=False)
            mean_df.to_excel(w, sheet_name='mean')
            std_df.to_excel(w, sheet_name='std')
            median_df.to_excel(w, sheet_name='median')
            q1_df.to_excel(w, sheet_name='q1')
            q3_df.to_excel(w, sheet_name='q3')
            counts.to_excel(w, sheet_name='n_cases')
            # 选择版（如有）
            if row_order or col_order:
                means_selected.to_excel(w, sheet_name='means_selected')

    print(f"[OK] 汇总完成，输出在: {outdir}（文件名前缀：{root_tag}_）")

if __name__ == '__main__':
    main()
