#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot metrics vs interval for multiple methods from multiple summary CSV files.

CSV format example:
method,cd_l1,cd_l2,hd95,hd,nc,curv_kde0,dice2d,dice3d
StEiK,0.016552 ± 0.003863,0.000365 ± 0.000290,...
...

Features:
- Accept many CSV paths (or glob patterns).
- Infer interval from path like ".../vertecol_interval20/..."
- Parse "mean ± std" or single float.
- One figure per metric, multiple lines (methods).
- Error band (mean±std) when std exists.
- Legend label mapping + method order configurable.
- Export PDF + PNG.

"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:±|\+/-)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)


def parse_pm(x) -> Tuple[float, float]:
    """Parse cell like '0.123 ± 0.045' or '0.123'. Return (mean, std[nan if absent])."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return (np.nan, np.nan)
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return (np.nan, np.nan)
    m = PM_RE.match(s)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    # try plain float
    try:
        return (float(s), np.nan)
    except ValueError:
        return (np.nan, np.nan)


def infer_interval_from_path(p: Path) -> Optional[int]:
    """Infer interval integer from path parts like 'vertecol_interval20' or filename containing 'interval20'."""
    s = str(p)
    m = re.search(r"interval\s*[_-]?\s*(\d+)", s, flags=re.IGNORECASE)
    if m:
        return int(m.group(1))
    return None


def load_label_map(path: Optional[str]) -> Dict[str, str]:
    """
    label map: JSON file, e.g.
    {
      "StEiK": "StEiK",
      "NP_edge": "NeuralPull (edge)",
      "neuraltps": "NeuralTPS"
    }
    """
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def read_one_csv(csv_path: Path, interval: Optional[int]) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "method" not in df.columns:
        raise ValueError(f"Missing 'method' column in {csv_path}")
    if interval is None:
        interval = infer_interval_from_path(csv_path)
    if interval is None:
        raise ValueError(f"Cannot infer interval from path: {csv_path}")
    df["interval"] = interval
    return df


def to_long(df: pd.DataFrame, metrics: List[str]) -> pd.DataFrame:
    rows = []
    for _, r in df.iterrows():
        method = str(r["method"])
        interval = int(r["interval"])
        for met in metrics:
            mean, std = parse_pm(r.get(met, np.nan))
            rows.append(
                {"interval": interval, "method": method, "metric": met, "mean": mean, "std": std}
            )
    return pd.DataFrame(rows)


def apply_method_order(methods: List[str], order: Optional[List[str]]) -> List[str]:
    if not order:
        return sorted(methods)
    seen = set()
    out = []
    for m in order:
        if m in methods and m not in seen:
            out.append(m)
            seen.add(m)
    # append remaining
    for m in methods:
        if m not in seen:
            out.append(m)
            seen.add(m)
    return out


def metric_pretty_name(m: str) -> str:
    # You can customize for paper style
    name = m
    # common arrows in label; choose what you like
    lower_better = {"cd_l1", "cd_l2", "hd95", "hd", "curv_kde0"}
    higher_better = {"nc", "dice2d", "dice3d"}
    if m in lower_better:
        name = f"{m} ↓"
    elif m in higher_better:
        name = f"{m} ↑"
    return name


def plot_metric(
    long_df: pd.DataFrame,
    metric: str,
    outdir: Path,
    label_map: Dict[str, str],
    method_order: Optional[List[str]],
    style: str,
    use_error_band: bool,
    marker: str,
    linewidth: float,
    markersize: float,
    legend_ncol: int,
    figsize: Tuple[float, float],
    dpi: int,
):
    sub = long_df[long_df["metric"] == metric].copy()
    sub = sub.dropna(subset=["mean"])
    if sub.empty:
        return

    intervals = sorted(sub["interval"].unique().tolist())
    methods = apply_method_order(sorted(sub["method"].unique().tolist()), method_order)

    # Paper-ish style (no aggressive styling; keep clean)
    if style == "paper":
        plt.rcParams.update({
            "figure.autolayout": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "font.size": 10,
            "axes.labelsize": 10,
            "axes.titlesize": 11,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
        })

    fig, ax = plt.subplots(figsize=figsize)

    # Build stable color assignment from matplotlib default cycle
    prop_cycle = plt.rcParams["axes.prop_cycle"].by_key().get("color", [])
    color_map = {}
    for i, m in enumerate(methods):
        if prop_cycle:
            color_map[m] = prop_cycle[i % len(prop_cycle)]

    for m in methods:
        ms = sub[sub["method"] == m].sort_values("interval")
        x = ms["interval"].to_numpy()
        y = ms["mean"].to_numpy()
        ystd = ms["std"].to_numpy()

        label = label_map.get(m, m)

        ax.plot(
            x, y,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            label=label,
            color=color_map.get(m, None),
        )

        if use_error_band and np.isfinite(ystd).any():
            # only where std exists
            mask = np.isfinite(ystd)
            ax.fill_between(
                x[mask],
                (y[mask] - ystd[mask]),
                (y[mask] + ystd[mask]),
                alpha=0.15,
                color=color_map.get(m, None),
                linewidth=0,
            )

    ax.set_xlabel("Interval")
    ax.set_ylabel(metric_pretty_name(metric))
    ax.set_xticks(intervals)

    # Make legend compact (common paper habit: put outside or top)
    ax.legend(ncol=legend_ncol, loc="best")

    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / f"{metric}.pdf"
    png_path = outdir / f"{metric}.png"
    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=dpi)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=['./data/vertecol/vertecol_interval20/vertecol_interval20_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval25/vertecol_interval25_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval30/vertecol_interval30_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval35/vertecol_interval35_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval40/vertecol_interval40_summary_formatted_pm_selected.csv'],
                    help="CSV paths or glob patterns (quote them). e.g. '/.../vertecol_interval*/...selected.csv'")
    ap.add_argument("--outdir", default='./viz', help="Output directory for figures")
    ap.add_argument("--label-map", default=None, help="JSON file mapping method -> legend label")
    ap.add_argument("--method-order", default=None,
                    help="Comma-separated method order, e.g. 'StEiK,NP_edge,neuraltps,sdf_full'")
    ap.add_argument("--metrics", default=None,
                    help="Comma-separated metrics to plot (default: all except 'method' and 'interval')")
    ap.add_argument("--style", default="paper", choices=["paper", "default"])
    ap.add_argument("--no-band", action="store_true", help="Disable error band even if std exists")
    ap.add_argument("--marker", default="o")
    ap.add_argument("--linewidth", type=float, default=1.8)
    ap.add_argument("--markersize", type=float, default=4.0)
    ap.add_argument("--legend-ncol", type=int, default=1)
    ap.add_argument("--fig-w", type=float, default=3.6, help="Figure width (inch) ~ single-column")
    ap.add_argument("--fig-h", type=float, default=2.7, help="Figure height (inch)")
    ap.add_argument("--dpi", type=int, default=300)
    args = ap.parse_args()

    # expand globs
    paths: List[Path] = []
    for item in args.csv:
        if any(ch in item for ch in ["*", "?", "["]):
            paths.extend([Path(p) for p in sorted(map(str, Path().glob(item)))] )
        else:
            paths.append(Path(item))

    # The above Path().glob doesn't work with absolute patterns well on some setups.
    # So we do a safer glob via pathlib on parent when absolute is used.
    final_paths: List[Path] = []
    for item in args.csv:
        if any(ch in item for ch in ["*", "?", "["]):
            # manual glob
            import glob
            final_paths.extend([Path(p) for p in sorted(glob.glob(item))])
        else:
            final_paths.append(Path(item))

    final_paths = [p for p in final_paths if p.exists()]
    if not final_paths:
        raise FileNotFoundError("No CSV files found from --csv inputs")

    # load all
    wide_list = []
    for p in final_paths:
        interval = infer_interval_from_path(p)
        wide_list.append(read_one_csv(p, interval))
    wide = pd.concat(wide_list, ignore_index=True)

    # choose metrics
    exclude = {"method", "interval"}
    all_metrics = [c for c in wide.columns if c not in exclude]
    metrics = all_metrics
    if args.metrics:
        metrics = [m.strip() for m in args.metrics.split(",") if m.strip() in all_metrics]
        if not metrics:
            raise ValueError(f"--metrics provided but none matched columns. Available: {all_metrics}")

    # long format
    long_df = to_long(wide, metrics)

    # label + order
    label_map = load_label_map(args.label_map)
    method_order = None
    if args.method_order:
        method_order = [m.strip() for m in args.method_order.split(",") if m.strip()]

    outdir = Path(args.outdir)
    for met in metrics:
        plot_metric(
            long_df=long_df,
            metric=met,
            outdir=outdir,
            label_map=label_map,
            method_order=method_order,
            style=args.style,
            use_error_band=(not args.no_band),
            marker=args.marker,
            linewidth=args.linewidth,
            markersize=args.markersize,
            legend_ncol=args.legend_ncol,
            figsize=(args.fig_w, args.fig_h),
            dpi=args.dpi,
        )

    # also export merged table for debugging
    long_df.to_csv(outdir / "merged_long.csv", index=False)
    print(f"Done. Figures saved to: {outdir}")


if __name__ == "__main__":
    main()
