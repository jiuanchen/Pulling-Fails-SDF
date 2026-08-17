#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Plot metrics vs interval from multiple summary CSV files (paper style).

Key decisions:
- label_map is the ONLY whitelist + order + legend display name.
- legend is placed inside an extended x-range blank area on the right (no overlap with curves).
- parse "mean ± std" or single float
- one figure per metric; export PDF + PNG.

Example label_map.json (your case):
{
  "StEiK": "StEiK",
  "NP_edge": "NeuralPull",
  "neuraltps": "NeuralTPS",
  "sdf_full": "FUNSR",
  "sdf_e_io_j_n_full": "Ours"
}
"""

import argparse
import json
import re
import glob
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


PM_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?:±|\+/-)\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*$"
)


DEFAULT_LABEL_MAP = {
    "StEiK": "StEiK",
    "NP_edge": "NeuralPull",
    "neuraltps": "NeuralTPS",
    "sdf_full": "FUNSR",
    "sdf_e_io_j_n_full": "Ours"
}


def parse_pm(x) -> Tuple[float, float]:
    """Parse 'mean ± std' or 'mean'. Return (mean, std[nan if absent])."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return (np.nan, np.nan)
    s = str(x).strip()
    if s == "" or s.lower() in {"nan", "none"}:
        return (np.nan, np.nan)
    m = PM_RE.match(s)
    if m:
        return (float(m.group(1)), float(m.group(2)))
    try:
        return (float(s), np.nan)
    except ValueError:
        return (np.nan, np.nan)


def infer_interval_from_path(p: Path) -> Optional[int]:
    """Infer interval from path containing 'intervalXX'."""
    s = str(p)
    m = re.search(r"interval\s*[_-]?\s*(\d+)", s, flags=re.IGNORECASE)
    return int(m.group(1)) if m else None


def expand_inputs(items: List[str]) -> List[Path]:
    """Expand a list of paths or glob patterns into existing file paths."""
    out: List[Path] = []
    for item in items:
        if any(ch in item for ch in ["*", "?", "["]):
            out.extend([Path(x) for x in sorted(glob.glob(item))])
        else:
            out.append(Path(item))
    out = [p for p in out if p.exists()]
    # de-dup
    uniq, seen = [], set()
    for p in out:
        s = str(p.resolve())
        if s not in seen:
            uniq.append(p)
            seen.add(s)
    return uniq


def load_json(path: Optional[str]) -> Dict:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def setup_paper_style(tick_fontsize: float, label_fontsize: float, title_fontsize: float):
    plt.rcParams.update({
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
        "grid.alpha": 0.25,
        "font.size": tick_fontsize,
        "axes.labelsize": label_fontsize,
        "axes.titlesize": title_fontsize,
        "xtick.labelsize": tick_fontsize,
        "ytick.labelsize": tick_fontsize,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    })


def metric_pretty_name(metric: str, pretty_map: Dict[str, str], add_arrows: bool) -> str:
    if metric in pretty_map:
        return pretty_map[metric]
    if not add_arrows:
        return metric
    lower_better = {"cd_l1", "cd_l2", "hd95", "hd", "curv_kde0"}
    higher_better = {"nc", "dice2d", "dice3d"}
    if metric in lower_better:
        return f"{metric} ↓"
    if metric in higher_better:
        return f"{metric} ↑"
    return metric


def read_one_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if "method" not in df.columns:
        raise ValueError(f"Missing 'method' column in {csv_path}")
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
            rows.append({"interval": interval, "method": method, "metric": met, "mean": mean, "std": std})
    return pd.DataFrame(rows)


def compute_xpad(dx: float, n_methods: int, min_ratio: float, per_method: float, max_ratio: float) -> float:
    """
    Reserve blank x-range on the right for legend.
    dx: data span (xmax-xmin)
    ratios are relative to dx.
    """
    ratio = max(min_ratio, per_method * n_methods)
    ratio = min(max_ratio, ratio)
    return dx * ratio


def plot_one_metric(
    long_df: pd.DataFrame,
    metric: str,
    outdir: Path,
    label_map: Dict[str, str],          # whitelist + order + legend label
    pretty_metric_map: Dict[str, str],
    style: str,
    add_arrows: bool,
    use_error_band: bool,
    band_alpha: float,
    marker: str,
    linewidth: float,
    markersize: float,
    figsize: Tuple[float, float],
    dpi: int,
    # fonts
    legend_fontsize: float,
    tick_fontsize: float,
    label_fontsize: float,
    title_fontsize: float,
    # legend placement control (x-axis extension)
    xpad_min_ratio: float,
    xpad_per_method: float,
    xpad_max_ratio: float,
    legend_loc: str,  # "upper_left" or "center_left"
):
    sub = long_df[long_df["metric"] == metric].copy()
    sub = sub.dropna(subset=["mean"])
    if sub.empty:
        return

    # label_map keys decide whitelist & order
    present = set(sub["method"].unique().tolist())
    methods = [m for m in label_map.keys() if m in present]
    if not methods:
        return

    intervals = sorted(sub["interval"].unique().tolist())
    xmin, xmax = min(intervals), max(intervals)
    dx = max(xmax - xmin, 1e-6)

    if style == "paper":
        setup_paper_style(tick_fontsize, label_fontsize, title_fontsize)

    fig, ax = plt.subplots(figsize=figsize)

    # plot in label_map order => stable color cycle across metrics
    for m in methods:
        ms = sub[sub["method"] == m].sort_values("interval")
        x = ms["interval"].to_numpy()
        y = ms["mean"].to_numpy()
        ystd = ms["std"].to_numpy()

        ax.plot(
            x, y,
            marker=marker,
            linewidth=linewidth,
            markersize=markersize,
            label=label_map.get(m, m),
        )

        if use_error_band and np.isfinite(ystd).any():
            mask = np.isfinite(ystd)
            ax.fill_between(
                x[mask],
                (y[mask] - ystd[mask]),
                (y[mask] + ystd[mask]),
                alpha=band_alpha,
                linewidth=0,
            )

    ax.set_xlabel("Interval")
    ax.set_ylabel(metric_pretty_name(metric, pretty_metric_map, add_arrows))
    ax.set_xticks(intervals)

    # grid: keep ONLY y-grid (avoid weird vertical lines in the blank legend area)
    ax.grid(False)
    ax.grid(axis="y", alpha=0.25)

    # extend xlim to create blank area for legend
    xpad = compute_xpad(dx, len(methods), xpad_min_ratio, xpad_per_method, xpad_max_ratio)
    ax.set_xlim(xmin, xmax + xpad)
    ax.set_xticks(intervals)  # still show only real ticks

    # place legend inside the blank area using data coordinates
    ymin, ymax = ax.get_ylim()
    x_anchor = xmax + 0.04 * xpad
    if legend_loc == "center_left":
        y_anchor = ymin + 0.5 * (ymax - ymin)
        loc = "center left"
    else:
        y_anchor = ymax - 0.02 * (ymax - ymin)
        loc = "upper left"

    ax.legend(
        loc=loc,
        bbox_to_anchor=(x_anchor, y_anchor),
        bbox_transform=ax.transData,     # crucial: interpret anchor in data coords
        fontsize=legend_fontsize,
        handlelength=2.0,
        labelspacing=0.35,
        handletextpad=0.6,
        borderpad=0.2,
    )

    fig.tight_layout()

    outdir.mkdir(parents=True, exist_ok=True)
    pdf_path = outdir / f"{metric}.pdf"
    png_path = outdir / f"{metric}.png"

    # bbox_inches='tight' to ensure nothing gets clipped
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--csv", nargs="+", default=['./data/vertecol/vertecol_interval20/vertecol_interval20_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval25/vertecol_interval25_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval30/vertecol_interval30_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval35/vertecol_interval35_summary_formatted_pm_selected.csv',
                                                 './data/vertecol/vertecol_interval40/vertecol_interval40_summary_formatted_pm_selected.csv'],
                    help="CSV paths or glob patterns (quote them). e.g. '/.../vertecol_interval*/...selected.csv'")
    ap.add_argument("--outdir", default='./viz/interval_viz_res', help="Output directory for figures")
    
    # labelmap: either provide a file or use default mapping
    ap.add_argument("--label-map", default='./viz/interval_labelmap.json',
                    help="JSON file mapping method->legend label. Keys decide whitelist+order.")
    ap.add_argument("--pretty-metric-map", default=None,
                    help="JSON file mapping metric->pretty y-label (optional).")

    ap.add_argument("--metrics", default=None,
                    help="Comma-separated metrics to plot. Default: all columns except method/interval.")
    ap.add_argument("--style", default="paper", choices=["paper", "default"])
    ap.add_argument("--no-band", action="store_true")
    ap.add_argument("--band-alpha", type=float, default=0.15)

    ap.add_argument("--marker", default="o")
    ap.add_argument("--linewidth", type=float, default=1.8)
    ap.add_argument("--markersize", type=float, default=4.0)

    ap.add_argument("--fig-w", type=float, default=5.0, help="Wider helps when legend area is needed.")
    ap.add_argument("--fig-h", type=float, default=2.8)
    ap.add_argument("--dpi", type=int, default=300)

    ap.add_argument("--legend-fontsize", type=float, default=9)
    ap.add_argument("--tick-fontsize", type=float, default=9)
    ap.add_argument("--label-fontsize", type=float, default=11)
    ap.add_argument("--title-fontsize", type=float, default=11)
    ap.add_argument("--add-arrows", action="store_true")

    # x-axis extension for legend area
    ap.add_argument("--xpad-min-ratio", type=float, default=0.35)
    ap.add_argument("--xpad-per-method", type=float, default=0.08)
    ap.add_argument("--xpad-max-ratio", type=float, default=1.20)
    ap.add_argument("--legend-loc", choices=["upper_left", "center_left"], default="upper_left")

    args = ap.parse_args()

    csv_paths = expand_inputs(args.csv)
    if not csv_paths:
        raise FileNotFoundError("No CSV files found from --csv inputs.")

    # load maps
    label_map = load_json(args.label_map) if args.label_map else DEFAULT_LABEL_MAP
    if not isinstance(label_map, dict) or len(label_map) == 0:
        raise ValueError("label_map must be a non-empty dict.")

    pretty_metric_map = load_json(args.pretty_metric_map) if args.pretty_metric_map else {}

    # read all CSV
    wide = pd.concat([read_one_csv(p) for p in csv_paths], ignore_index=True)

    # metrics
    exclude_cols = {"method", "interval"}
    all_metrics = [c for c in wide.columns if c not in exclude_cols]

    if args.metrics:
        req = [x.strip() for x in args.metrics.split(",") if x.strip()]
        metrics = [m for m in req if m in all_metrics]
        if not metrics:
            raise ValueError(f"--metrics not matched. Available: {all_metrics}")
    else:
        metrics = all_metrics

    long_df = to_long(wide, metrics)

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    for met in metrics:
        plot_one_metric(
            long_df=long_df,
            metric=met,
            outdir=outdir,
            label_map=label_map,
            pretty_metric_map=pretty_metric_map,
            style=args.style,
            add_arrows=args.add_arrows,
            use_error_band=(not args.no_band),
            band_alpha=args.band_alpha,
            marker=args.marker,
            linewidth=args.linewidth,
            markersize=args.markersize,
            figsize=(args.fig_w, args.fig_h),
            dpi=args.dpi,
            legend_fontsize=args.legend_fontsize,
            tick_fontsize=args.tick_fontsize,
            label_fontsize=args.label_fontsize,
            title_fontsize=args.title_fontsize,
            xpad_min_ratio=args.xpad_min_ratio,
            xpad_per_method=args.xpad_per_method,
            xpad_max_ratio=args.xpad_max_ratio,
            legend_loc=args.legend_loc,
        )

    long_df.to_csv(outdir / "merged_long.csv", index=False)
    print(f"Done. Figures saved to: {outdir}")


if __name__ == "__main__":
    main()
