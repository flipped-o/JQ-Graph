from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator


FIG6_XLSX = r"F:\Mechanical_arm\Ablation\weight+results\results\Sample\Sample.xlsx"
FIG7_XLSX = r"F:\Mechanical_arm\Ablation\weight+results\results\Frame\Frame.xlsx"
OUTPUT_DIR = Path(__file__).resolve().parent / "fig_outputs"


def setup_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Times New Roman"],
            "mathtext.fontset": "stix",
            "axes.unicode_minus": False,
            "axes.linewidth": 1.6,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.size": 6,
            "ytick.major.size": 6,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "xtick.minor.size": 3.5,
            "ytick.minor.size": 3.5,
            "xtick.minor.width": 1.0,
            "ytick.minor.width": 1.0,
            "legend.frameon": True,
            "legend.fancybox": False,
        }
    )


def _normalize_2d(value):
    if value is None:
        return []
    if not isinstance(value, tuple):
        return [[value]]
    if len(value) == 0:
        return []
    if not isinstance(value[0], tuple):
        return [list(value)]
    return [list(row) for row in value]


def _to_numeric(series: pd.Series) -> pd.Series:
    return pd.to_numeric(
        series.astype(str).str.replace(",", "", regex=False).str.strip(),
        errors="coerce",
    )


def read_excel_first_sheet(path: str | os.PathLike) -> pd.DataFrame:
    path = str(path)
    if not os.path.exists(path):
        raise FileNotFoundError(f"Excel file not found: {path}")

    import win32com.client  # type: ignore

    excel = win32com.client.DispatchEx("Excel.Application")
    excel.Visible = False
    excel.DisplayAlerts = False
    wb = None
    try:
        wb = excel.Workbooks.Open(Filename=path, ReadOnly=True)
        ws = wb.Sheets(1)
        data = _normalize_2d(ws.UsedRange.Value)
        if not data:
            return pd.DataFrame()

        header = [f"col{i+1}" if v is None else str(v).strip() for i, v in enumerate(data[0])]
        rows = [list(row) for row in data[1:] if any(v is not None and str(v).strip() != "" for v in row)]
        df = pd.DataFrame(rows, columns=header)
        for c in df.columns:
            df[c] = _to_numeric(df[c])
        return df
    finally:
        if wb is not None:
            wb.Close(SaveChanges=False)
        excel.Quit()


def infer_columns(df: pd.DataFrame):
    cols = list(df.columns)
    if len(cols) < 3:
        raise ValueError("Need at least 3 columns: x, MPJPE, Time.")

    lower = {str(c).strip().lower(): c for c in cols}

    x_candidates = [
        "sample size",
        "frame",
        "x",
        "sample",
        "samples",
        "iteration",
        "index",
    ]
    y1_candidates = ["mpjpe", "mpjpe (mm)", "error", "left"]
    y2_candidates = ["time", "time (hours)", "hours", "right"]

    x_col = next((lower[c] for c in x_candidates if c in lower), cols[0])
    rest = [c for c in cols if c != x_col]
    y1_col = next((lower[c] for c in y1_candidates if c in lower), rest[0])
    rest2 = [c for c in rest if c != y1_col]
    y2_col = next((lower[c] for c in y2_candidates if c in lower), rest2[0])
    return x_col, y1_col, y2_col


def style_axes_common(ax, ax2):
    for spine in ax.spines.values():
        spine.set_linewidth(1.6)
        spine.set_color("black")
    ax2.spines["right"].set_linewidth(1.6)
    ax2.spines["right"].set_color("black")
    ax2.spines["left"].set_visible(False)
    ax2.spines["top"].set_visible(False)
    ax2.spines["bottom"].set_visible(False)

    ax.tick_params(axis="both", which="major", direction="in", length=6, width=1.4, labelsize=16)
    ax.tick_params(axis="both", which="minor", direction="in", length=3.5, width=1.0)
    ax2.tick_params(axis="y", which="major", direction="in", length=6, width=1.4, labelsize=16)
    ax2.tick_params(axis="y", which="minor", direction="in", length=3.5, width=1.0)
    ax2.tick_params(axis="x", bottom=False, top=False, labelbottom=False)

    ax.grid(False)
    ax2.grid(False)


def plot_sample_size(fig6_df: pd.DataFrame, out_path: Path) -> None:
    x_col, y1_col, y2_col = infer_columns(fig6_df)
    df = fig6_df[[x_col, y1_col, y2_col]].copy()
    df[x_col] = _to_numeric(df[x_col])
    df[y1_col] = _to_numeric(df[y1_col])
    df[y2_col] = _to_numeric(df[y2_col])
    df = df.dropna().sort_values(x_col)

    x = df[x_col].to_numpy()
    y1 = df[y1_col].to_numpy()
    y2 = df[y2_col].to_numpy()

    fig, ax = plt.subplots(figsize=(8.1, 6.25))
    ax2 = ax.twinx()
    fig.subplots_adjust(left=0.11, right=0.90, bottom=0.15, top=0.97)

    line1, = ax.plot(
        x,
        y1,
        color="#0070C0",
        marker="o",
        markersize=6.2,
        linewidth=1.0,
        markerfacecolor="#0070C0",
        markeredgecolor="#0070C0",
        label="MPJPE",
    )
    line2, = ax2.plot(
        x,
        y2,
        color="#FF4040",
        marker="s",
        markersize=6.0,
        linewidth=1.0,
        markerfacecolor="#FF4040",
        markeredgecolor="#FF4040",
        label="Time",
    )

    if len(x) > 0:
        ax.vlines(x[0], 0, 5.5, colors="black", linestyles=":", linewidth=2.0)

    ax.set_xlim(500, 51000)
    ax.set_ylim(0, 60)
    ax2.set_ylim(0, 105)

    ax.set_xticks([1000, 10000, 20000, 30000, 40000, 50000])
    ax.set_yticks(np.arange(0, 61, 10))
    ax2.set_yticks(np.arange(0, 101, 10))

    ax.xaxis.set_minor_locator(MultipleLocator(5000))
    ax.yaxis.set_minor_locator(MultipleLocator(5))
    ax2.yaxis.set_minor_locator(MultipleLocator(5))

    ax.set_xlabel("Sample Size", fontsize=20, labelpad=14)
    ax.set_ylabel("MPJPE (mm)", fontsize=20, labelpad=12)
    ax2.set_ylabel("Time (Hours)", fontsize=20, labelpad=14)

    style_axes_common(ax, ax2)

    ax.legend(
        handles=[line1, line2],
        labels=["MPJPE", "Time"],
        loc="upper right",
        bbox_to_anchor=(0.965, 0.985),
        fontsize=13,
        framealpha=1.0,
        facecolor="white",
        edgecolor="0.5",
        borderpad=0.35,
        handlelength=2.2,
        handletextpad=0.4,
        labelspacing=0.25,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600, format="tiff")
    plt.close(fig)


def plot_frame(fig7_df: pd.DataFrame, out_path: Path) -> None:
    x_col, y1_col, y2_col = infer_columns(fig7_df)
    df = fig7_df[[x_col, y1_col, y2_col]].copy()
    df[x_col] = _to_numeric(df[x_col])
    df[y1_col] = _to_numeric(df[y1_col])
    df[y2_col] = _to_numeric(df[y2_col])
    df = df.dropna().sort_values(x_col)

    x = df[x_col].to_numpy()
    y1 = df[y1_col].to_numpy()
    y2 = df[y2_col].to_numpy()

    fig, ax = plt.subplots(figsize=(8.1, 6.25))
    ax2 = ax.twinx()
    fig.subplots_adjust(left=0.11, right=0.90, bottom=0.15, top=0.97)

    line1, = ax.plot(
        x,
        y1,
        color="#0070C0",
        marker="o",
        markersize=6.2,
        linewidth=1.0,
        markerfacecolor="#0070C0",
        markeredgecolor="#0070C0",
        label="MPJPE",
    )
    line2, = ax2.plot(
        x,
        y2,
        color="#FF4040",
        marker="s",
        markersize=6.0,
        linewidth=1.0,
        markerfacecolor="#FF4040",
        markeredgecolor="#FF4040",
        label="Time",
    )

    ax.set_xlim(1, 13)
    ax.set_ylim(10, 30)
    ax2.set_ylim(0, 60)

    ax.set_xticks([1, 2, 4, 6, 8, 10, 12, 13])
    ax.set_yticks(np.arange(10, 31, 2))
    ax2.set_yticks(np.arange(0, 61, 10))

    ax.xaxis.set_minor_locator(MultipleLocator(1))
    ax.yaxis.set_minor_locator(MultipleLocator(1))
    ax2.yaxis.set_minor_locator(MultipleLocator(5))

    ax.set_xlabel("Frame", fontsize=20, labelpad=14)
    ax.set_ylabel("MPJPE (mm)", fontsize=20, labelpad=12)
    ax2.set_ylabel("Time (Hours)", fontsize=20, labelpad=14)

    style_axes_common(ax, ax2)

    ax.legend(
        handles=[line1, line2],
        labels=["MPJPE", "Time"],
        loc="upper right",
        bbox_to_anchor=(0.965, 0.985),
        fontsize=13,
        framealpha=1.0,
        facecolor="white",
        edgecolor="0.5",
        borderpad=0.35,
        handlelength=2.2,
        handletextpad=0.4,
        labelspacing=0.25,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=600, format="tiff")
    plt.close(fig)


def main() -> None:
    setup_style()

    fig6_df = read_excel_first_sheet(FIG6_XLSX)
    fig7_df = read_excel_first_sheet(FIG7_XLSX)

    plot_sample_size(fig6_df, OUTPUT_DIR / "Figure_6.tif")
    plot_frame(fig7_df, OUTPUT_DIR / "Figure_7.tif")

    print("Done.")
    print(f"Saved to: {OUTPUT_DIR}")
    print("Saved: Figure_6.tif")
    print("Saved: Figure_7.tif")


if __name__ == "__main__":
    main()
