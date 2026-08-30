
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


mpl.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif", "serif"],
    "svg.fonttype": "none",
    "pdf.fonttype": 42,
    "font.size": 12,
    "axes.linewidth": 0.8,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.unicode_minus": False,
})

DATA_DIR = Path(r"64 frame trajectory")
OUT_DIR = Path(__file__).resolve().parent
OUT_STEM = OUT_DIR / "combined_trajectory_and_error_profile_v18"

FILES = {
    "GT": "ground_truth_21joints.csv",
    "CMR": "cmr_predicted_21joints.csv",
    "NVF": "nvf_predicted_21joints.csv",
    "WiLoR": "wilor_predicted_21joints.csv",
    "HaMeR": "hamer_predicted_21joints.csv",
    "MeshGraphormer": "MeshGraphormer_predicted_21joints.csv",
    "Our": "our_predicted_21joints.csv",
}

ORDER_3D = ["GT", "CMR", "NVF", "WiLoR", "HaMeR", "MeshGraphormer", "Our"]
ORDER_HEAT = ["CMR", "NVF", "WiLoR", "HaMeR", "MeshGraphormer", "Our"]

COLORS = {
    "GT": "#111111",
    "CMR": "#35b8c8",
    "NVF": "#f28e2b",
    "WiLoR": "#b695d6",
    "HaMeR": "#2c7fb8",
    "MeshGraphormer": "#4daf4a",
    "Our": "#d73027",
}

LINESTYLES = {
    "GT": "-",
    "CMR": "-",
    "NVF": "-",
    "WiLoR": "-",
    "HaMeR": "-",
    "MeshGraphormer": "-",
    "Our": "-",
}


def load_points(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path).sort_values("frame_id").reset_index(drop=True)
    cols = []
    for j in range(21):
        cols.extend([f"joint_{j:02d}_x", f"joint_{j:02d}_y", f"joint_{j:02d}_z"])
    pts = df[cols].to_numpy(dtype=float).reshape(len(df), 21, 3)
    return df["frame_id"].to_numpy(), pts


frames = None
points = {}
for name, fname in FILES.items():
    f, pts = load_points(DATA_DIR / fname)
    if frames is None:
        frames = f
    points[name] = pts

centroids = {name: pts.mean(axis=1) for name, pts in points.items()}
gt = points["GT"]

position_error = np.vstack([
    np.linalg.norm(points[name] - gt, axis=2).mean(axis=1) * 1000
    for name in ORDER_HEAT
])

gt_motion = gt[1:] - gt[:-1]
motion_error = np.vstack([
    np.linalg.norm((points[name][1:] - points[name][:-1]) - gt_motion, axis=2).mean(axis=1) * 1000
    for name in ORDER_HEAT
])

fig = plt.figure(figsize=(18.5, 8.4), dpi=220)
gs = GridSpec(
    2,
    2,
    figure=fig,
    width_ratios=[1.0, 1.0],
    height_ratios=[1, 1],
    left=0.045,
    right=0.985,
    bottom=0.07,
    top=0.95,
    wspace=0.12,
    hspace=0.42,
)

ax3d = fig.add_subplot(gs[:, 0], projection="3d")
ax3d.text2D(
    0.01,
    0.995,
    "(a) 3D centroid trajectory",
    transform=ax3d.transAxes,
    ha="left",
    va="top",
    fontsize=13,
    fontweight="bold",
    color="#000000",
)

for name in ORDER_3D:
    c = centroids[name]
    lw = 1.2 if name in ["GT", "Our"] else 1.0
    alpha = 0.98 if name in ["GT", "Our"] else 0.84
    ax3d.plot(
        c[:, 0],
        c[:, 1],
        c[:, 2],
        color=COLORS[name],
        linestyle=LINESTYLES[name],
        linewidth=lw,
        alpha=alpha,
        solid_capstyle="round",
    )
    ax3d.scatter(c[0, 0], c[0, 1], c[0, 2], s=28, color=COLORS[name], edgecolor="white", linewidth=0.4)
    ax3d.scatter(c[-1, 0], c[-1, 1], c[-1, 2], s=34, color=COLORS[name], marker="^", edgecolor="white", linewidth=0.4)

all_c = np.vstack(list(centroids.values()))
mins = all_c.min(axis=0)
maxs = all_c.max(axis=0)
pad = (maxs - mins) * 0.16
ax3d.set_xlim(mins[0] - pad[0], maxs[0] + pad[0])
ax3d.set_ylim(mins[1] - pad[1], maxs[1] + pad[1])
ax3d.set_zlim(mins[2] - pad[2] * 0.5, maxs[2] + pad[2] * 0.5)
ax3d.set_xlabel("X", labelpad=7)
ax3d.set_ylabel("Y", labelpad=7)
ax3d.set_zlabel("Z", labelpad=7)
ax3d.xaxis.label.set_color("#000000")
ax3d.yaxis.label.set_color("#000000")
ax3d.zaxis.label.set_color("#000000")
ax3d.view_init(elev=21, azim=-61)
ax3d.tick_params(axis="x", direction="in", length=2.6, width=0.8, pad=1.0, colors="#000000")
ax3d.tick_params(axis="y", direction="in", length=2.6, width=0.8, pad=1.0, colors="#000000")
ax3d.tick_params(axis="z", direction="in", length=2.6, width=0.8, pad=1.0, colors="#000000")
for axis in [ax3d.xaxis, ax3d.yaxis, ax3d.zaxis]:
    axis.pane.set_facecolor((1, 1, 1, 0))
    axis.pane.set_edgecolor("#dddddd")
    axis._axinfo["grid"]["color"] = (0, 0, 0, 0.25)
    axis._axinfo["grid"]["linestyle"] = "--"
    axis._axinfo["grid"]["linewidth"] = 0.65
    axis._axinfo["tick"]["inward_factor"] = 0.0
    axis._axinfo["tick"]["outward_factor"] = 0.25
ax3d.grid(True)


def draw_manual_legend(ax):
    x0 = 0.60
    y0 = 0.77
    dy = 0.032
    line_len = 0.052
    text_x = x0 + 0.067
    legend_box = Rectangle(
        (0.56, 0.50),
        0.28,
        0.31,
        transform=ax.transAxes,
        fill=False,
        edgecolor="#000000",
        linewidth=0.8,
        clip_on=False,
        zorder=0,
    )
    ax.figure.add_artist(legend_box)

    for i, name in enumerate(ORDER_3D):
        y = y0 - i * dy
        line = Line2D(
            [x0, x0 + line_len], [y, y],
            transform=ax.transAxes,
            color=COLORS[name],
            linestyle=LINESTYLES[name],
            linewidth=1.2 if name in ["GT", "Our"] else 1.0,
            clip_on=False,
        )
        ax.add_artist(line)
        ax.text2D(
            text_x,
            y,
            name,
            transform=ax.transAxes,
            va="center",
            ha="left",
            fontsize=10.2,
            color="#000000",
            clip_on=False,
        )

    y_shape = y0 - len(ORDER_3D) * dy
    start_marker = Line2D(
        [x0 + 0.018],
        [y_shape],
        transform=ax.transAxes,
        linestyle="none",
        marker="o",
        markersize=4.3,
        markerfacecolor="#4a4a4a",
        markeredgecolor="#4a4a4a",
        clip_on=False,
    )
    ax.add_artist(start_marker)
    ax.text2D(
        x0 + 0.042,
        y_shape,
        "Start",
        transform=ax.transAxes,
        va="center",
        ha="left",
        fontsize=10.2,
        color="#000000",
        clip_on=False,
    )

    end_marker = Line2D(
        [x0 + 0.115],
        [y_shape],
        transform=ax.transAxes,
        linestyle="none",
        marker="^",
        markersize=4.5,
        markerfacecolor="#4a4a4a",
        markeredgecolor="#4a4a4a",
        clip_on=False,
    )
    ax.add_artist(end_marker)
    ax.text2D(
        x0 + 0.139,
        y_shape,
        "End",
        transform=ax.transAxes,
        va="center",
        ha="left",
        fontsize=10.2,
        color="#000000",
        clip_on=False,
    )


draw_manual_legend(ax3d)


pos_cmap = LinearSegmentedColormap.from_list(
    "pos_error",
    ["#f7fbff", "#cde4ef", "#74add1", "#2166ac", "#542788", "#b4044a"],
)
mot_cmap = LinearSegmentedColormap.from_list(
    "motion_error",
    ["#fff7ec", "#fee8c8", "#fdbb84", "#ef6548", "#b30000", "#5c1a00"],
)


def add_centered_tick_triangles(ax, tick_positions, labels, y_arrow=-0.028, y_text=-0.062):
    ax.set_xticks([])
    ax.tick_params(axis="x", length=0)
    trans = ax.get_xaxis_transform()
    for x, label in zip(tick_positions, labels):
        ax.scatter(
            [x],
            [y_arrow],
            transform=trans,
            marker="^",
            s=24,
            c="#000000",
            linewidths=0,
            clip_on=False,
            zorder=5,
        )
        ax.text(
            x,
            y_text,
            label,
            transform=trans,
            ha="center",
            va="top",
            fontsize=10.6,
            color="#000000",
        )


ax_pos = fig.add_subplot(gs[0, 1])
im_pos = ax_pos.imshow(position_error, aspect="auto", interpolation="nearest", cmap=pos_cmap, vmin=0, vmax=78)
ax_pos.text(
    0.0,
    1.04,
    "(b) Frame-wise trajectory position error",
    transform=ax_pos.transAxes,
    ha="left",
    va="bottom",
    fontsize=14,
    fontweight="bold",
    color="#000000",
)
ax_pos.set_yticks(np.arange(len(ORDER_HEAT)))
ax_pos.set_yticklabels(ORDER_HEAT, color="#000000")
for spine in ax_pos.spines.values():
    spine.set_visible(False)
pos_ticks = np.array([0, 7, 15, 23, 31, 39, 47, 55, 63])
add_centered_tick_triangles(ax_pos, pos_ticks, ["1", "8", "16", "24", "32", "40", "48", "56", "64"])
ax_pos.set_xlabel("Sequence position", labelpad=29, color="#000000")
cbar_pos = fig.colorbar(im_pos, ax=ax_pos, fraction=0.018, pad=0.022)
cbar_pos.set_label("MPJPE (mm)", fontsize=11, color="#000000")
cbar_pos.ax.tick_params(labelsize=10, colors="#000000")
cbar_pos.ax.text(
    0.5,
    1.03,
    "cap 78",
    ha="center",
    va="bottom",
    transform=cbar_pos.ax.transAxes,
    fontsize=9.5,
    color="#000000",
)

ax_mot = fig.add_subplot(gs[1, 1])
im_mot = ax_mot.imshow(motion_error, aspect="auto", interpolation="nearest", cmap=mot_cmap, vmin=0, vmax=35)
ax_mot.text(
    0.0,
    1.04,
    "(c) Frame-to-frame motion error",
    transform=ax_mot.transAxes,
    ha="left",
    va="bottom",
    fontsize=14,
    fontweight="bold",
    color="#000000",
)
ax_mot.set_yticks(np.arange(len(ORDER_HEAT)))
ax_mot.set_yticklabels(ORDER_HEAT, color="#000000")
for spine in ax_mot.spines.values():
    spine.set_visible(False)
mot_ticks = np.array([0, 6, 14, 22, 30, 38, 46, 54, 62])
add_centered_tick_triangles(
    ax_mot,
    mot_ticks,
    ["1-2", "7-8", "15-16", "23-24", "31-32", "39-40", "47-48", "55-56", "63-64"]
)
ax_mot.set_xlabel("Frame transition in sequence", labelpad=29, color="#000000")
cbar_mot = fig.colorbar(im_mot, ax=ax_mot, fraction=0.018, pad=0.022)
cbar_mot.set_label("MPJVE (mm/frame)", fontsize=11, color="#000000")
cbar_mot.ax.tick_params(labelsize=10, colors="#000000")
cbar_mot.ax.text(
    0.5,
    1.03,
    "cap 35",
    ha="center",
    va="bottom",
    transform=cbar_mot.ax.transAxes,
    fontsize=9.5,
    color="#000000",
)

fig.savefig(
    f"{OUT_STEM}.tiff",
    format="tiff",
    dpi=300,
    bbox_inches="tight",
    pad_inches=0.045,
)

plt.close(fig)
