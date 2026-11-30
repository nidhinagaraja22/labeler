"""Turn the result files in eval/results/ into figures for the report.

    python eval/plot.py

Each figure is skipped if its result file isn't there yet. For the effort
figure, save the app's numbers first:

    curl http://localhost:8000/api/stats > eval/results/effort.json
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS, ROOT

# Colours checked to stay distinguishable under the common forms of colour
# blindness. Each series is also labelled, so colour is never the only cue.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"

plt.rcParams.update(
    {
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "font.size": 10,
        "text.color": INK,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": GRID,
        "axes.axisbelow": True,
        "legend.frameon": False,
    }
)


def load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text()) if path.exists() else None


def finish(fig, ax, title: str, name: str):
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", pad=12)
    ax.tick_params(length=0)
    fig.tight_layout()
    path = RESULTS / name
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT.parent)}")


def line(ax, x, y, color, label, other=None, second=False):
    """other: the values of a second line on the same axes, if there is one."""
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
    # value at the first and last point only; the axis covers the rest.
    # At each of those points the lower line gets its number underneath, so the
    # two numbers don't collide even where the lines cross.
    for i in {0, len(x) - 1}:
        below = other is not None and (y[i] < other[i] or (y[i] == other[i] and second))
        ax.annotate(f"{y[i]:.2f}", (x[i], y[i]), textcoords="offset points",
                    xytext=(0, -16 if below else 9), ha="center", color=INK, fontsize=9)
    ax.margins(x=0.08)


def grouped_bars(ax, groups, series, fmt="%.2f"):
    """series: (label, values, colour). A missing value (None) leaves a gap."""
    width = 0.8 / len(series)
    for k, (label, values, color) in enumerate(series):
        offset = (k - (len(series) - 1) / 2) * width
        xs = [i + offset for i, v in enumerate(values) if v is not None]
        vs = [v for v in values if v is not None]
        # a hair narrower than the slot leaves a thin gap between neighbouring bars
        bars = ax.bar(xs, vs, width * 0.92, color=color, label=label)
        # a backing in the page colour keeps a number readable where a reference line runs through it
        ax.bar_label(bars, fmt=fmt, padding=2, color=INK, fontsize=8,
                     bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 0.6})
    ax.set_xticks(range(len(groups)), groups)


def domains(rows):
    groups = [row["short"] for row in rows]

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    grouped_bars(ax, groups, [
        ("fixed classes (YOLO11n)", [row["stock"]["mAP50"] for row in rows], BLUE),
        ("label names only (YOLOE)", [row["yoloe"]["mAP50"] for row in rows], ORANGE),
    ])
    ax.set_ylabel("mAP@0.5")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper right")
    finish(fig, ax, "Detection with no training, per image domain", "domains_detection.png")

    fig, ax = plt.subplots(figsize=(7.6, 4.2))
    grouped_bars(ax, groups, [
        ("default threshold 0.25", [row["yoloe"]["actions_per_object"] for row in rows], BLUE),
        ("best threshold (optimistic)", [row["yoloe"]["actions_per_object_best_conf"] for row in rows], ORANGE),
    ])
    # with bars reaching the line, the note goes in the legend rather than on the plot
    ax.axhline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)), label="by hand: 1 action per object")
    ax.set_ylabel("corrections per object (simulated)")
    ax.set_ylim(0, max(1.3, max(row["yoloe"]["actions_per_object"] for row in rows) * 1.15))
    ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.12))
    finish(fig, ax, "Effort left after open-vocabulary pre-labels", "domains_effort.png")

    masked = [row for row in rows if row.get("sam")]
    if masked:
        fig, ax = plt.subplots(figsize=(6.4, 4))
        grouped_bars(ax, [row["short"] for row in masked], [
            ("1 click", [row["sam"]["polygon_iou_by_click"][0] for row in masked], BLUE),
            (f"{len(masked[0]['sam']['polygon_iou_by_click'])} clicks",
             [row["sam"]["polygon_iou_by_click"][-1] for row in masked], ORANGE),
            ("box", [row["sam"]["box_polygon_iou"] for row in masked], AQUA),
        ])
        ax.set_ylabel("mean IoU of the stored polygon")
        ax.set_ylim(0, 1.12)
        ax.legend(loc="upper center", ncols=3, bbox_to_anchor=(0.5, -0.12))
        finish(fig, ax, "Click-to-segment quality, per image domain", "domains_sam.png")


def sam_clicks(data):
    rows = data["by_click"]
    clicks = [r["clicks"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    iou = [r["polygon_iou_mean"] for r in rows]
    share = [r["share_polygon_iou_over_0.75"] for r in rows]
    line(ax, clicks, iou, BLUE, "mean IoU of the stored polygon", other=share)
    line(ax, clicks, share, ORANGE, "share of objects with IoU ≥ 0.75", other=iou, second=True)
    box = data.get("box_prompt")
    if box:
        ax.axhline(box["polygon_iou_mean"], color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
        ax.annotate(f"box drawn around the object: mean IoU {box['polygon_iou_mean']:.2f}",
                    (clicks[0], box["polygon_iou_mean"]), textcoords="offset points",
                    xytext=(0, 5), color=MUTED, fontsize=9)
    ax.set_xticks(clicks)
    ax.set_xlabel("clicks on the object")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    key = data.get("dataset", "coco")
    finish(fig, ax, f"Click-to-segment quality ({data['instances']} {key} objects)", f"sam_clicks_{key}.png")


def effort(data):
    manual, assisted = data["comparison"]["manual"], data["comparison"]["assisted"]
    if not manual["images"] or not assisted["images"]:
        print("effort.json has no finished images in both modes, skipping")
        return
    # two measures with different units get a panel each, not a shared axis
    fig, axes = plt.subplots(1, 2, figsize=(6.4, 3.6))
    for ax, key, title in (
        (axes[0], "seconds_per_object", "Seconds per object"),
        (axes[1], "actions_per_object", "Clicks and keys per object"),
    ):
        bars = ax.bar(["manual", "assisted"], [manual[key], assisted[key]], 0.5, color=[BLUE, ORANGE])
        ax.bar_label(bars, fmt="%.1f", padding=2, color=INK)
        ax.set_title(title, loc="left", fontsize=10, fontweight="bold")
        ax.set_ylim(0, max(manual[key], assisted[key]) * 1.2)
        ax.tick_params(length=0)
    fig.tight_layout()
    path = RESULTS / "effort.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path.relative_to(ROOT.parent)}")


if __name__ == "__main__":
    for path in sorted(RESULTS.glob("sam_clicks_*.json")):
        sam_clicks(json.loads(path.read_text()))
    for name, draw in (("domains.json", domains), ("effort.json", effort)):
        data = load(name)
        if data is None:
            print(f"no {name} yet, skipping")
        else:
            draw(data)
