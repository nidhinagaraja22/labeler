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

# Two colours that stay distinguishable under the common forms of colour
# blindness. Each series is also labelled, so colour is never the only cue.
BLUE, ORANGE = "#2a78d6", "#eb6834"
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


def line(ax, x, y, color, label, below=False):
    ax.plot(x, y, color=color, linewidth=2, marker="o", markersize=7,
            markeredgecolor=SURFACE, markeredgewidth=1.5, label=label)
    # value at the first and last point only; the axis covers the rest.
    # The lower of two lines gets its numbers underneath so they don't collide.
    for i in {0, len(x) - 1}:
        ax.annotate(f"{y[i]:.2f}", (x[i], y[i]), textcoords="offset points",
                    xytext=(0, -16 if below else 9), ha="center", color=INK, fontsize=9)
    ax.margins(x=0.08)


def finetune_curve(data):
    runs = data["runs"]
    sizes = [r["train_images"] for r in runs]
    positions = range(len(sizes))  # evenly spaced: the sizes double, the axis shouldn't squash the small ones

    fig, ax = plt.subplots(figsize=(6.4, 4))
    line(ax, positions, [r["mAP50"] for r in runs], BLUE, "mAP@0.5")
    line(ax, positions, [r["mAP50-95"] for r in runs], ORANGE, "mAP@0.5:0.95", below=True)
    ax.set_xticks(positions, ["stock" if n == 0 else str(n) for n in sizes])
    ax.set_xlabel("labelled training images")
    ax.set_ylim(0, 1.05)
    ax.legend(loc="lower right")
    finish(fig, ax, "Detector accuracy on the wildlife test set", "finetune_curve.png")

    fig, ax = plt.subplots(figsize=(6.4, 4))
    line(ax, positions, [r["prelabel"]["actions_per_object"] for r in runs], BLUE, "with pre-labels")
    ax.axhline(1, color=MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.annotate("labelling by hand = 1 action per object", (0, 1), textcoords="offset points",
                xytext=(0, 5), color=MUTED, fontsize=9)
    ax.set_xticks(positions, ["stock" if n == 0 else str(n) for n in sizes])
    ax.set_xlabel("labelled training images")
    ax.set_ylabel("corrections per object (simulated)")
    ax.set_ylim(0, None)
    finish(fig, ax, "Estimated effort left after pre-labelling", "finetune_effort.png")

    # per class, before and after
    first, last = runs[0], runs[-1]
    classes = list(first["per_class_AP50"])
    fig, ax = plt.subplots(figsize=(6.4, 4))
    width = 0.34
    for offset, run, color, label in (
        (-width / 2 - 0.02, first, BLUE, "stock"),
        (width / 2 + 0.02, last, ORANGE, f"fine-tuned on {last['train_images']} images"),
    ):
        values = [run["per_class_AP50"][c] for c in classes]
        bars = ax.bar([i + offset for i in range(len(classes))], values, width, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", padding=2, color=INK, fontsize=9)
    ax.set_xticks(range(len(classes)), classes)
    ax.set_ylabel("AP@0.5")
    ax.set_ylim(0, 1.12)
    ax.legend(loc="upper center", ncols=2, bbox_to_anchor=(0.5, -0.1))
    finish(fig, ax, "Per-class accuracy before and after fine-tuning", "finetune_per_class.png")


def sam_clicks(data):
    rows = data["by_click"]
    clicks = [r["clicks"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4))
    line(ax, clicks, [r["polygon_iou_mean"] for r in rows], BLUE, "mean IoU of the stored polygon")
    line(ax, clicks, [r["share_polygon_iou_over_0.75"] for r in rows], ORANGE,
         "share of objects with IoU ≥ 0.75", below=True)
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
    finish(fig, ax, f"Click-to-segment quality ({data['instances']} COCO objects)", "sam_clicks.png")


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
    for name, draw in (("finetune.json", finetune_curve), ("sam_clicks.json", sam_clicks), ("effort.json", effort)):
        data = load(name)
        if data is None:
            print(f"no {name} yet, skipping")
        else:
            draw(data)
