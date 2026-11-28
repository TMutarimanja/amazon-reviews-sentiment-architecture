"""Make the README charts.

Style follows "Storytelling with Data": one takeaway title per chart, gray for
context, one accent color for the point, no gridlines, direct labels.

The numbers come from final_notebook_executed.ipynb: the matched model
comparison (96k train / 24k validation reviews) and the confusion matrix of
the TF-IDF + linear SVM model on its 100k-review validation split.

Run from the repo root:  python3 scripts/readme_charts.py
"""
from pathlib import Path

import matplotlib.pyplot as plt

OUT = Path("images")
ACCENT, GRAY, LIGHT, INK, INK2 = "#257de0", "#c9c9c9", "#ececec", "#222222", "#6b6b6b"
plt.rcParams.update({
    "font.family": ["Helvetica", "Arial", "DejaVu Sans"],
    "font.size": 11, "text.color": INK,
    "axes.edgecolor": GRAY, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2,
    "figure.facecolor": "white", "axes.facecolor": "white",
})


def header(fig, title, subtitle=None, source=None, sub_y=0.885):
    fig.text(0.02, 0.97, title, fontsize=16, fontweight="bold", va="top")
    if subtitle:
        fig.text(0.02, sub_y, subtitle, fontsize=11.5, color=INK2, va="top")
    if source:
        fig.text(0.02, 0.02, source, fontsize=9, color=INK2)


def clean(ax, keep=()):
    for side in ["top", "right", "left", "bottom"]:
        if side not in keep:
            ax.spines[side].set_visible(False)
    ax.tick_params(length=0)


# 1. Model comparison ---------------------------------------------------------
models = ["Linear SVM\n(simple)", "Neural network", "DistilBERT\n(deep learning)"]
f1 = [0.898, 0.889, 0.884]
seconds = [16, 63, 1310]
time_labels = ["16 seconds", "1 minute", "22 minutes"]
colors = [ACCENT, GRAY, GRAY]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4.6), sharey=True)
fig.subplots_adjust(left=0.17, right=0.95, top=0.7, bottom=0.08, wspace=0.12)
y = [2, 1, 0]
ax1.barh(y, [v * 100 for v in f1], color=colors, height=0.6)
for yi, v, c in zip(y, f1, colors):
    ax1.text(v * 100 + 2, yi, f"{v * 100:.1f}%", va="center", fontsize=12.5,
             fontweight="bold" if c == ACCENT else "normal", color=INK if c == ACCENT else INK2)
ax1.set_xlim(0, 118)
ax1.set_title("Score (F1, higher is better)", loc="left", fontsize=12, fontweight="bold", pad=10)
ax2.barh(y, seconds, color=colors, height=0.6)
for yi, v, lab, c in zip(y, seconds, time_labels, colors):
    ax2.text(v + 25, yi, lab, va="center", fontsize=12.5,
             fontweight="bold" if c == ACCENT else "normal", color=INK if c == ACCENT else INK2)
ax2.set_xlim(0, 1750)
ax2.set_title("Training time (shorter is better)", loc="left", fontsize=12, fontweight="bold", pad=10)
ax1.set_yticks(y, models, fontsize=11.5)
for ax in (ax1, ax2):
    ax.set_xticks([])
    clean(ax)
header(fig, "The simplest model scored highest and trained 82 times faster",
       "Three models tested on the same 120,000 Amazon reviews",
       "96,000 reviews for training, 24,000 for testing.")
fig.savefig(OUT / "model-comparison.png", dpi=150)
plt.close(fig)

# 2. Confusion matrix -----------------------------------------------------------
# rows = true label, columns = predicted label (0 = negative, 1 = positive)
cm = [[44322, 5122], [4342, 46214]]
total = sum(map(sum, cm))

fig, ax = plt.subplots(figsize=(8, 5.6))
fig.subplots_adjust(left=0.26, right=0.95, top=0.7, bottom=0.12)
for r in range(2):
    for c in range(2):
        right = r == c
        ax.add_patch(plt.Rectangle((c, 1 - r), 0.97, 0.97, color=ACCENT if right else LIGHT))
        ax.text(c + 0.485, 1 - r + 0.58, f"{cm[r][c] / total:.0%}", ha="center", va="center",
                fontsize=22, fontweight="bold", color="white" if right else INK)
        ax.text(c + 0.485, 1 - r + 0.33, f"{cm[r][c]:,} reviews", ha="center", va="center",
                fontsize=11, color="white" if right else INK2)
ax.set_xlim(0, 2)
ax.set_ylim(0, 2)
ax.set_xticks([0.485, 1.485], ["Predicted negative", "Predicted positive"], fontsize=11.5)
ax.set_yticks([1.485, 0.485], ["Actually negative", "Actually positive"], fontsize=11.5)
ax.xaxis.tick_top()
clean(ax)
header(fig, "The model labels about 9 in 10 reviews correctly",
       "Blue = correct, gray = mistakes",
       "100,000 reviews held out from training. Model: TF-IDF + linear SVM.", sub_y=0.88)
fig.savefig(OUT / "confusion-matrix.png", dpi=150)
plt.close(fig)

print("saved charts to", OUT)
