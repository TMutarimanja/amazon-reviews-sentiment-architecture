"""Make the README charts (style: Storytelling with Data, Knaflic 2015).

Takeaway title, axis titles at the top left, gray for context, one accent
color for the point, no gridlines, labels in the same color as their data.
Numbers come from final_notebook_executed.ipynb: the matched model comparison
(96k train / 24k validation) and the linear SVM confusion matrix on its
100k-review validation split.

Run from the repo root:  python3 scripts/readme_charts.py
"""
import matplotlib.pyplot as plt

BLUE, GRAY, LIGHT, DARK = "#257de0", "#c9c9c9", "#ececec", "#6b6b6b"
plt.rcParams.update({"font.family": ["Helvetica", "Arial"], "font.size": 11,
                     "text.color": DARK, "axes.labelcolor": DARK,
                     "xtick.color": DARK, "ytick.color": DARK})


def finish(fig, ax, title, source, path, xlabel=None, ylabel=None, so_what=None):
    """Title top left, axis titles top left, optional action line, no clutter, save."""
    fig.suptitle(title, x=0.02, ha="left", fontsize=16, fontweight="bold", color="#222")
    fig.text(0.02, 0.02, source, fontsize=10)
    if so_what:  # the action we want the reader to take
        fig.text(0.02, 0.075, "So what: " + so_what, fontsize=12, fontweight="bold", color="#222")
    for a in fig.axes:
        for side in ["top", "right", "left", "bottom"]:
            a.spines[side].set_visible(False)
        a.tick_params(length=0)
    if xlabel:
        ax.set_xlabel(xlabel, loc="left")
    if ylabel:
        ax.set_ylabel(ylabel, loc="top")
    fig.savefig(path, dpi=150)
    plt.close(fig)


# 1. Model comparison: score and training time
models = ["DistilBERT\n(deep learning)", "Neural network", "Linear SVM\n(simple)"]
colors = [GRAY, GRAY, BLUE]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.5, 4.4), sharey=True)
fig.subplots_adjust(left=0.2, right=0.95, top=0.8, bottom=0.23, wspace=0.15)
for ax, vals, labels, xmax, name in [
        (ax1, [88.4, 88.9, 89.8], ["88.4%", "88.9%", "89.8%"], 120, "Score (F1), higher is better"),
        (ax2, [1310, 63, 16], ["22 minutes", "1 minute", "16 seconds"], 1800, "Training time, shorter is better")]:
    ax.barh(range(3), vals, color=colors, height=0.6)
    for y, (v, lab, c) in enumerate(zip(vals, labels, colors)):
        ax.text(v + xmax * 0.02, y, lab, va="center", fontsize=12,
                fontweight="bold" if c == BLUE else "normal", color=c if c == BLUE else DARK)
    ax.set_xlim(0, xmax)
    ax.set_xticks([])
    ax.set_xlabel(name, loc="left")
ax1.set_yticks(range(3), models)
finish(fig, ax1, "The simplest model scored highest and trained 82 times faster",
       "Same 120,000 Amazon reviews for every model: 96,000 to train, 24,000 to test.",
       "images/model-comparison.png", ylabel="Model",
       so_what="use the simple model. It is as accurate, faster, cheaper and easier to explain.")

# 2. Confusion matrix (rows = true label, columns = prediction)
cm = [[44322, 5122], [4342, 46214]]
total = sum(map(sum, cm))

fig, ax = plt.subplots(figsize=(7, 5.2))
fig.subplots_adjust(left=0.27, right=0.95, top=0.74, bottom=0.12)
for r in range(2):
    for c in range(2):
        right = r == c
        ax.add_patch(plt.Rectangle((c, 1 - r), 0.97, 0.97, color=BLUE if right else LIGHT))
        ax.text(c + 0.485, 1.58 - r, f"{cm[r][c] / total:.0%}", ha="center", va="center",
                fontsize=22, fontweight="bold", color="white" if right else "#222")
        ax.text(c + 0.485, 1.33 - r, f"{cm[r][c]:,} reviews", ha="center", va="center",
                color="white" if right else DARK)
ax.set_xlim(0, 2)
ax.set_ylim(0, 2)
ax.set_xticks([0.485, 1.485], ["Negative", "Positive"], fontsize=12)
ax.set_yticks([1.485, 0.485], ["Negative", "Positive"], fontsize=12)
ax.xaxis.tick_top()
ax.xaxis.set_label_position("top")
ax.xaxis.labelpad = 10
finish(fig, ax, "The model labels about 9 in 10 reviews correctly",
       "Blue = correct. 100,000 reviews held out from training. Model: TF-IDF + linear SVM.",
       "images/confusion-matrix.png", xlabel="What the model predicted", ylabel="What the review really was")
