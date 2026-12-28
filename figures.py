"""Rebuild both README figures from the score archive."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from analyze import FOCUS, NEG, ROOT, compare, load, swap_matrix

TITLES = {"gemma4-31b": "Gemma 4 31B", "qwen2.5-7b": "Qwen2.5 7B"}
DEPTHS = {"gemma4-31b": 60, "qwen2.5-7b": 28}
NAMES = [name.capitalize() for name in NEG]


def heatmap(ax, matrix):
    ax.imshow(matrix, cmap="BuGn", vmin=0.50, vmax=0.81)
    ax.set_xticks(range(4), NAMES)
    ax.xaxis.tick_top()
    ax.set_yticks(range(4), NAMES)
    ax.tick_params(length=0, pad=7)
    ax.spines[:].set_visible(False)
    for (i, j), x in np.ndenumerate(matrix):
        if i == j:
            ax.add_patch(
                Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor="#102a43",
                    lw=2,
                )
            )
        ax.text(
            j,
            i,
            f"{x:.3f}",
            ha="center",
            va="center",
            color="white" if x > 0.688 else "#102a43",
            weight="bold" if i == j else "normal",
        )


def main():
    data, labels, _, _ = load()
    plt.rcParams.update(
        {"font.size": 11, "axes.titleweight": "bold", "text.color": "#102a43"}
    )
    grid, axes = plt.subplots(1, 2, figsize=(11, 4.9), layout="constrained")
    curves, panels = plt.subplots(
        1, 2, figsize=(11, 3.8), layout="constrained", sharey=True
    )
    for (model, block), ax, panel in zip(FOCUS.items(), axes, panels):
        writers = ("gemma", "apertus")
        matrix = np.mean(
            [swap_matrix(data[model, block, w], labels) for w in writers], axis=0
        )
        heatmap(ax, matrix)
        ax.set_title(f"{TITLES[model]} · block {block}", pad=14)
        blocks = sorted({b for m, b, _ in data if m == model})
        points = np.array(
            [
                np.mean(
                    [compare(data[model, b, w], labels) for w in writers], axis=(0, 1)
                )
                for b in blocks
            ]
        )
        panel.axhline(0.5, color="#8898a8", lw=1)
        panel.axvline(block, color="#8898a8", ls="--", lw=1)
        for series, color, name in zip(
            points.T, ["#007973", "#ad431e"], ["Positive", "Other negative"]
        ):
            panel.plot(blocks, series, "o-", ms=4, color=color, label=name)
        panel.set(
            title=TITLES[model],
            xlabel="Transformer block",
            xlim=(0, DEPTHS[model] + 1),
            ylim=(0.42, 0.82),
        )
        panel.spines[["top", "right"]].set_visible(False)
        panel.legend(frameon=False, loc="upper left", ncol=2, fontsize=10)
    panels[0].set_ylabel("Mean AUROC")
    grid.supxlabel(
        "Rows = comment label     /     Columns = probe     /     Outlined = matching probe",
        fontsize=11,
    )
    for fig, name in [(grid, "probes"), (curves, "depth")]:
        fig.savefig(ROOT / "figures" / f"{name}.png", dpi=170)


if __name__ == "__main__":
    main()
