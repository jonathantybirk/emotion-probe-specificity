"""Run with uv run analyze.py. All comparisons use the same comments across writers."""

import csv
import gzip
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
FOCUS = {"gemma4-31b": 40, "qwen2.5-7b": 19}
NEG = ("anger", "fear", "sadness", "disgust")
POS = ("joy", "love", "gratitude", "amusement")
PROBES = ("angry", "afraid", "sad", "disgusted")


def load():
    groups = defaultdict(dict)
    meta = {}
    with gzip.open(ROOT / "data/scores.csv.gz", "rt") as f:
        rows = csv.reader(f)
        header = next(rows)
        if header != [
            "model",
            "block",
            "writer",
            "id",
            "label",
            "words",
            "cue",
            *PROBES,
        ]:
            raise ValueError("Unexpected score columns")
        for model, block, writer, key, label, words, cue, *scores in rows:
            description = (label, int(words), int(cue))
            if meta.setdefault(key, description) != description:
                raise ValueError(f"Inconsistent metadata for {key}")
            group = groups[model, int(block), writer]
            if key in group:
                raise ValueError(
                    f"Duplicate score for {model}, {block}, {writer}, {key}"
                )
            group[key] = list(map(float, scores))
    if len(groups) != 72 or len(meta) != 800:
        raise ValueError("Expected 72 groups of 800 comments")
    ids = sorted(meta)
    labels, lengths, cues = zip(*(meta[k] for k in ids))
    if any(labels.count(c) != 100 for c in NEG + POS):
        raise ValueError("Expected 100 comments per emotion")
    arrays = {}
    for key, group in groups.items():
        if group.keys() != meta.keys():
            raise ValueError(f"Incomplete sample for {key}")
        arrays[key] = np.array([group[i] for i in ids])
        if arrays[key].shape != (800, 4) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"Invalid probe scores for {key}")
    return arrays, np.array(labels), np.array(lengths), np.array(cues)


def auc(x, y):
    """Fraction of target-control pairs won, with half credit for ties."""
    y = np.sort(y, axis=-1)
    if y.ndim == 1:
        return (np.searchsorted(y, x) + np.searchsorted(y, x, "right")).mean() / (
            2 * len(y)
        )
    return np.array([auc(a, b) for a, b in zip(x, y)])


def compare(values, labels):
    return np.array(
        [
            [
                auc(column[labels == target], column[np.isin(labels, controls)])
                for controls in (POS, [c for c in NEG if c != target])
            ]
            for target, column in zip(NEG, values.T)
        ]
    )


def swap_matrix(values, labels):
    """Rows are target labels, columns are probes. Positive controls stay fixed."""
    return np.array(
        [
            [
                auc(column[labels == target], column[np.isin(labels, POS)])
                for column in values.T
            ]
            for target in NEG
        ]
    )


def bootstrap(values, labels, draws=2000):
    # Rows of each matrix are the same IDs in both writers. Reuse each
    # stratified resample across probes, writers and comparison groups.
    rng = np.random.default_rng(42)
    samples = {
        c: rng.choice(np.flatnonzero(labels == c), (draws, 100)) for c in NEG + POS
    }
    results = []
    for j, target in enumerate(NEG):
        pair = []
        for controls in (POS, [c for c in NEG if c != target]):
            i = samples[target]
            k = np.hstack([samples[c] for c in controls])
            pair.append(np.mean([auc(v[i, j], v[k, j]) for v in values], axis=0))
        results.append(pair)
    return np.array(results)


def main():
    data, labels, lengths, cues = load()
    print("AUC against positive / other negative comments. Mean across story writers.")
    with open(ROOT / "data/depth.csv", "w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(
            ["model", "block", "writer", "target", "positive", "other_negative"]
        )
        for (model, block, writer), v in sorted(data.items()):
            for name, pair in zip(NEG, compare(v, labels)):
                out.writerow([model, block, writer, name, *pair.round(5)])
    for model, block in FOCUS.items():
        writers = ("gemma", "apertus")
        values = [data[model, block, w] for w in writers]
        matrices = [swap_matrix(v, labels) for v in values]
        matrix = np.mean(matrices, axis=0)
        off_diagonal = ~np.eye(len(NEG), dtype=bool)
        matched = matrix.diagonal().mean()
        other = matrix[off_diagonal].mean()
        point = np.mean([compare(v, labels) for v in values], axis=0)
        draws = bootstrap(values, labels)
        print(f"\n{model} block {block}")
        print("Rows: target; columns: probe.", NEG)
        print(matrix.round(4))
        for writer, scores in zip(writers, matrices):
            advantage = scores.diagonal().mean() - scores[off_diagonal].mean()
            print(f"Matched minus mismatched ({writer} stories): {advantage:.4f}")
        # Cyclic shifts cover every off-diagonal cell exactly once.
        # bootstrap resets the seed so each difference uses paired comments.
        swapped = np.mean(
            [
                bootstrap([np.roll(v, shift, axis=1) for v in values], labels)[:, 0]
                for shift in range(1, len(NEG))
            ],
            axis=0,
        )
        gain = (draws[:, 0] - swapped).mean(0)
        print(
            f"Matched {matched:.4f}, mismatched {other:.4f}, difference {matched - other:.4f}",
            np.quantile(gain, [0.025, 0.975]).round(4),
        )
        for name, pair, sims in zip(
            (*NEG, "mean"), [*point, point.mean(0)], [*draws, draws.mean(0)]
        ):
            print(
                f"{name:10}",
                *(
                    f"{p:.3f} [{np.quantile(d, 0.025):.3f}, {np.quantile(d, 0.975):.3f}]"
                    for p, d in zip(pair, sims)
                ),
            )
        delta = (draws[:, 0] - draws[:, 1]).mean(0)
        print(
            f"Mean drop {np.mean(point[:, 0] - point[:, 1]):.4f}, 95% interval",
            np.quantile(delta, [0.025, 0.975]).round(3),
        )
        for name, mask in [
            ("No cues", cues == 0),
            ("6–15 words", (lengths >= 6) & (lengths <= 15)),
        ]:
            print(
                name,
                mask.sum(),
                np.mean(
                    [compare(v[mask], labels[mask]) for v in values], axis=(0, 1)
                ).round(3),
            )


if __name__ == "__main__":
    main()
