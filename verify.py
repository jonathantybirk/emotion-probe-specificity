"""Optional independent checks. Pass the original GoEmotions train.tsv to check labels."""

import csv
import gzip
import re
import sys

import numpy as np

from analyze import FOCUS, NEG, POS, ROOT, auc, compare, load, swap_matrix

CUE = re.compile(
    r"\b(ang(er|ry)|mad|furious|rage|afraid|fear\w*|scar(ed|y)|terrified|sad\w*|cry\w*|disgust\w*|gross|joy\w*|lov\w*|thank\w*|grat\w*|amuse\w*|funny|lol|lmao|haha\w*)\b",
    re.IGNORECASE | re.ASCII,
)
LABELS = [
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
]


def check_source(path):
    with open(path, encoding="utf-8", newline="") as f:
        source = {
            key: (text, label) for text, label, key in csv.reader(f, delimiter="\t")
        }
    with gzip.open(ROOT / "data/scores.csv.gz", "rt") as f:
        for row in csv.DictReader(f):
            text, label = source[row["id"]]
            assert LABELS[int(label)] == row["label"]
            assert len(text.split()) == int(row["words"])
            assert int(bool(CUE.search(text))) == int(row["cue"])
    print("Source labels, lengths and cue flags verified.")


if __name__ == "__main__":
    if not __debug__:
        sys.exit(
            "Verification requires Python assertions. Disable -O and PYTHONOPTIMIZE."
        )
    assert auc(np.array([1.0, 2.0]), np.array([1.0, 3.0])) == 0.375
    data, y, _, _ = load()
    for model, block in FOCUS.items():
        for writer in ("gemma", "apertus"):
            v = data[model, block, writer]
            matrix = swap_matrix(v, y)
            for i, target in enumerate(NEG):
                for j in range(len(NEG)):
                    diff = v[y == target, j, None] - v[np.isin(y, POS), j]
                    assert np.isclose(
                        matrix[i, j], (diff > 0).mean() + 0.5 * (diff == 0).mean()
                    )
            for j, name in enumerate(NEG):
                for k, controls in enumerate((POS, set(NEG) - {name})):
                    diff = v[y == name, j, None] - v[np.isin(y, list(controls)), j]
                    assert np.isclose(
                        compare(v, y)[j, k],
                        (diff > 0).mean() + 0.5 * (diff == 0).mean(),
                    )
    print("All 64 heatmap inputs and 32 focal AUCs agree with explicit pair counts.")
    if len(sys.argv) > 1:
        check_source(sys.argv[1])
