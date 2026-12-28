# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["torch==2.6.0", "transformers==5.27.1", "accelerate==1.16.0", "numpy==2.5.5"]
# ///
"""Rebuild data/scores.csv.gz from the public texts and model weights."""

import ast
import csv
import gzip
import io
import json
import random
from collections import defaultdict
from urllib.request import urlopen

import numpy as np

from analyze import FOCUS, NEG, POS, PROBES, ROOT
from verify import CUE, LABELS

RAW = "https://raw.githubusercontent.com/"
STORIES = (
    RAW + "sinievanderben/emotion_experiment/ac81a5bfda2ec0b6c6564a8d3224964b0a052537/"
)
TRAIN = (
    RAW
    + "google-research/google-research/b58316bfe718ba898b4a6f332624186b17140061/goemotions/data/train.tsv"
)
MODELS = {
    "gemma4-31b": (
        "google/gemma-4-31B-it",
        "842da3794eaa0b77d5f08bae87a17459d91ff475",
        "bfloat16",
    ),
    "qwen2.5-7b": (
        "Qwen/Qwen2.5-7B-Instruct",
        "a09a35458c702b33eeacc393d103063234e8bc28",
        "float16",
    ),
}


def fetch(url):
    with urlopen(url, timeout=90) as response:
        return response.read().decode("utf-8")


def inputs():
    groups = defaultdict(list)
    for text, label, key in csv.reader(io.StringIO(fetch(TRAIN)), delimiter="\t"):
        if "," not in label:
            groups[LABELS[int(label)]].append((key, text))

    # The original sample drew from every single-label category before filtering.
    rng = random.Random(0)
    comments = [
        (key, label, text)
        for label, rows in groups.items()
        for key, text in rng.sample(rows, min(100, len(rows)))
        if label in NEG + POS
    ]
    if len({key for key, _, _ in comments}) != 800 or len(comments) != 800:
        raise ValueError("Expected 800 distinct comment IDs")
    neutral = [
        s.strip()
        for s in fetch(STORIES + "prompts/neutral_texts.txt").splitlines()
        if s.strip()
    ]
    if len(neutral) != 40:
        raise ValueError("Expected 40 neutral texts")
    writers = {}
    for writer, path in [
        ("gemma", "output_gemma_stories/stories.jsonl"),
        ("apertus", "output_apertus_stories/stories_dedup.jsonl"),
    ]:
        rows = []
        for line in fetch(STORIES + path).splitlines():
            record = json.loads(line)
            texts = record["stories"]
            if isinstance(texts, str):
                texts = ast.literal_eval(texts)
            rows.extend((record["emotion"], t.strip()) for t in texts)
        writers[writer] = rows
    return comments, neutral, writers


def activations(name, comments, neutral, writers):
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoModelForImageTextToText,
        AutoTokenizer,
    )

    repo, revision, precision = MODELS[name]
    tokenizer = AutoTokenizer.from_pretrained(repo, revision=revision)
    cls = AutoModelForImageTextToText if name == "gemma4-31b" else AutoModelForCausalLM
    model = cls.from_pretrained(
        repo, revision=revision, dtype=getattr(torch, precision), device_map="auto"
    ).eval()
    body = getattr(model.model, "language_model", model.model)
    layers = [round(len(body.layers) * k / 18) - 1 for k in range(1, 19)]
    if layers[11] + 1 != FOCUS[name]:
        raise ValueError(f"Unexpected block count for {name}")
    bos = [] if tokenizer.bos_token_id is None else [tokenizer.bos_token_id]
    states = {}

    def hook(j):
        def save(module, args, output):
            states[j] = (output[0] if isinstance(output, tuple) else output)[0]

        return save

    handles = [body.layers[j].register_forward_hook(hook(j)) for j in layers]

    @torch.inference_mode()
    def read(text, start):
        ids = bos + tokenizer(text, add_special_tokens=False).input_ids
        if start == 50 and len(ids) < 60:
            raise ValueError("Unexpected short story")
        body(
            input_ids=torch.tensor([ids], device=body.embed_tokens.weight.device),
            use_cache=False,
        )
        pooled = np.stack(
            [states[j][start:].float().mean(0).cpu().numpy() for j in layers]
        )
        states.clear()
        if not np.isfinite(pooled).all():
            raise ValueError("Non-finite activation")
        return pooled

    try:
        baseline = np.stack([read(text, len(bos)) for text in neutral])
        reddit = np.stack([read(text, -1) for _, _, text in comments])
        for writer, rows in writers.items():
            stories = np.stack([read(text, 50) for _, text in rows])
            yield (
                layers,
                baseline,
                reddit,
                writer,
                stories,
                np.array([label for label, _ in rows]),
            )
    finally:
        for handle in handles:
            handle.remove()


def project(neutral, stories, labels, comments):
    """Remove neutral principal components explaining half the variance."""
    x = neutral.astype(float)
    _, s, vt = np.linalg.svd(x - x.mean(0), full_matrices=False)
    basis = vt[: np.searchsorted(np.cumsum(s**2), s @ s / 2) + 1]
    y = stories.astype(float)
    vectors = np.stack([y[labels == t].mean(0) for t in PROBES]) - y.mean(0)
    vectors -= (vectors @ basis.T) @ basis
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.all(np.isfinite(norms) & (norms > 0)):
        raise ValueError("Cannot normalize a zero or non-finite probe")
    vectors /= norms
    return comments.astype(float) @ vectors.T


def write_scores(out, name, comments, batches):
    for layers, neutral, reddit, writer, stories, labels in batches:
        names, counts = np.unique(labels, return_counts=True)
        if (
            len(names) != 171
            or not np.all(counts == 9)
            or not set(PROBES).issubset(names)
        ):
            raise ValueError(f"Unexpected story labels or counts for {writer}")
        for j, layer in enumerate(layers):
            scores = project(neutral[:, j], stories[:, j], labels, reddit[:, j])
            for (key, label, text), row in zip(comments, scores, strict=True):
                out.writerow(
                    [
                        name,
                        layer + 1,
                        writer,
                        key,
                        label,
                        len(text.split()),
                        int(bool(CUE.search(text))),
                        *(format(x, ".12g") for x in row),
                    ]
                )


if __name__ == "__main__":
    comments, neutral, writers = inputs()
    target = ROOT / "data/scores.csv.gz"
    temp = target.with_suffix(".tmp")
    with gzip.open(temp, "wt", newline="") as stream:
        out = csv.writer(stream)
        out.writerow(
            ["model", "block", "writer", "id", "label", "words", "cue", *PROBES]
        )
        for model in MODELS:
            print(model, flush=True)
            write_scores(
                out, model, comments, activations(model, comments, neutral, writers)
            )
    temp.replace(target)
