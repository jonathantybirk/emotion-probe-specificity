# Emotion probe specificity in Gemma and Qwen

This exploratory analysis tests whether probes derived from synthetic stories distinguish anger, fear, sadness and disgust in human-written text.

- How much does AUROC change when a different negative emotion probe replaces the target probe?
- How much does AUROC change when other negative emotions replace positive emotions as controls?

## Method

The [Gemma and Apertus story sets](https://github.com/sinievanderben/emotion_experiment) each cover 171 emotions, with nine stories per emotion across three topics. Each probe starts with the mean activation for one emotion minus the overall story mean. This adaptation of [Anthropic’s method](https://transformer-circuits.pub/2026/emotions/) removes the leading principal components explaining at least 50% of the variance in 40 neutral texts, then normalizes the direction.

Both instruction-tuned models receive raw text without a chat template. The evaluation uses 800 single-label comments from the [GoEmotions](https://aclanthology.org/2020.acl-main.372/) training split, 100 per target and positive control (joy, love, gratitude and amusement). Each score is the projection of the final-token activation onto a unit probe direction.

## Results

Overall AUROCs average across story sets and targets at the block nearest two-thirds depth (40/60 in Gemma 4 31B, 19/28 in Qwen2.5 7B). Brackets show 95% confidence intervals from 2,000 paired bootstrap resamples of comments within label, holding probes fixed. Differences were computed before rounding.

**Matched vs mismatched probes.** Against positive controls, the mean advantage of the matching probe over the three mismatched probes was 0.045 AUROC in Gemma [0.022, 0.069] and 0.043 in Qwen [0.022, 0.063]. For fear vs positive controls, the sadness probe scored higher than the fear probe in both models.

![AUROC against positive controls. Rows show target emotions, columns show probes, and outlines mark matches.](figures/probes.png)

**Positive vs negative controls.** With the other three negative emotions as controls, mean matched-probe AUROC fell from 0.695 to 0.555 in Gemma (drop of 0.139 [0.123, 0.155]) and from 0.730 to 0.562 in Qwen (drop of 0.168 [0.150, 0.187]). Dashed lines mark the reported blocks.

![Mean matched-probe AUROC at 18 depths in each model, comparing positive and negative controls.](figures/depth.png)

## Limitations

Story topics vary by emotion and may influence the probes. In Gemma, the mean matching advantage was 0.066 with Gemma stories and 0.025 with Apertus stories. In Qwen it was 0.050 and 0.036, respectively.

Story activations are averaged after skipping the first 50 tokens, while comments use the final token. Pooling, domain shift and vocabulary differences between controls may affect performance. Specificity during assistant generation remains untested.

## Reproduce

```sh
uv run --locked analyze.py
uv run --locked figures.py
uv run --locked verify.py
```

The scripts run on CPU from [saved scores](data/scores.csv.gz). To rebuild the scores from [public inputs and model weights](extract.py), run `uv run --python 3.12 extract.py` with sufficient GPU memory and access to Gemma 4 31B. This overwrites the score file.
