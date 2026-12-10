# Fine-tuning results: updated top ten, padded clips, seven tags (test split)

Mean ± sd over seeds where a model has more than one. Macro-F1 as in `finetune.score.macro_f1`; failed rows count as wrong. Zero-shot numbers are Qwen2.5-Omni-3B from PR #7 (calibrated: meannorm chosen on eval) and, for the listening table, `scripts/sol/zeroshot.sbatch` (uncalibrated).

## 1. Original audio: macro-F1 (accuracy)

| Model | seeds | Text only | Text + context | Audio only | Audio + context |
|---|---|---|---|---|---|
| Zero-shot 3B (uncalibrated) | 1 | 0.192 (0.285) | 0.247 (0.354) | 0.166 (0.199) | 0.096 (0.156) |
| Zero-shot 3B (calibrated) | 1 | 0.267 (0.326) | 0.350 (0.378) | 0.342 (0.383) | 0.298 (0.324) |
| B3: standard LoRA | 1 | 0.289 (0.514) | 0.412 (0.616) | 0.659 (0.688) | 0.691 (0.767) |
| Full − prosody adapter | 1 | 0.296 (0.369) | 0.441 (0.417) | 0.597 (0.632) | 0.626 (0.652) |
| Full − twins (SFT only) | 1 | 0.292 (0.525) | 0.376 (0.573) | 0.646 (0.701) | 0.692 (0.773) |
| Full − lexical matching | 1 | 0.385 (0.366) | 0.408 (0.387) | 0.615 (0.629) | 0.637 (0.667) |
| Full method (SFT + DPO) | 3 | 0.429 (0.537) | 0.434 (0.399) | 0.608 ± 0.011 (0.650 ± 0.020) | 0.618 ± 0.007 (0.673 ± 0.011) |

## 2. Listening (audio conditions)

Drop = macro-F1 on the original minus on the pitch-flattened copy (clips with an accepted copy). Flip = share of transplanted twins whose answer changed; follow = share that took the twin's tag.

| Model | condition | flattening drop | flip rate | twin-follow |
|---|---|---|---|---|
| Zero-shot 3B (uncalibrated) | Audio only | 0.011 | 0.261 | 0.164 |
| Zero-shot 3B (uncalibrated) | Audio + context | 0.007 | 0.178 | 0.135 |
| B3: standard LoRA | Audio only | 0.030 | 0.127 | 0.258 |
| B3: standard LoRA | Audio + context | 0.006 | 0.083 | 0.189 |
| Full − prosody adapter | Audio only | 0.006 | 0.207 | 0.320 |
| Full − prosody adapter | Audio + context | 0.017 | 0.216 | 0.313 |
| Full − twins (SFT only) | Audio only | 0.008 | 0.113 | 0.256 |
| Full − twins (SFT only) | Audio + context | 0.005 | 0.080 | 0.190 |
| Full − lexical matching | Audio only | 0.044 | 0.308 | 0.323 |
| Full − lexical matching | Audio + context | 0.025 | 0.267 | 0.303 |
| Full method (SFT + DPO) | Audio only | 0.014 ± 0.001 | 0.231 ± 0.027 | 0.302 ± 0.017 |
| Full method (SFT + DPO) | Audio + context | -0.012 ± 0.023 | 0.215 ± 0.013 | 0.293 ± 0.011 |

## 3. SFT vs SFT + DPO (audio + context)

| Model | stage | macro-F1 | flip rate | twin-follow |
|---|---|---|---|---|
| Full − prosody adapter | SFT | 0.554 | 0.144 | 0.366 |
| Full − prosody adapter | SFT + DPO | 0.626 | 0.216 | 0.313 |
| Full − lexical matching | SFT | 0.673 | 0.215 | 0.313 |
| Full − lexical matching | SFT + DPO | 0.637 | 0.267 | 0.303 |
| Full method (SFT + DPO) | SFT | 0.607 ± 0.043 | 0.170 ± 0.028 | 0.320 ± 0.039 |
| Full method (SFT + DPO) | SFT + DPO | 0.618 ± 0.007 | 0.215 ± 0.013 | 0.293 ± 0.011 |

## 4. Full method vs calibrated zero-shot (paired conversation bootstrap)

| Condition | Δ macro-F1 | 95% CI | share of draws ≤ 0 |
|---|---|---|---|
| Audio only | +0.266 | [+0.236, +0.291] | 0.000 |
| Audio + context | +0.320 | [+0.282, +0.347] | 0.000 |

## Runs

- b3: runs/b3-seed0-3440491
- full: runs/full-seed0-3441051, runs/full-seed1-3440490, runs/full-seed2-3440490
- noadapter: runs/noadapter-seed0-3440492
- nomatch: runs/nomatch-seed0-3440494
- notwins: runs/notwins-seed0-3440493
- zeroshot_raw: runs/zeroshot-3b-3490397
- zeroshot_cal: results/zero_shot_padded_top10/3b
