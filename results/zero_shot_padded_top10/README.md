# Updated Map Task top ten: padded zero-shot baselines

These runs compare Qwen2.5-Omni-3B and 7B on the same updated test split
(2,667 moves). The updated top ten replaces *well* and *now* with *ehm* and
*mm*. The model scores seven native tags, including `uncodable`. Audio
conditions use the padded speaker-channel target; context is the preceding
text. These are not reruns on the old six-tag test cohort.

| Condition | 3B accuracy | 7B accuracy | 3B macro-F1 | 7B macro-F1 |
|---|---:|---:|---:|---:|
| Text only | 32.6% | 40.9% | .268 | .433 |
| Text + context | 37.8% | 47.7% | .350 | .420 |
| Audio only | 38.3% | 54.5% | .342 | .335 |
| Audio + context | 32.4% | 54.3% | .298 | .330 |
| Per-word training majority | 61.6% | 61.6% | .446 | .446 |

Calibration was selected on eval separately for each model (`meannorm` for
3B; `meannorm_prior` for 7B). Audio-only accuracy was higher for the 7B
system without a corresponding increase in macro-F1. Neither system
exceeded the per-word training majority on either headline metric.

For both models all 2,791 train and 2,667 test moves were scored in each
condition. Of 2,664 eval moves, all were scored in text conditions; 90 had
missing audio in each audio condition and counted as failures.

Source: rounded values transcribed from the Sol `calibration/report.md` in
`qwen3b-scored7-padded-full-20261207-234525` and
`qwen7b-scored7-padded-full-20261207-234459`. The `3b/` and `7b/` folders
contain the Sol reports and the chosen rule's shared-format test predictions.
`class_index.json` maps native tag names to prediction integers. For every
condition, the 2,667 prediction IDs and gold tags matched the updated test
split; accuracy and seven-tag macro-F1 recomputed from these rows matched
the JSON reports to four decimal places. No paired cross-model significance
claim is made.
