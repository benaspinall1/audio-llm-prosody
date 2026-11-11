# Initial zero-shot results

First full run of the baselines, 2026-11-10. These are preliminary: the label
set, context length and sample IDs are still proposals.

## What was run

- Model: `Qwen/Qwen2.5-Omni-3B`, prompt `zs_prompt_v2`, run locally.
- Data: every clip from `DataLoader.download_all(top_n=10)`. That is 8,353
  clips from all 128 conversations, about 42 minutes of audio.
- Conditions: `text_only`, `text_context`, `audio_only`, `audio_context`, on
  the same clips. See `docs/zero_shot_baselines.md`.
- Scoring: the model's label against the corpus move tag. Failed rows count as
  wrong.

## Numbers

| Condition | Correct | Rate |
|---|---|---|
| Text only | 2,402 | 28.8% |
| Text + context | 3,190 | 38.2% |
| Audio only | 2,194 | 26.3% |
| Audio + context | 1,536 | 18.4% |

Always answering `acknowledge` would score 42.1%. Full counts are in
`summary.json`.

## Numbers on the 80/10/10 split

The same predictions, scored inside the split from
`dialogue_data.short_utterances.assign_splits` (seed 576). The model was not
rerun.

| Condition | Train (6,727 clips) | Validation (821) | Test (805) |
|---|---|---|---|
| Text only | 29.0% | 25.6% | 30.2% |
| Text + context | 38.1% | 38.6% | 38.8% |
| Audio only | 25.9% | 25.1% | 30.3% |
| Audio + context | 18.1% | 14.9% | 24.6% |
| Always `acknowledge` | 41.4% | 46.5% | 43.5% |

The split has 102, 13 and 13 conversations. They are listed in `summary.json`
under `by_split_80_10_10`. The charts use all clips.

## Predictions

`predictions.jsonl` has every row from the run: 33,412 rows, one per clip per
condition, with `sample_id`, `experiment_id`, `condition`, `predicted_label`
and `status`. Failed rows are kept with `predicted_label` set to null.

`sample_id` is `corpus:conversation:move`, for example
`hcrc:q5ec1:q5ec1.f.move.2`. The part after the second colon is the `move`
field in the clip's instance record, which is how to look up the true label.

`predictions_metadata.json` has the model, prompt version and status counts.

## Charts

1. `1_accuracy_by_condition.png`: accuracy per condition.
2. `2_confusion_by_condition.png`: what the model answered for each true tag.
3. `3_accuracy_by_word.png`: accuracy per phrase and condition.
4. `4_true_tags_per_word.png`: the true tags for each phrase.
5. `5_predicted_vs_true_labels.png`: the model's labels against the true ones.
6. `6_clip_length.png`: clip lengths, and accuracy by clip length.

## Notes

- 115 clips from `q6ec2` have no usable audio because the source recording is
  incomplete. Their audio rows count as wrong.
- Six tags occur in this data (`acknowledge`, `reply_y`, `ready`, `align`,
  `reply_n`, `check`), but the model picks from all twelve move labels.
