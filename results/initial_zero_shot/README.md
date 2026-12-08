# Initial zero-shot results

First full run of the baselines, 2026-11-10. These are preliminary: the label
set and context length are still proposals.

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

## Numbers on the train/eval/test split

The same predictions, scored inside the split that
`DataWriter.write_instance_splits` makes from these 8,353 clips. The model was
not rerun.

| Condition | Train (2,772 clips) | Eval (2,802) | Test (2,779) |
|---|---|---|---|
| Text only | 29.6% | 27.6% | 29.1% |
| Text + context | 38.9% | 37.3% | 38.3% |
| Audio only | 26.1% | 26.4% | 26.3% |
| Audio + context | 18.1% | 18.7% | 18.4% |
| Always `acknowledge` | 42.1% | 42.4% | 41.9% |

The split has 42, 44 and 42 conversations. They are listed in `summary.json`
under `by_split`. The writer chooses the split from the clips on disk, so a
different export gives different lists. The full split files are not in the
repository yet. The charts use all clips.

An earlier version of this table used an 80/10/10 split from
`DataLoader.assign_splits` (seed 576). That is not the split in the split
files.

## Predictions

`predictions_shared.jsonl` is the file to score. It has every row from the
run in the shared format: 33,412 rows, one per clip per condition, with
`sample_id`, `experiment_id`, `true_label`, `prediction_label` and `status`.

- `sample_id` is the clip ID in the split files, for example
  `acknowledge/q2nc1.f.move.76/target/0`.
- `prediction_label` is the class index from `hcrc/label_index.json`. It is
  null on a failed row.
- `status` is `ok` or `error`. The 230 `error` rows are the audio rows of the
  `q6ec2` clips.
- The condition is in `experiment_id`, for example
  `qwen25omni3b_audio_only_zs_prompt_v2`.

`DataLoader.check_predictions` accepts all 33,412 rows when it is given split
files written from the full export. The split files in `exports/splits` list
23 clips, so the check has to be pointed at the full ones.

`predictions.jsonl` is the same run as it was first written, keyed by
`corpus:conversation:move` with `predicted_label` as text. It is kept until
the evaluation script reads the shared file.
`python -m baselines.convert_legacy predictions.jsonl predictions_shared.jsonl`
makes one from the other.

`predictions_metadata.json` has the model, prompt version and status counts
for both files.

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
