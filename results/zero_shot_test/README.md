# Zero-shot results on the held-out test split

Qwen2.5-Omni-3B (revision `f75b40e3`), prompt `zs_prompt_v2`, greedy decoding, the
eight preceding words as context. Test split: 2,779 clips from 42 conversations.

## Reproduce (no audio or GPU needed)

```bash
pip install numpy scikit-learn matplotlib
python scripts/zero_shot/score_test_split.py   # -> summary.md / summary.json
python scripts/zero_shot/score_listening.py    # -> listening_summary.md / .json
python scripts/zero_shot/plot_figures.py       # -> figures/
```

## Files

| File | What it is |
|---|---|
| `split/{train,eval,test}.json` | The split used: `DataWriter.write_instance_splits` over all 8,353 clips of the ten most frequent one-word responses (by conversation, tags balanced; 2,772 / 2,802 / 2,779 clips). Trimmed to the fields the scorers need. |
| `summary.md`, `summary.json` | Accuracy and macro-F1 per condition with conversation-bootstrap 95% CIs, paired differences, per-tag F1, accuracy by word, answer shares, and two train-only references (always the most common tag; each word's most common tag). The predictions are `results/initial_zero_shot/predictions.jsonl`. |
| `predictions_pitch_flat_v1.jsonl`, `predictions_transplant_v1.jsonl` (+ `metadata_*.json`) | The same model on the test clips with only the pitch changed (audio conditions). Written by `python -m baselines --backend qwen --split test --audio-variant <variant>`. |
| `counterfactuals/*_test.jsonl` | The `finetune.prepare` manifests for the test clips: which variants were accepted, and each transplant's partner and twin tag. |
| `listening_summary.md`, `listening_summary.json` | Flip rates, accuracy change and movement toward the twin's tag, on matched clips, with flattening as a control (how often flattening the same clips gives the twin's tag). |
| `figures/` | `zero_shot_test` and `listening_test`, one ACL column wide, PDF and PNG. |

## How the pitch variants were made

`python -m finetune.prepare` (praat-parselmouth 0.4.7) over all 8,353 clips:
`pitch_flat_v1` replaces each clip's pitch contour with its median (8,044 accepted);
`transplant_v1` gives each clip the time-normalized contour of a partner with the same
word and a different tag in the same split, moved to the target speaker's range and
resynthesized with PSOLA (7,475 of 7,984 accepted). On the test split: 2,587 flattened
clips and 2,364 transplants. Rejected clips have too few voiced frames or miss the
intended contour by more than the tolerance.

Before the variant runs, the current code was rerun on the original audio of the first
150 test clips (audio conditions): all 300 answers matched `results/initial_zero_shot`.

## Notes

- `results/zero_shot_scored/` has the same model with six-tag label scoring and calibration chosen on eval,
  which raises macro-F1 in every condition.

- Failed rows count as wrong. All failures are audio rows from `q6ec2`, whose recording
  on the corpus server is truncated (115 of its 122 test clips).
- `evaluation.py` and these scripts average macro-F1 over the tags in the test truth.
  `finetune.score` also averages over predicted tags that never occur, so its values are
  lower; compare runs with one definition.
- There is no resynthesis-only control, so some answer changes may come from PSOLA
  artifacts rather than the pitch change. Whether a transplant changes a clip's intent
  is not human-validated.
