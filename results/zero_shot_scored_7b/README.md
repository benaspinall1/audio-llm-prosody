# Qwen2.5-Omni-7B vs. 3B on the original Map Task split

The 7B run used the same six tags, prompt (`zs_prompt_v2`), eight preceding words,
and clip IDs as the [3B run](../zero_shot_scored/README.md). Both used the original
8,353-clip cohort, including 130 occurrences of *now* and 239 of *well*, all tagged
`ready`. The current selector requires a word to occur with at least two tags.
Downloading the current top ten into an empty directory will not reproduce these inputs.

## Test results

Differences are 7B minus 3B. Both models are scored on the same 2,779 test moves.
Accuracy includes failures as wrong; macro-F1 gives each of the six test tags equal
weight. Intervals use 2,000 paired resamples of the 42 test conversations (seed 576).
The split separates conversations, not necessarily speakers.

| Condition | Accuracy, 3B → 7B | Difference in pp [95% CI] | Macro-F1, 3B → 7B | Difference [95% CI] |
|---|---:|---:|---:|---:|
| Text | 41.0% → 39.5% | −1.6 [−4.4, +1.1] | .3808 → .3472 | −.034 [−.053, −.013] |
| Text + context | 41.1% → 48.8% | +7.7 [+5.0, +10.4] | .4033 → .4039 | +.001 [−.013, +.015] |
| Audio | 39.4% → 48.9% | +9.4 [+5.4, +14.1] | .3746 → .2865 | −.088 [−.116, −.057] |
| Audio + context | 34.7% → 49.0% | +14.3 [+10.7, +18.3] | .3221 → .3059 | −.016 [−.042, +.008] |

These are comparisons of the **eval-selected systems**. Both divide each tag's
probability by its mean on train for that condition; 7B also multiplies by the
training tag frequencies (`meannorm_prior`). Its mean eval macro-F1 was .345,
compared with .342 without that prior. Holding calibration fixed at `meannorm`
changes the audio-only accuracy difference to −10.9 points [−13.7, −8.2];
the macro-F1 difference remains negative (−.078 [−.101, −.055]).

On the original test audio, both models failed on the same 115 clips per audio
condition. For each model, 2,587 flattened clips and 2,364 transplants had usable
predictions per condition. On the 2,357 clips with both variants and usable
originals, the 7B audio-only transplant increased log probability of the donor's
tag relative to flattening by .022 nats [.011, .034]. That small probability
shift did not translate into a clear increase in switching to the donor's tag
(+.5 percentage points [−.6, +1.6] among eligible matched clips).

## Recompute from saved outputs

From the repository root, `python scripts/zero_shot/compare_model_sizes.py` recomputes
`paired_bootstrap.json` from the test predictions (NumPy; no GPU or audio required).
It compares both the eval-selected rules and fixed `meannorm`. `calibration.md`
shows how the rule was selected; `test_*/`, `listening/`, and `probability_shift.md`
give the underlying classification and pitch results.

To redo calibration from `logprobs/`, use the same scripts as 3B but set the
experiment prefix to 7B. For example, from a Bash shell with NumPy and scikit-learn:

```bash
d=results/zero_shot_scored_7b
out=$(mktemp -d)
python -c 'import sys; sys.path.insert(0,"scripts/zero_shot"); import calibrate as c; c.PREFIX="qwen25omni7b_scored"; c.main()' \
  --logprobs "$d/logprobs" --out "$out"
for r in raw meannorm meannorm_prior; do
  python scripts/zero_shot/score_test_split.py --predictions "$out/predictions_$r.jsonl" --out "$out/test_$r"
done
python scripts/zero_shot/score_listening.py --original "$out/predictions_meannorm_prior.jsonl" \
  --variant-predictions "$out/listening" --out "$out/listening"
```

The scorers' Markdown headings default to 3B; only those headings were relabeled
for the saved 7B summaries. The JSON metrics are unchanged.

## Inference inputs

Sol used one NVIDIA A100-SXM4-80GB, bf16, PyTorch 2.14.1+cu126, Transformers
5.20.2, and `Qwen/Qwen2.5-Omni-7B` at `ae9e1690543ffd5c0221dc27f79834d0294cba00`.
`logprobs/runs.json` records the model revision, prompt/config hashes, and status
counts for each run. On an existing **frozen export** with the original split
files, target WAVs and pitch variants, the inference commands are:

```bash
args=(--backend qwen --score-labels --model-id Qwen/Qwen2.5-Omni-7B
  --revision ae9e1690543ffd5c0221dc27f79834d0294cba00 --dtype bfloat16
  --config baselines/configs/hcrc_native_six_v1.json --splits-dir exports/splits)
for s in train eval test; do
  python -m baselines "${args[@]}" --split "$s" --conditions all --output "runs/scored-7b/$s"
done
for v in pitch_flat_v1 transplant_v1; do
  python -m baselines "${args[@]}" --split test --conditions audio_only,audio_context \
    --audio-variant "$v" --output "runs/scored-7b/test-$v"
done
```

The compact splits in `results/zero_shot_test/split/` suffice for **scoring**, not
inference. The GPU runs used seed 576 for Python, NumPy and Torch.
