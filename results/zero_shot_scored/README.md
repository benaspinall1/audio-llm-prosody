# Zero-shot with six-tag label scoring and calibration (test split)

Same model, prompt template, clips, context and split as `results/zero_shot_test/`
(Qwen2.5-Omni-3B Thinker, revision `f75b40e3`, `zs_prompt_v2`, eight preceding words).
Two changes:

1. **Six tags, scored.** The prompt offers only the six tags that occur for the ten
   words in the training split (`baselines/configs/hcrc_native_six_v1.json`). Instead of
   generating, the model scores each answer `{"label": "<tag>"}` by its summed token
   log-probability (`python -m baselines --backend qwen --score-labels`). Every row with
   usable input gets an answer.
2. **Calibration chosen on eval.** With p the softmax over the six scores, three rules
   were compared on the eval split; `meannorm` (argmax of p divided by the model's mean p
   over the training clips for that condition, no labels used) had the highest mean
   macro-F1 and is the headline. Test was scored once, after the choice.

## Test results (2,779 clips, 42 conversations, 95% conversation-bootstrap CIs)

| Condition | Greedy, 12 labels: acc / macro-F1 | Scored, raw | Scored, meannorm (chosen) | Macro-F1 gain over greedy |
|---|---|---|---|---|
| Text only | 29.1 / .226 | 30.7 / .211 | 41.0 / .381 | +.155 [+.124, +.183] |
| Text + context | 38.3 / .263 | 35.7 / .282 | 41.1 / .403 | +.140 [+.116, +.161] |
| Audio only | 26.3 / .115 | 27.5 / .132 | 39.4 / .375 | +.260 [+.223, +.294] |
| Audio + context | 18.4 / .120 | 19.1 / .095 | 34.7 / .322 | +.202 [+.178, +.227] |
| Always the train majority tag | 41.9 / .098 | | | |
| Each word's train majority tag | 62.9 / .458 | | | |

- Restricting to six tags without calibration changes little: the model still answers
  `align` or `acknowledge` for most clips. Dividing out its mean preference is what helps;
  `ready` goes from F1 0 to 0.28-0.53.
- With calibration, audio only is level with text only (macro-F1 -0.006 [-0.059, +0.048])
  and adding context to audio still hurts (-0.052 [-0.078, -0.023]).
- Every condition is still below answering each word's most common training tag.
- `meannorm_prior` (also multiplying by the training tag frequencies) has the best text +
  context accuracy (49.6%) but collapses toward `acknowledge` elsewhere; it was not chosen.

## Listening test with the scored model

Same pitch variants as before (`results/zero_shot_test/counterfactuals/`).

- Answers (`listening/listening_summary.md`, chosen rule): flattening changes 24-25% of
  audio answers and transplanting 27-29%. Transplants move 7.2% (audio only) and 6.7%
  (audio + context) of eligible answers to the twin's tag, but flattening the same clips
  moves 8.4% and 6.3% to that tag (differences -1.2 [-2.8, +0.2] and +0.4 [-0.7, +1.7]
  points).
- Probabilities (`probability_shift.md`, raw p): the transplant raises log p(twin's tag)
  by +0.012 (audio only) and +0.011, less than flattening does (+0.024, +0.017);
  transplant minus flattened is -0.011 [-0.027, +0.003] and -0.006 [-0.015, +0.002].

Both say the same as the greedy run: the answers react to resynthesis, but a twin's
contour does not push the model toward the twin's intent.

## Reproduce (no audio or GPU needed)

```bash
pip install numpy scikit-learn matplotlib
python scripts/zero_shot/calibrate.py
for r in raw meannorm meannorm_prior; do
  python scripts/zero_shot/score_test_split.py --predictions results/zero_shot_scored/predictions_$r.jsonl \
    --out results/zero_shot_scored/test_$r
done
python scripts/zero_shot/score_listening.py --original results/zero_shot_scored/predictions_meannorm.jsonl \
  --variant-predictions results/zero_shot_scored/listening --out results/zero_shot_scored/listening
python scripts/zero_shot/compare_to_greedy.py
python scripts/zero_shot/plot_figures.py
```

## Files

| File | What it is |
|---|---|
| `logprobs/<run>.jsonl.gz`, `logprobs/runs.json` | The six log-probs per clip and condition for train, eval, test and the two test pitch variants, copied from the run folders by `export_logprobs.py`; `runs.json` has each run's status counts, model, config hash and times. |
| `calibration.md/.json` | Train mean p per condition, train tag prior, eval results for each rule, and the choice. |
| `predictions_<rule>.jsonl` | Test predictions in the shared row format for each rule. |
| `test_<rule>/summary.md/.json` | `score_test_split.py` on each: CIs, paired differences, per-tag F1, accuracy by word, answer shares. |
| `gain_over_greedy.md/.json` | Paired bootstrap of the chosen rule against `results/initial_zero_shot`. |
| `listening/` | The chosen rule on the pitch variants and `score_listening.py` output (with the flattened control). |
| `probability_shift.md/.json` | Change in log p of the twin's tag and of the clip's own tag, transplant vs flattened. |
| `figures/zero_shot_scored.pdf/.png` | Greedy vs scored vs calibrated, one ACL column wide. |

## Runs

`python -m baselines --backend qwen --score-labels --config baselines/configs/hcrc_native_six_v1.json
--split {train,eval,test} --conditions all`, and `--split test --conditions audio_only,audio_context
--audio-variant {pitch_flat_v1,transplant_v1}`. Run on Dec 5, 2026, RTX 5080, torch 2.14.1, transformers
5.20.2, bf16. Failures: the 115 test clips of `q6ec2` (truncated recording) in each audio condition, and
rejected pitch variants (192 flattened, 415 transplanted); failed rows count as wrong.

The prompt is processed once and its KV cache is shared by the six candidates. On 24 requests the
scores matched `generate()`'s own log-probability of the same answer to a median of 0.004 nats;
bf16 scores move by up to about 0.1 nats across batch shapes, which can flip near-ties.

## Caveats

- `meannorm` uses the model's average output on the training clips but no training labels;
  the six-tag list itself was read off the training labels.
- This directory contains the 3B run. The [7B comparison](../zero_shot_scored_7b/README.md) uses the same clips and prompt template.
- No listener validation that a transplant changes a clip's intent.
