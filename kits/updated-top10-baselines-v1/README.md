# Seven-tag scored kit (updated top ten, padded audio)

This is the code that produced [`results/zero_shot_padded_top10/`](../../results/zero_shot_padded_top10/README.md):
Qwen2.5-Omni-3B and 7B on Sol, four conditions, label-likelihood scoring and calibration on CPU. No audio
or data is included. Runs need the extracted `exports/` of the updated split (`exports.tar.gz` sha256
`375761d7…59e9`).

## Layout

- `kit/`: only the files the kit added, unchanged from the copy sent to Sol:
  - [`src/padded_kit/`](kit/src/padded_kit/): padded-audio loader, pinned models, `run`, `preflight`,
    `calibrate`, and the seven-tag config
  - [`src/tests/test_padded_kit.py`](kit/src/tests/test_padded_kit.py)
  - [`sol/`](kit/sol/): sbatch and submit scripts
  - `smoke_ids_eval.txt`, the kit's own `README.md` (Sol steps and gates), and the provenance files
    `KIT_INFO.json` and `MANIFEST.sha256` (595 files)
- Everything else in the kit (baselines, dialogue_data, hcrc, data_loader, data_writer, baseline tests, HCRC
  moves/timed-units/corpus-resources XML) comes from the git objects of commit `d8becb4e` and is not copied here.
- `materialize_kit.py` (stdlib only) rebuilds the standalone kit and checks every file against
  `MANIFEST.sha256`:

```bash
python kits/updated-top10-baselines-v1/materialize_kit.py --out /tmp/k --archive /tmp/k/kit.tar.gz
cd /tmp/k/updated-top10-baselines-v1-kit && sha256sum -c --quiet MANIFEST.sha256
cd src && python -m unittest discover -s tests          # numpy tests skip without numpy
```

The clone needs `d8becb4e`, so a shallow clone won't work. `tests/test_scored7_kit.py` runs the same rebuild
and the kit's tests. The rebuilt files match the original `kit.tar.gz` member for member. The archive's own
sha256 differs because the gzip header differs.

## What to check

- Prompt and scoring: [`baselines/prompts.py`](../../baselines/prompts.py) (`zs_prompt_v2`, `build_request`)
  and [`baselines/qwen_backend.py`](../../baselines/qwen_backend.py) (`QwenBackend.score_labels`: the
  log-likelihood of each answer `{"label": "<tag>"}<|im_end|>`). These files are unchanged since `d8becb4e`;
  pinned copies:
  [prompts.py](https://github.com/benaspinall1/audio-llm-prosody/blob/d8becb4ea829b997a3585744babf50609d3a7c5b/baselines/prompts.py),
  [qwen_backend.py](https://github.com/benaspinall1/audio-llm-prosody/blob/d8becb4ea829b997a3585744babf50609d3a7c5b/baselines/qwen_backend.py).
  The kit wraps the backend in [`padded_kit/models.py`](kit/src/padded_kit/models.py), which checks each
  20 kHz clip, resamples it to 16 kHz, and pins the model revision.
- Label order: `check, align, acknowledge, reply_y, reply_n, ready, uncodable`. This is the key order in
  [`hcrc_native_seven_v1.json`](kit/src/padded_kit/configs/hcrc_native_seven_v1.json). `calibrate.py` reads
  it back from each run's `metadata.json`, and both Sol reports list this order. The prediction integers
  come from `hcrc/label_index.json`, not from position: check 2, align 1, acknowledge 0, reply_y 11,
  reply_n 9, ready 8, uncodable 12.
- Calibration ([`padded_kit/calibrate.py`](kit/src/padded_kit/calibrate.py)): for each ok row,
  p = softmax of the seven log-probs.
  - `raw`: argmax p
  - `meannorm`: argmax p / m, where m is the mean p over that condition's ok **train** rows
  - `meannorm_prior`: argmax p / m × π, where π is the train tag frequency ((count + 1e-9) / total)
  - Selection: one rule for all conditions, the one with the highest mean macro-F1 over the four conditions
    on **eval**. Ties go to the earlier rule in the order above. Test is only scored. Failed rows
    (`missing_audio`, the 90 eval q6ec2 rows) count as wrong. Macro-F1 averages over the tags that occur in
    the scored split's truth. CIs use 2,000 conversation-level bootstrap resamples with seed 576.
  - Result: 3B chose `meannorm` and 7B chose `meannorm_prior`.

## Provenance

- Verified locally (2026-12-08):
  - The rebuild from this repo equals all 597 members of the `kit.tar.gz` prepared for Sol.
  - Recomputing calibration from the returned Sol diagnostics with the rebuilt `padded_kit.calibrate`
    reproduces both Sol `report.json` files, except the run-path field.
- Verified on Sol (2026-12-08):
  - The kit tree on Sol has all 595 manifest files, and each one's sha256 matches `MANIFEST.sha256`.
  - The Sol manifest matches this one.
  - The Sol backend file bytes match the git blobs.
  - Each Sol `RUN_INFO.json` records the same `KIT_INFO` (commit `d8becb4e`, 595 files).
- Models: 3B `Qwen/Qwen2.5-Omni-3B@f75b40e3`, 7B `Qwen/Qwen2.5-Omni-7B@ae9e1690`. The split is
  conversation-disjoint, not speaker-disjoint.
