# Seven-tag scored runs on the updated top-10 export (Qwen2.5-Omni 3B and 7B, Sol)

A small, self-contained code kit (no audio). It scores every answer `{"label": "<tag>"}<|im_end|>` by
log-likelihood for the seven tags in the updated split (acknowledge, reply_y, ready, align, reply_n, uncodable,
check) under four conditions (text_only, text_context, audio_only, audio_context) on train, eval and test.
Then it calibrates on CPU, chooses the rule on **eval**, and reports **test**.

- Code: `src/` is `git archive d8becb4e` (baselines, dialogue_data, hcrc, data_loader, data_writer;
  byte-identical, see `KIT_INFO.json`). The HCRC moves and timed-units XML used to rebuild context are included.
  `src/padded_kit/` and `sol/` are new.
- Audio (default `padded`): the whole `<instance>/padded/<instance>.padded.target.wav` (speaker channel, mono,
  20 kHz, target ± up to 0.15 s), passed byte-for-byte to the backend: no crop and no fallback to the original
  clip or the source mix. The backend resamples it to 16 kHz. Each request checks that the source is 20 kHz, the
  feature extractor expects 16 kHz, and the sample count is round(frames × 0.8) and finite.
  `--original` (`AUDIO_MODE=original`) uses the original `instance_N.wav` cropped to the target, also without the
  source fallback.
- The 90 eval rows from q6ec2 (truncated source mix) have no padded clip. They are written as `missing_audio`
  failures in the audio conditions and count as wrong in scoring. The gate requires the failures to be exactly
  these rows.
- Models (exact commits): 3B `Qwen/Qwen2.5-Omni-3B@f75b40e3da2003cdd6e1829b1f420ca70797c34e`,
  7B `Qwen/Qwen2.5-Omni-7B@ae9e1690543ffd5c0221dc27f79834d0294cba00`. Weights load with `local_files_only=True`.
- Prompt: `zs_prompt_v2`, unchanged from the earlier six-tag runs. The audio wording still says "the target
  interval only", although the padded clip adds up to 0.15 s on each side. Requests contain no sample id, move id,
  conversation id or path. Preflight checks every row.

## Needs on Sol (nothing is uploaded except this kit)

1. **Data**: the extracted `exports/` from `updated-top10-sol-v1/build/dist/exports.tar.gz` (archive sha256
   `375761d7…59e9`), already on Sol. Jobs look in `$DATA_ROOT`, then `/scratch/$USER/{updated-top10-sol-v1,
   updated-top10,audio-llm-prosody,alp-updated}` and `~/audio-llm-prosody`, then search `/scratch/$USER` up to
   depth 5. A folder is accepted only if its `exports/splits/test.json` has the updated split's sha256. If it's
   somewhere else, run `export DATA_ROOT=/path/holding/exports`.
2. **Env**: `$ENV_DIR`, else `/scratch/$USER/envs/qwen` (created by the repo's `scripts/sol/setup_qwen7b.sh`:
   torch, transformers 5.20.2, numpy), else `/scratch/$USER/envs/prosody`. The env must import
   `Qwen2_5OmniThinkerForConditionalGeneration`.
3. **Weights**: `$HF_HOME` (default `/scratch/$USER/hf`). Preflight checks the snapshot for the run's size, and the
   job stops there if it's missing.

## Commands (Sol login node)

```bash
cd /scratch/$USER && mkdir -p kit && tar -xzf kit.tar.gz -C kit     # after sha256sum -c kit.tar.gz.sha256
cd kit/updated-top10-baselines-v1-kit && sha256sum -c --quiet MANIFEST.sha256
bash sol/submit.sh check            # which env / data root / HF cache it found; both model snapshots
bash sol/submit.sh fetch both       # only if check shows a snapshot missing (CPU job, ~22 GB for 7B)
bash sol/submit.sh 3b smoke         # preflight (CPU) -> GPU smoke gate on 15 eval rows
bash sol/submit.sh 7b smoke
bash sol/submit.sh 3b full          # preflight -> smoke -> train/eval/test array -> calibrate (afterok chain)
bash sol/submit.sh 7b full
bash sol/status.sh
```

`full` repeats the preflight and smoke as the first links of its own chain, so it can be submitted directly.
Prefix `--after JOBID` to wait for another job, and use `GPU=a100:1` (the default) or another type to change the
GPU. The class QOS may cap `--time`. If sbatch rejects it, lower the time in `submit.sh` (7B 8 h/split,
3B 4 h/split; estimates, not measurements).

## What each gate checks

- **preflight** (`runs/preflight-<size>-<job>/PREFLIGHT.json`): split sha256. All 8,122 rows load, with context
  verified against the export. Tags are exactly the seven. The padded loader runs on every row, and the missing
  rows must equal the 90 flagged q6ec2 rows. Every clip passes the 20→16 kHz check. Leakage scan. The size's
  snapshot is cached, and its revision folder and sampling_rate are 16000.
- **smoke** (`runs/qwen<size>-scored7-padded-smoke-<stamp>/eval/` + `SMOKE_PASSED`): real model, 15 eval rows
  (two per tag where they exist, one check row, two q6ec2 rows) × 4 conditions. The gate requires 13 ok + 2
  missing_audio per audio condition, seven finite log-probs per ok row, 26 resample checks all at 20 kHz, the
  resolved snapshot equal to the pin, and `check_predictions` accepting the file.
- **full** (`runs/qwen<size>-scored7-padded-full-<stamp>/{train,eval,test}/`): the same gate on all rows.
  Expect eval audio conditions `{"ok": 2574, "missing_audio": 90}` and no other failures.
- **calibrate** (`.../calibration/report.md`, `report.json`, `test_predictions_<rule>.jsonl`): rules raw /
  meannorm / meannorm_prior. One rule is chosen by mean eval macro-F1 over conditions. Test gets accuracy and
  macro-F1 (over the tags in test truth, failures wrong) with 2,000 conversation-bootstrap CIs (seed 576),
  condition differences, and the train-majority and word-majority baselines.

## Bring the results back (small files; no audio)

```bash
tar -czf qwen3b-results.tgz runs/qwen3b-scored7-*  logs/kit-*      # likewise qwen7b
```
Copy through `soldtn`. Locally, `python -m padded_kit.calibrate --runs <run> --data-root <folder with exports/>
--out <new dir>` (numpy only) recomputes the report from the saved diagnostics.
