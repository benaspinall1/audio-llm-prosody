# Fine-tuning (`finetune/`)

Counterfactual prosody training of Qwen2.5-Omni-3B (proposal section 3.2), run
on ASU Sol as Slurm batch jobs. Prompts, labels and the answer format are the
baselines' own (`baselines/prompts.py`, `zs_prompt_v2`), so a fine-tuned
checkpoint is evaluated by the same runner as the zero-shot runs.

## Running it on Sol

Connect to the ASU Cisco VPN first; SSH asks for a Duo push.

```bash
ssh <asurite>@sol.asu.edu
cd /scratch/$USER
git clone git@github.com:benaspinall1/audio-llm-prosody.git
cd audio-llm-prosody
mkdir -p logs && sbatch scripts/sol/download_data.sbatch   # once: the data (~40 GB), separate job
bash scripts/sol/submit.sh --smoke     # after the download finishes: prepare + a short training run
bash scripts/sol/submit.sh --no-prepare   # after the smoke run looks right: 3 seeds
bash scripts/sol/status.sh             # any time: queue, newest log lines, last validation scores
```

The repository lives in scratch, so the environment, weights (~12 GB), recordings
and clips all land in `/scratch/$USER`. You can log out once a job is queued.
Slurm emails your ASU address when a job ends or fails. To queue fine-tuning
behind a running download: `bash scripts/sol/submit.sh --smoke --after <download job id>`.

| Script | Resources | What it does |
|---|---|---|
| `download_data.sbatch` | CPU, `public`, 24 h | all HCRC recordings, `download_all(top_n=10)`, split files |
| `prepare.sbatch` | CPU, `htc`, 4 h | Python packages, pinned weights, `finetune.prepare`; stops if the data is missing |
| `train.sbatch` | 1 A100, `public`, 12 h, array 0-2 (seeds) | SFT, DPO, then test-split evaluation, scores and charts |
| `submit.sh` | login node | submits prepare, then training with `--dependency=afterok` |
| `env.sh` | sourced by the jobs | activates (or creates) the mamba env in `/scratch/$USER/envs/prosody` |

The download and prepare jobs skip work already on disk, so a timed-out job can be resubmitted.
Scratch is not backed up, and files not accessed for 90 days are deleted; copy results you
want to keep (`runs/*/plots`, `scores.json`) elsewhere.
Override a resource on the command line, e.g. `sbatch --gres=gpu:h100:1 scripts/sol/train.sbatch`.

## Pipeline

1. **Prepare** (`python -m finetune.prepare`). Per-speaker log-F0 and energy statistics
   (`exports/prosody/speaker_stats.json`). A `pitch_flat_v1` variant of every clip. A
   `transplant_v1` twin for every clip whose word occurs with another label in the same
   split. The partner is from the same speaker if possible, then the same conversation,
   then anyone in the split. The partner's contour is time-normalized, moved to the target
   speaker's range and resynthesized with PSOLA (Praat). Each output is re-tracked and kept only if its
   pitch is within 1.5 (flat) or 2 (transplant) semitones of the intended contour.
   Variants are saved with `DataWriter.write_variant`. Every attempt is listed in
   `exports/counterfactuals/<variant>.jsonl`.
2. **SFT** (`python -m finetune.train sft`). LoRA rank 16, alpha 32, on the language model's
   attention and MLP projections, plus the prosody adapter (~1M parameters: 1-D convolutions
   and an MLP over speaker-normalized log-F0, voicing, energy, delta-F0 and duration, pooled to
   8 soft tokens placed right after the audio tokens). The audio encoder stays frozen.
   Batches are lexically matched (one word form per batch) and, with `--balanced`, label-balanced (each epoch,
   a word's clips are resampled so its tags are equally frequent; off by default), and a clip and its twin share a
   batch. The settings are lr 1e-4 (adapter 1e-3), 2 epochs, batch 8 x 2 accumulation and
   condition `audio_context`.
3. **DPO** (`python -m finetune.train dpo --init <sft>/best`). For each clip with a twin, in both
   directions: chosen = this audio's label, rejected = the other one. lr 5e-6, beta 0.1, 1 epoch.
   The reference log-probabilities are the SFT checkpoint's, computed once.
4. **Evaluate**. After each epoch: greedy answers on the validation split. `best/` has the highest
   macro-F1 on the original clips, and the log also reports the twin flip rate. On the test split:
   `python -m baselines --backend finetuned --checkpoint <dir>` on the original audio, and with
   `--audio-variant pitch_flat_v1` / `transplant_v1`. `python -m finetune.score` then gives
   macro-F1, the flip rate and how often the answer follows the twin's label.

`--audio-variant` also works with `--backend qwen`, which gives the zero-shot model's
listening curve on the same flattened and transplanted clips.

## Outputs

`runs/<name>-seed<k>-<job>/`: `sft/` and `dpo/` (each has `log.jsonl`, `best/`, `last/`), and
`test/`, `test_pitch_flat_v1/`, `test_transplant_v1/` (baseline-format `predictions.jsonl`,
`metadata.json`, `scores.json`). A checkpoint folder holds the LoRA weights,
`prosody_adapter.pt`, `speaker_stats.json` and `finetune_config.json`.

Charts (`python -m finetune.plots RUN [RUN ...]`, also run by the job after SFT, after DPO
and at the end) go to `RUN/plots/`:

| File | Shows |
|---|---|
| `training_loss.png` | SFT loss, DPO loss, DPO reward accuracy per step |
| `validation.png` | validation macro-F1/accuracy and twin flip rate at each evaluation |
| `test_vs_zero_shot.png` | test macro-F1 per condition, zero-shot vs fine-tuned, with the majority-label line |
| `listening.png` | original vs pitch-flattened audio; flip rate and twin-label rate on transplants |
| `confusion_audio_*.png` | true vs predicted labels on the test split |

`runs/<name>-summary-<job>/seeds_summary.png` has the mean ± sd over seeds.

## Ablations

Set these as environment variables when submitting `train.sbatch`:

| Run | Variables |
|---|---|
| B3 (standard LoRA) | `NAME=b3 SFT_ARGS="--no-prosody --no-twins --no-matched" SKIP_DPO=1` |
| no prosody adapter | `NAME=noadapter SFT_ARGS="--no-prosody"` |
| no twins | `NAME=notwins SFT_ARGS="--no-twins" SKIP_DPO=1` (DPO needs twins) |
| no lexical matching | `NAME=nomatch SFT_ARGS="--no-matched"` |
| matched, label-balanced (E8) | `NAME=balanced SFT_ARGS="--balanced"` |
| SFT only | `NAME=sftonly SKIP_DPO=1` |

## Differences from the proposal

- Data is HCRC Map Task with its native move labels, not SwDA. `train.sbatch` uses the seven-tag
  padded split (`hcrc_native_seven_v1.json`); `python -m finetune.train` on its own still defaults to
  `hcrc_native_proposed_v1.json`, so pass `--config` when running it directly.
- The training loop is written directly in PyTorch + PEFT rather than LLaMA-Factory, because
  the prosody tokens are written into the input embeddings by a forward hook.
- Not built yet: the projector-only LoRA comparison, LibriSpeech WER retention, the B1/B2/B4
  baselines, and the "false flip" check on same-label transplants.
