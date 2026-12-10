# Live demo

A web page that plays test clips and shows how the models answer:

- **Audio only** and **Audio + context**: zero-shot Qwen2.5-Omni-3B, E7 (standard LoRA) and E8
  (matched LoRA) on the original, pitch-flattened and pitch-transplanted audio.
- **Text only** and **Text + context**: zero-shot 3B and E6 (text-only LoRA) on the transcript,
  with and without the eight preceding words.

The models run on a Sol A100 and the page opens in your local browser through an SSH tunnel. Option A runs the
same page on any laptop with the stored scores and bundled audio.

## Option A: on any laptop (recommended for review)

```bash
git clone -b Prathyush-branch https://github.com/benaspinall1/audio-llm-prosody.git
cd audio-llm-prosody
python3 -m demo.server --stored --port 8766
```

Open http://localhost:8766. This needs only Python 3.9 or newer, with no packages, GPU or account.
It shows every clip with its audio (original, pitch-flattened and pitch-transplanted), the preceding
words, and the scores of all four models in all four conditions, taken from the paper's runs
(`results/rq2_rq3_3b/` and the zero-shot run behind `results/zero_shot_padded_top10/`). The only
thing it cannot do is recompute scores; that needs the GPU options below.

## Option B: live on Sol from the shared demo kit

The kit at `/scratch/vprathyu/prosody-demo-kit` holds the E6, E7 and E8 checkpoints and the 32
demo clips (about 400 MB), so you do not need the full data or your own fine-tuning runs. The kit
lives in Prathyush Vasa's scratch space; ask for read access if `ls /scratch/vprathyu/prosody-demo-kit` is
refused.

One-time setup, on Sol, in your own clone of this repository on `Prathyush-branch`:

```bash
ssh <asurite>@sol.asu.edu
cd /scratch/$USER && git clone -b Prathyush-branch https://github.com/benaspinall1/audio-llm-prosody.git
cd audio-llm-prosody && mkdir -p logs
sbatch --export=ALL,DEMO_ONLY=1 scripts/sol/prepare.sbatch   # Python env and Qwen weights (~12 GB), CPU job
```

Skip the setup if you have already run `prepare.sbatch` for fine-tuning. Then, each time, on your
laptop, connected to the ASU VPN, from the repository root:

```bash
ASURITE=<asurite> DEMO_KIT=/scratch/vprathyu/prosody-demo-kit bash demo/connect.sh
```

The script logs in once (one Duo push), submits `scripts/sol/demo.sbatch` from
`/scratch/<asurite>/audio-llm-prosody` if no demo job of yours is running (`SOL_REPO=<path>`
changes the path), waits for the four models to load, opens the tunnel and opens
http://localhost:8765. Loading takes 3 to 12 minutes, depending on how busy the scratch file
system is. Ctrl-C closes the tunnel. The job stops at its 2-hour limit; stop it earlier with
`scancel <job id>` (the script prints the command) so it does not use your GPU minutes.

### Outside the CSE 576 course

`scripts/sol/demo.sbatch` charges the GPU job to the course account (`class_cse57669240fall2026`,
QOS `class`). Reviewers outside the course can use their own Sol allocation instead; Slurm's
environment variables take priority over the script's settings:

```bash
ASURITE=<asurite> DEMO_KIT=/scratch/vprathyu/prosody-demo-kit \
  SBATCH_ACCOUNT=<account> SBATCH_QOS=<qos> bash demo/connect.sh
```

`sacctmgr show assoc user=$USER format=account,qos` on Sol lists the accounts and QOS you can use.
Read access to the kit works for any Sol user it is granted to, in this course or not.

## Option C: live on Sol from your own runs

If your checkout has `exports/` (with the `variants/` from `prepare.sbatch`) and the E6/E7/E8 runs
in `runs/`, leave out `DEMO_KIT`. Other runs can be named with `E6=`, `E7=` and `E8=`.

## Using the page

Pick a clip on the left, choose a condition, and play the three audio versions. The table starts
with the stored scores from the paper's runs; *Run live on Sol* recomputes them (the first live
score takes 12 to 17 s while the models warm up, then about 0.2 s each). Bars are tag probabilities
from the likelihood of each answer. Zero-shot scores use the paper's meannorm calibration (each
tag's probability divided by its mean over the training clips). The true tag is green and the donor
tag of the transplant is orange. A condition can be opened directly, e.g.
http://localhost:8765/#text_context.

Good clips for a short demo: "right", acknowledge (q1ec3.g.move.155), where E8 is right on the
original and flattened audio and follows the transplanted pitch to `ready`; and "mmhmm",
acknowledge (q3nc2.f.move.105), where E7 is right on every version and E8 changes its answer when
the pitch is altered. The 32 clips were selected and favour cases where E8 follows the transplant;
the paper's numbers cover all 2,667 test clips.

## Troubleshooting

- *The page says "server not reachable"*: the models are still loading, or the tunnel closed. Rerun
  `connect.sh`; it reuses a running job.
- *The job ends at once*: read `logs/prosody-demo-<job>.out` in your Sol checkout. A missing
  package or model means the one-time setup has not finished.
- *`squeue` or `sbatch` says "Socket timed out"*: Slurm on Sol is briefly unavailable; retry after
  a few seconds.

## Files

- `select_clips.py` picks the 32 test clips (two per tag for the three most common tags of six
  words, each with an accepted transplant twin, preferring clips where E8 follows the transplant)
  and writes `clips.json` with their stored scores from `results/rq2_rq3_3b/`.
  `zeroshot_text_scores.json` holds the zero-shot text scores for these clips, from the seven-tag
  zero-shot run behind `results/zero_shot_padded_top10/`.
- `server.py` loads the models and serves the page; requests are built with
  `baselines.prompts.build_request` and the seven-tag config, as in the paper's runs.
- `audio/` holds the 96 wavs the models receive (32 clips, three versions each) and
  `contexts.json` their preceding words, for Option A. The audio is cut from the HCRC Map Task
  corpus, licensed CC BY-NC-SA 2.5 (`hcrcmaptask.nxtformatv2-1/maptaskv2-1/00LICENSE.html`).
- `index.html` is the page; `connect.sh` is the laptop side; `scripts/sol/demo.sbatch` is the job.
