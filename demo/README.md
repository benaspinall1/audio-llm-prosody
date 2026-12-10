# Live demo

A web page that plays test clips and shows how zero-shot Qwen2.5-Omni-3B, E7 (standard LoRA) and
E8 (matched LoRA) score them on the original, pitch-flattened and pitch-transplanted audio. The
models run on a Sol A100; the page opens in your local browser through an SSH tunnel.

## Run it

1. Connect to the ASU VPN.
2. On your laptop, from the repository root:

   ```bash
   ASURITE=<asurite> bash demo/connect.sh
   ```

   The script logs in once (one Duo push), submits `scripts/sol/demo.sbatch` from
   `/scratch/<asurite>/audio-llm-prosody` if no demo job is running (`SOL_REPO` changes the path),
   waits about 2-3 minutes for the three models to load, opens the tunnel and opens
   http://localhost:8765. Ctrl-C closes the tunnel; stop the job with `scancel` when you are done.
   The job's time limit is 2 hours.

The Sol checkout needs this branch (the script runs `git pull`), the exported clips in `exports/`
with their `variants/`, and the E7/E8 checkpoints in `runs/` (override with `E7=` and `E8=`).

## Using the page

Pick a clip on the left, choose *Audio only* or *Audio + context*, and play the three versions. The
table starts with the stored scores from the paper's runs; *Run live on Sol* recomputes them. Bars
are tag probabilities from the likelihood of each answer, and zero-shot scores use the paper's
meannorm calibration. The true tag is green and the donor tag of the transplant is orange.

Without Sol, `python -m demo.server --fake` serves the page with the stored scores only (no audio or
context).

## Files

- `select_clips.py` picks 32 test clips (two per tag for the three most common tags of six words,
  each with an accepted transplant twin, preferring clips where E8 follows the transplant) and
  writes `clips.json` with their stored scores from `results/rq2_rq3_3b/`.
- `server.py` loads the models and serves the page; requests are built with
  `baselines.prompts.build_request` and the seven-tag config, as in the paper's runs.
- `index.html` is the page; `connect.sh` is the laptop side.
