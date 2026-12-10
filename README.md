# When Words Aren't Enough: Prosody-Aware Intent Understanding in AudioLLMs

Short responses such as "right", "okay" or "mmhmm" can acknowledge, answer, or signal readiness, and often only the voice separates these functions. This repository tests whether audio language models (AudioLLMs) use that prosody. We classify the dialogue act of one-word responses from the HCRC Map Task corpus with Qwen2.5-Omni (3B and 7B), measure how much the audio and the preceding dialogue contribute, and fine-tune the 3B model to rely more on pitch.

CSE 576 course project, Arizona State University: Tyler Sheets, Prathyush Vasa, Benjamin Aspinall, Juan Koshy Roshan and Baaz Jhaj.

## Research questions

- **RQ1 (Failure).** As an utterance shrinks from a full sentence to a single word, how much does intent accuracy drop for AudioLLMs, and do they outperform text-only LLMs given the same transcript?
- **RQ2 (Prosody use).** Do AudioLLMs actually use prosody to infer intent? We test this with pitch-flattened audio, same-word pairs with different intents, and linear probes of internal representations.
- **RQ3 (Context).** How much does the preceding dialogue recover intent, and does it complement or override prosody?
- **RQ4 (Fix).** Does lexically matched LoRA fine-tuning plus DPO increase prosody use in this ~3B model, and do ablations attribute any gains to audio rather than to text or context?

## Benchmark

The benchmark contains 8,122 one-word responses from the HCRC Map Task. A word is kept for a tag when moves of that word with that tag occur in at least ten conversations, and only if it clears that bar under more than one tag. This leaves ten words: *right, okay, uh-huh, yeah, mmhmm, no, yes, aye, ehm* and *mm*. The moves carry seven native dialogue-act tags, `uncodable` included. Conversations are split 80/10/10 so that a conversation never appears in two splits, and the test split holds 2,667 moves. Each clip is cut from the speaker's own channel and padded by up to 0.15 s (`baselines/configs/hcrc_native_seven_v1.json`). Every model is evaluated under four input conditions: text only, text + context, audio only, and audio + context. The context is the eight preceding words as text, with speaker labels. Audio conditions never receive the target transcript.

Two audio controls are derived from each clip with Praat. A pitch-flattened copy (`pitch_flat_v1`) removes the F0 contour. A pitch-transplanted twin (`transplant_v1`) gives the clip the contour of the same word spoken with a different tag. A model that uses pitch should lose accuracy on the flattened copy and move toward the donor's tag on the twin.

## Main results

All scores are macro-F1 on the test split. Confidence intervals come from a conversation-level bootstrap.

| Model | Text + context | Audio only | Audio + context |
|---|---:|---:|---:|
| Per-word training majority | 0.446 | 0.446 | 0.446 |
| Zero-shot 3B (calibrated) | 0.350 | 0.342 | 0.298 |
| Zero-shot 7B (calibrated) | 0.420 | 0.335 | 0.330 |
| Standard LoRA, 3B (B3) | 0.412 | 0.659 | 0.691 |
| Full method, 3B (matched LoRA + twins + DPO, 3 seeds) | 0.434 | 0.608 | 0.618 |

- **RQ1.** Zero-shot, neither model exceeds the per-word majority baseline, and audio does not reliably outperform the transcript. All clips are one word long, so the answer covers only the single-word end of the length range.
- **RQ2.** The signal carries intent beyond the word: a classifier on word + prosody features gains 0.078 [0.038, 0.119] over the word alone. The 3B model encodes it, as a linear probe on its audio layer 12 beats the word lookup by 0.144. However, the zero-shot answer does not act on it. Flattening costs 0.027, and transplanted contours move the answer to the donor's tag no more often than flattening does (7.0% vs. 7.5%).
- **RQ3.** Context hurts zero-shot 3B on audio (-0.046) and helps after fine-tuning (E7 +0.048).
- **RQ4.** The full method does not exceed standard LoRA. The matched run E8 relies on pitch more than zero-shot 3B and E7 (transplant drop 0.081 vs. 0.047 and 0.055) but is less accurate than E7. Most of the gain over zero-shot comes from learning the task from words and context: the text-only LoRA E6 reaches 0.656 on text + context, and the audio model adds 0.030 [0.005, 0.058]. Flattening the pitch costs every model less than 0.05.

Full tables are in [`results/zero_shot_padded_top10/`](results/zero_shot_padded_top10/README.md) (zero-shot), [`results/finetune_padded_top10/summary.md`](results/finetune_padded_top10/summary.md) (B3, the full method and its ablations) and [`results/rq2_rq3_3b/`](results/rq2_rq3_3b/README.md) (classifier, probes, zero-shot pitch tests, and the E6/E7/E8 comparison). The per-clip scores behind the last folder are committed, so its tables can be recomputed on a CPU. `results/initial_zero_shot/`, `results/zero_shot_test/`, `results/zero_shot_scored/` and `results/zero_shot_scored_7b/` hold earlier runs on the six-tag midterm cohort, which included *well* and *now*; they are kept for reference and are not comparable with the final split.

## Repository layout

| Path | Contents |
|---|---|
| `hcrc/`, `dialogue_data/` | Map Task download, move labels and alignment, speaker-channel clip extraction |
| `data_loader.py`, `data_writer.py` | Read and write API for clips, splits and audio variants ([docs/data_pipeline.md](docs/data_pipeline.md)) |
| `baselines/` | Zero-shot runner: prompts, the four conditions, the Qwen backend, label scoring ([docs/zero_shot_baselines.md](docs/zero_shot_baselines.md)) |
| `finetune/` | Prosody features, pitch variants, LoRA SFT and DPO, scoring and plots ([docs/finetuning.md](docs/finetuning.md)) |
| `scripts/analysis/` | RQ2/RQ3 analyses: feature extraction, hidden states, classifier, probes, run comparison |
| `scripts/zero_shot/` | Scoring, calibration and figures for the zero-shot runs (CPU only) |
| `scripts/sol/` | Slurm jobs for ASU Sol: data download, preparation, training, zero-shot and analysis |
| `kits/updated-top10-baselines-v1/` | The code that produced the seven-tag zero-shot results |
| `demo/` | Live web demo: zero-shot 3B, E7 and E8 on Sol, viewed through an SSH tunnel ([demo/README.md](demo/README.md)) |
| `results/` | Committed scores, reports and figures (each folder has its own README) |
| `tests/` | Unit tests |
| `docs/` | Pipeline, baseline, fine-tuning and channel-mapping documentation |

The clips (`exports/`), Sol logs (`logs/`) and run folders (`runs/`) are not committed.

## Getting started

Use Python 3.10 or newer from the repository root. The unit tests need only the standard library and the corpus files in the checkout:

```bash
python -m unittest discover -s tests
python -m baselines --backend fake --fixture --conditions all --output <new-dir>   # pipeline check, no model
```

The committed zero-shot scores can be recomputed on a CPU from the prediction files:

```bash
pip install numpy scikit-learn matplotlib
python scripts/zero_shot/score_test_split.py
```

The model runs need a GPU. The model's dependencies are in `baselines/requirements-qwen.txt` and `finetune/requirements-sol.txt`. On ASU Sol, the full pipeline is:

```bash
mkdir -p logs && sbatch scripts/sol/download_data.sbatch   # once: recordings and clips (~40 GB)
bash scripts/sol/submit.sh --smoke                          # preparation and a short training run
NAME=b3 SFT_ARGS="--no-prosody --no-twins --no-matched" SKIP_DPO=1 sbatch scripts/sol/train.sbatch
sbatch scripts/sol/analysis.sbatch                          # RQ2/RQ3 analyses on 3B
```

[docs/finetuning.md](docs/finetuning.md) lists every training run and ablation, and [`results/rq2_rq3_3b/README.md`](results/rq2_rq3_3b/README.md) gives the commands that regenerate the analysis tables.

## Live demo

[`demo/`](demo/README.md) is a web page that plays 32 test clips and shows how zero-shot 3B, E6, E7 and E8 answer on the transcript, the original audio, and the pitch-flattened and pitch-transplanted audio. It runs on any laptop with Python 3.9 or newer and nothing else installed:

```bash
python3 -m demo.server --stored --port 8766     # then open http://localhost:8766
```

This mode shows the audio, the preceding words and the paper's stored scores for every model and condition. To recompute the scores live on a Sol A100 (ASU VPN and a Sol account needed), see [demo/README.md](demo/README.md).

## Limitations

All clips are a single word, so the benchmark cannot show how accuracy changes with utterance length. The speakers are mostly Glasgow English speakers, who often end statements with a rise, so the pitch patterns may not transfer to other varieties. Two tags are very rare in test (`check`, 3 moves; `uncodable`, 16), and macro-F1 is sensitive to them. The E6, E7 and E8 runs use one seed each. The 7B model was evaluated zero-shot only, and fine-tuning it is left to future work.

## License

The code in this repository is released under the MIT License; see [LICENSE](LICENSE). The license covers the team's own code, documentation and result files. It does not cover third-party material, which keeps its own terms:

- The HCRC Map Task Corpus annotations in `hcrcmaptask.nxtformatv2-1/` are released under the Creative Commons Attribution-NonCommercial-ShareAlike 2.5 License; see [`00LICENSE.html`](hcrcmaptask.nxtformatv2-1/maptaskv2-1/00LICENSE.html) and [`00README.txt`](hcrcmaptask.nxtformatv2-1/maptaskv2-1/00README.txt). The corpus audio is not included in this repository.
- Qwen2.5-Omni-3B and Qwen2.5-Omni-7B are downloaded from Hugging Face at run time and are used under the license on each model's page.

© 2026 Tyler Sheets, Prathyush Vasa, Benjamin Aspinall, Juan Koshy Roshan and Baaz Jhaj

Developed as a course project for **CSE 576: Topics in NLP, Fall 2026**, at **Arizona State University**.
Course instructor: **Dr. Vivek Gupta**.
