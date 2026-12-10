# RQ2/RQ3 analyses on Qwen2.5-Omni-3B (updated split: seven tags, padded clips, test n = 2,667)

All intervals: conversation-level bootstrap, 2,000 resamples, seed 576, macro-F1 over the tags in the test truth.

| File | What it answers |
|---|---|
| `classifier.md` | Is tag information in the prosody? Logistic regression on word / prosody / context features, plus pitch-flattened features. |
| `probes_3b.md` | Does the 3B model encode it? Linear probes on hidden states, original vs flattened audio. |
| `zeroshot_3b.md` | Does zero-shot 3B use it? Flattening and transplant effects with meannorm calibration and a flattened control. |
| `compare_3b.md` | Paired tests between zero-shot 3B and the fine-tuned runs: accuracy, flattening/transplant drops, context effects. |
| `finetuned/` | Per-run test scores and plots. |

Fine-tuned runs (one seed each, SFT only, no DPO, audio encoder frozen):

- **E8 (`e8-matched`)**: LoRA + prosody adapter + twins + lexically matched, label-balanced batches (Sol job 3431475).
- **E7 (`e7-standard`)**: standard LoRA (`--no-prosody --no-twins --no-matched`, job 3431477).
- **E6 (`e6-textonly`)**: text-only LoRA (`--condition text_context`, job 3431656).

Analysis inputs (features, zero-shot scores, hidden states): Sol job 3431655, `runs/analysis-3431655`.

Headline results (audio only unless noted):

- Prosody adds to the word: classifier word+prosody − word = +0.078 [+0.038, +0.119].
- The 3B model encodes it: best probe (audio layer 12) beats the word lookup by +0.144 [+0.106, +0.175]; flattening costs the probe −0.037 [−0.063, −0.011].
- Zero-shot 3B uses it weakly: flattening −0.027, transplant −0.047; answers move to the twin's tag no more than with flattening alone (7.0% vs 7.5%).
- E8 relies on pitch more than zero-shot and E7: transplant drop 0.081 vs 0.047 (ZS) and 0.055 (E7), both differences significant.
- E8 is less accurate than E7: −0.054 audio only, −0.118 audio + context. This agrees with the multi-seed runs in `results/finetune_padded_top10` on main.
- Context helps after fine-tuning (E7 +0.048, E6 text +0.236) and hurts zero-shot (−0.046). E7 audio + context beats E6 text + context by +0.030 [+0.005, +0.058].

## Data and regeneration

The per-clip label scores behind these tables are committed, gzipped, in the same layout as the Sol run folders, so the classifier, zero-shot and comparison tables can be recomputed on a CPU without the audio:

- `analysis/features.jsonl.gz`: prosody, word and context features for every clip (classifier input).
- `analysis/zs3b_{eval,test,test_pitch_flat_v1,test_transplant_v1}/diagnostics.jsonl.gz`: zero-shot 3B label log-probabilities.
- `analysis/transplant_v1.jsonl.gz`: the transplant twins and the donor's tag.
- `finetuned/<run>/<test folder>/diagnostics.jsonl.gz`: each fine-tuned run's answers.

The scripts read a `.gz` copy when the plain file is absent. These commands reproduce `classifier.md`, `zeroshot_3b.md` and `compare_3b.md` exactly (the first two are written into `analysis/`):

```
pip install numpy scikit-learn scipy
python scripts/analysis/analyze.py classifier --run results/rq2_rq3_3b/analysis
python scripts/analysis/analyze.py zeroshot --run results/rq2_rq3_3b/analysis --model 3b \
    --counterfactuals results/rq2_rq3_3b/analysis/transplant_v1.jsonl
cd scripts/analysis && python compare_runs.py --analysis ../../results/rq2_rq3_3b/analysis \
    --e8 ../../results/rq2_rq3_3b/finetuned/e8-matched --e7 ../../results/rq2_rq3_3b/finetuned/e7-standard \
    --e6 ../../results/rq2_rq3_3b/finetuned/e6-textonly --out compare_3b.md
```

The probes need the hidden states (`states_3b`, 864 MB), which stay on Sol in `runs/analysis-3431655`:

```
python scripts/analysis/analyze.py probes --run runs/analysis-3431655 --model 3b
```
