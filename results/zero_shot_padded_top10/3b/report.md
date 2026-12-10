# Qwen/Qwen2.5-Omni-3B @ f75b40e3da2003cdd6e1829b1f420ca70797c34e (padded audio), seven-tag scored

Rule chosen on eval: **meannorm** (eval mean macro-F1: raw 0.172, meannorm 0.313, meannorm_prior 0.227)

| condition | test acc | test macro-F1 [95% CI] | failed rows | raw F1 |
|---|---|---|---|---|
| text_only | 0.326 | 0.268 [0.237, 0.306] | 0 | 0.192 |
| text_context | 0.378 | 0.350 [0.329, 0.405] | 0 | 0.247 |
| audio_only | 0.383 | 0.342 [0.317, 0.397] | 0 | 0.161 |
| audio_context | 0.324 | 0.298 [0.282, 0.347] | 0 | 0.098 |
| train_majority_tag | 0.450 | 0.089 | | |
| word_train_majority_tag | 0.616 | 0.446 | | |

Differences (macro-F1, chosen rule):

- audio_only - text_only: +0.074 [0.0416, 0.1115]
- audio_context - text_context: -0.052 [-0.0787, -0.0286]
- text_context - text_only: +0.083 [0.0598, 0.1073]
- audio_context - audio_only: -0.044 [-0.0642, -0.0244]

Status counts: {"train": {"text_only": {"ok": 2791}, "text_context": {"ok": 2791}, "audio_only": {"ok": 2791}, "audio_context": {"ok": 2791}}, "eval": {"text_only": {"ok": 2664}, "text_context": {"ok": 2664}, "audio_only": {"missing_audio": 90, "ok": 2574}, "audio_context": {"missing_audio": 90, "ok": 2574}}, "test": {"text_only": {"ok": 2667}, "text_context": {"ok": 2667}, "audio_only": {"ok": 2667}, "audio_context": {"ok": 2667}}}
