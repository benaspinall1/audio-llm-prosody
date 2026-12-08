# Qwen/Qwen2.5-Omni-7B @ ae9e1690543ffd5c0221dc27f79834d0294cba00 (padded audio), seven-tag scored

Rule chosen on eval: **meannorm_prior** (eval mean macro-F1: raw 0.308, meannorm 0.353, meannorm_prior 0.380)

| condition | test acc | test macro-F1 [95% CI] | failed rows | raw F1 |
|---|---|---|---|---|
| text_only | 0.409 | 0.433 [0.404, 0.494] | 0 | 0.431 |
| text_context | 0.477 | 0.420 [0.388, 0.476] | 0 | 0.303 |
| audio_only | 0.545 | 0.335 [0.314, 0.383] | 0 | 0.269 |
| audio_context | 0.543 | 0.330 [0.306, 0.376] | 0 | 0.244 |
| train_majority_tag | 0.450 | 0.089 | | |
| word_train_majority_tag | 0.616 | 0.446 | | |

Differences (macro-F1, chosen rule):

- audio_only - text_only: -0.098 [-0.1243, -0.0648]
- audio_context - text_context: -0.090 [-0.1196, -0.0562]
- text_context - text_only: -0.013 [-0.0396, 0.0115]
- audio_context - audio_only: -0.005 [-0.0187, 0.0083]

Status counts: {"train": {"text_only": {"ok": 2791}, "text_context": {"ok": 2791}, "audio_only": {"ok": 2791}, "audio_context": {"ok": 2791}}, "eval": {"text_only": {"ok": 2664}, "text_context": {"ok": 2664}, "audio_only": {"missing_audio": 90, "ok": 2574}, "audio_context": {"missing_audio": 90, "ok": 2574}}, "test": {"text_only": {"ok": 2667}, "text_context": {"ok": 2667}, "audio_only": {"ok": 2667}, "audio_context": {"ok": 2667}}}
