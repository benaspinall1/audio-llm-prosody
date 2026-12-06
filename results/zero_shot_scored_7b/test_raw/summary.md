# Qwen2.5-Omni-7B zero-shot, test split (2779 clips, 42 conversations)

| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| text_only | 51.0 (47.0-55.7) | 0.313 (0.295-0.332) |
| text_context | 46.9 (43.3-50.8) | 0.350 (0.328-0.371) |
| audio_only | 42.1 (37.4-46.7) | 0.297 (0.275-0.320) |
| audio_context | 32.5 (28.8-35.9) | 0.249 (0.228-0.269) |
| majority_label (train) | 41.9 (37.7-46.5) | 0.098 (0.091-0.106) |
| word_majority (train) | 62.9 (59.5-66.5) | 0.458 (0.435-0.478) |

| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| audio_only - text_only | -8.9 (-12.3 to -5.9) | -0.016 (-0.036 to +0.003) |
| text_context - text_only | -4.2 (-6.7 to -2.1) | +0.037 (+0.020 to +0.052) |
| audio_context - audio_only | -9.7 (-12.3 to -7.2) | -0.048 (-0.064 to -0.034) |
| audio_context - text_context | -14.4 (-18.3 to -10.6) | -0.102 (-0.129 to -0.073) |
