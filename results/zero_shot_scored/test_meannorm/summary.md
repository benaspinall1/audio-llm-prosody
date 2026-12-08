# Qwen2.5-Omni-3B zero-shot, test split (2779 clips, 42 conversations)

| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| text_only | 41.0 (37.1-45.1) | 0.381 (0.350-0.410) |
| text_context | 41.1 (37.6-44.7) | 0.403 (0.378-0.427) |
| audio_only | 39.4 (34.0-44.3) | 0.375 (0.335-0.410) |
| audio_context | 34.7 (30.3-38.6) | 0.322 (0.294-0.350) |
| majority_label (train) | 41.9 (37.7-46.5) | 0.098 (0.091-0.106) |
| word_majority (train) | 62.9 (59.5-66.5) | 0.458 (0.435-0.478) |

| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| audio_only - text_only | -1.6 (-8.3 to +4.5) | -0.006 (-0.059 to +0.048) |
| text_context - text_only | +0.1 (-2.4 to +2.8) | +0.022 (+0.005 to +0.044) |
| audio_context - audio_only | -4.8 (-7.6 to -1.8) | -0.052 (-0.078 to -0.023) |
| audio_context - text_context | -6.4 (-12.3 to -1.9) | -0.081 (-0.119 to -0.043) |
