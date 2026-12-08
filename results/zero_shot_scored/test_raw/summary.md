# Qwen2.5-Omni-3B zero-shot, test split (2779 clips, 42 conversations)

| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| text_only | 30.7 (26.9-34.5) | 0.211 (0.192-0.230) |
| text_context | 35.7 (32.4-39.4) | 0.282 (0.266-0.301) |
| audio_only | 27.5 (23.8-30.9) | 0.132 (0.118-0.147) |
| audio_context | 19.1 (16.1-22.1) | 0.095 (0.083-0.106) |
| majority_label (train) | 41.9 (37.7-46.5) | 0.098 (0.091-0.106) |
| word_majority (train) | 62.9 (59.5-66.5) | 0.458 (0.435-0.478) |

| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| audio_only - text_only | -3.2 (-6.7 to +0.2) | -0.079 (-0.096 to -0.064) |
| text_context - text_only | +5.1 (+4.0 to +6.3) | +0.071 (+0.054 to +0.087) |
| audio_context - audio_only | -8.3 (-10.6 to -6.3) | -0.037 (-0.048 to -0.027) |
| audio_context - text_context | -16.6 (-20.9 to -12.6) | -0.187 (-0.207 to -0.169) |
