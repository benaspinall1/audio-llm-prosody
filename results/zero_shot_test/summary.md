# Qwen2.5-Omni-3B zero-shot, test split (2779 clips, 42 conversations)

| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| text_only | 29.1 (24.9-33.1) | 0.226 (0.213-0.237) |
| text_context | 38.3 (34.6-42.4) | 0.263 (0.248-0.278) |
| audio_only | 26.3 (22.6-30.3) | 0.115 (0.102-0.129) |
| audio_context | 18.4 (15.2-21.6) | 0.120 (0.104-0.135) |
| majority_label (train) | 41.9 (37.7-46.5) | 0.098 (0.091-0.106) |
| word_majority (train) | 62.9 (59.5-66.5) | 0.458 (0.435-0.478) |

| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| audio_only - text_only | -2.8 (-6.8 to +1.2) | -0.111 (-0.128 to -0.091) |
| text_context - text_only | +9.2 (+7.3 to +11.1) | +0.037 (+0.026 to +0.049) |
| audio_context - audio_only | -7.9 (-11.1 to -5.1) | +0.005 (-0.014 to +0.024) |
| audio_context - text_context | -19.9 (-23.5 to -16.6) | -0.143 (-0.166 to -0.123) |
