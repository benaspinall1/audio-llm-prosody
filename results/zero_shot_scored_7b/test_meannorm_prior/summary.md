# Qwen2.5-Omni-7B zero-shot, test split (2779 clips, 42 conversations)

| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| text_only | 39.5 (36.2-42.8) | 0.347 (0.326-0.367) |
| text_context | 48.8 (45.3-52.4) | 0.404 (0.378-0.427) |
| audio_only | 48.9 (43.0-54.8) | 0.286 (0.261-0.313) |
| audio_context | 49.0 (43.3-54.7) | 0.306 (0.279-0.333) |
| majority_label (train) | 41.9 (37.7-46.5) | 0.098 (0.091-0.106) |
| word_majority (train) | 62.9 (59.5-66.5) | 0.458 (0.435-0.478) |

| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| audio_only - text_only | +9.4 (+3.6 to +15.2) | -0.061 (-0.094 to -0.025) |
| text_context - text_only | +9.4 (+7.0 to +11.9) | +0.057 (+0.041 to +0.075) |
| audio_context - audio_only | +0.1 (-0.8 to +1.1) | +0.019 (+0.008 to +0.032) |
| audio_context - text_context | +0.2 (-4.9 to +5.1) | -0.098 (-0.129 to -0.066) |
