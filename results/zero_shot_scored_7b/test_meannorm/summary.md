# Qwen2.5-Omni-7B zero-shot, test split (2779 clips, 42 conversations)

| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| text_only | 34.1 (30.1-38.2) | 0.320 (0.295-0.344) |
| text_context | 42.2 (38.9-45.6) | 0.393 (0.371-0.415) |
| audio_only | 28.6 (24.8-32.2) | 0.297 (0.270-0.322) |
| audio_context | 29.9 (26.3-33.0) | 0.295 (0.271-0.318) |
| majority_label (train) | 41.9 (37.7-46.5) | 0.098 (0.091-0.106) |
| word_majority (train) | 62.9 (59.5-66.5) | 0.458 (0.435-0.478) |

| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| audio_only - text_only | -5.5 (-11.2 to -1.1) | -0.023 (-0.064 to +0.012) |
| text_context - text_only | +8.1 (+5.4 to +10.8) | +0.074 (+0.053 to +0.095) |
| audio_context - audio_only | +1.3 (-0.7 to +3.3) | -0.002 (-0.018 to +0.015) |
| audio_context - text_context | -12.3 (-17.3 to -8.5) | -0.098 (-0.132 to -0.069) |
