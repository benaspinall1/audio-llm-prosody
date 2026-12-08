# Qwen2.5-Omni-3B zero-shot, test split (2779 clips, 42 conversations)

| System | Accuracy % (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| text_only | 31.9 (28.2-35.6) | 0.230 (0.207-0.251) |
| text_context | 49.6 (45.8-53.6) | 0.399 (0.376-0.419) |
| audio_only | 40.5 (35.5-45.2) | 0.234 (0.211-0.256) |
| audio_context | 41.2 (36.1-46.5) | 0.181 (0.160-0.203) |
| majority_label (train) | 41.9 (37.7-46.5) | 0.098 (0.091-0.106) |
| word_majority (train) | 62.9 (59.5-66.5) | 0.458 (0.435-0.478) |

| Paired difference | Accuracy pp (95% CI) | Macro-F1 (95% CI) |
|---|---|---|
| audio_only - text_only | +8.6 (+3.7 to +13.4) | +0.004 (-0.024 to +0.032) |
| text_context - text_only | +17.7 (+15.0 to +20.5) | +0.169 (+0.148 to +0.190) |
| audio_context - audio_only | +0.8 (-0.8 to +2.4) | -0.053 (-0.070 to -0.035) |
| audio_context - text_context | -8.3 (-13.9 to -3.4) | -0.218 (-0.245 to -0.190) |
