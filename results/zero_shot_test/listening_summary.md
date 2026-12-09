# Listening test: Qwen2.5-Omni-3B zero-shot, test split

| Variant / condition | Clips | Accuracy orig -> variant (change, 95% CI) | Flip rate (95% CI) |
|---|---|---|---|
| pitch_flat_v1/audio_only | 2587 | 27.8 -> 25.8 (-2.1, -2.9 to -1.4) | 11.1 (9.7-12.5) |
| pitch_flat_v1/audio_context | 2587 | 19.5 -> 17.4 (-2.1, -3.1 to -1.2) | 16.7 (15.3-18.2) |
| transplant_v1/audio_only | 2364 | 29.6 -> 28.3 (-1.3, -2.3 to -0.3) | 13.5 (11.8-15.3) |
| transplant_v1/audio_context | 2364 | 20.8 -> 19.4 (-1.4, -2.3 to -0.5) | 17.6 (15.7-19.6) |

| Transplant / condition | Already twin's tag | Moved to twin's tag (95% CI) | Changed to another tag | Control: transplant vs flattened to twin's tag (difference, 95% CI) |
|---|---|---|---|---|
| audio_only | 23.6 | 3.1 (2.4-3.9), n=1807 | 11.1 | 3.1 vs 1.9 (+1.2, +0.5 to +2.0), n=1802 |
| audio_context | 16.4 | 1.8 (1.2-2.6), n=1977 | 16.1 | 1.8 vs 1.7 (+0.1, -0.4 to +0.7), n=1970 |
