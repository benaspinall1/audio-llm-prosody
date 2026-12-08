# Listening test: Qwen2.5-Omni-3B zero-shot, test split

| Variant / condition | Clips | Accuracy orig -> variant (change, 95% CI) | Flip rate (95% CI) |
|---|---|---|---|
| pitch_flat_v1/audio_only | 2587 | 41.0 -> 39.7 (-1.3, -3.2 to +0.7) | 25.3 (23.6-27.1) |
| pitch_flat_v1/audio_context | 2587 | 36.4 -> 34.9 (-1.4, -2.7 to -0.2) | 24.2 (22.7-25.9) |
| transplant_v1/audio_only | 2364 | 39.9 -> 37.6 (-2.2, -4.2 to -0.5) | 28.9 (26.8-31.1) |
| transplant_v1/audio_context | 2364 | 37.2 -> 35.1 (-2.1, -3.7 to -0.3) | 26.7 (24.9-28.3) |

| Transplant / condition | Already twin's tag | Moved to twin's tag (95% CI) | Changed to another tag | Control: transplant vs flattened to twin's tag (difference, 95% CI) |
|---|---|---|---|---|
| audio_only | 25.0 | 7.2 (5.7-8.7), n=1772 | 23.5 | 7.2 vs 8.4 (-1.2, -2.8 to +0.2), n=1766 |
| audio_context | 20.7 | 6.7 (5.4-8.0), n=1874 | 21.4 | 6.7 vs 6.3 (+0.4, -0.7 to +1.7), n=1869 |
