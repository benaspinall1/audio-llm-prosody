# Listening test: Qwen2.5-Omni-7B zero-shot, test split

| Variant / condition | Clips | Accuracy orig -> variant (change, 95% CI) | Flip rate (95% CI) |
|---|---|---|---|
| pitch_flat_v1/audio_only | 2587 | 51.2 -> 51.3 (+0.1, -0.6 to +0.8) | 4.2 (3.6-5.0) |
| pitch_flat_v1/audio_context | 2587 | 51.4 -> 51.4 (+0.0, -0.6 to +0.6) | 5.6 (4.7-6.5) |
| transplant_v1/audio_only | 2364 | 53.4 -> 53.3 (-0.1, -1.0 to +0.8) | 4.9 (3.8-6.1) |
| transplant_v1/audio_context | 2364 | 53.8 -> 53.5 (-0.4, -1.4 to +0.6) | 6.6 (5.4-7.8) |

| Transplant / condition | Already twin's tag | Moved to twin's tag (95% CI) | Changed to another tag | Control: transplant vs flattened to twin's tag (difference, 95% CI) |
|---|---|---|---|---|
| audio_only | 34.9 | 2.8 (1.8-4.2), n=1539 | 3.0 | 2.8 vs 2.4 (+0.5, -0.6 to +1.6), n=1535 |
| audio_context | 33.7 | 3.8 (2.8-4.9), n=1568 | 4.1 | 3.8 vs 3.3 (+0.5, -0.3 to +1.4), n=1563 |
