# predictions_meannorm.jsonl vs greedy generation (predictions.jsonl), test split

| Condition | Accuracy %: greedy -> scored (gain, 95% CI) | Macro-F1: greedy -> scored (gain, 95% CI) |
|---|---|---|
| text_only | 29.1 -> 41.0 (+11.9, +8.1 to +15.8) | 0.226 -> 0.381 (+0.155, +0.124 to +0.183) |
| text_context | 38.3 -> 41.1 (+2.8, -1.2 to +6.7) | 0.263 -> 0.403 (+0.140, +0.116 to +0.161) |
| audio_only | 26.3 -> 39.4 (+13.1, +9.3 to +16.8) | 0.115 -> 0.375 (+0.260, +0.223 to +0.294) |
| audio_context | 18.4 -> 34.7 (+16.3, +13.6 to +19.1) | 0.120 -> 0.322 (+0.202, +0.178 to +0.227) |
