# Six-tag label scoring: calibration chosen on the eval split

| Rule | text_only | text_context | audio_only | audio_context | Mean macro-F1 |
|---|---|---|---|---|---|
| raw | 52.2% / 0.323 | 45.7% / 0.357 | 44.5% / 0.315 | 34.5% / 0.257 | 0.313 |
| meannorm | 33.5% / 0.320 | 40.8% / 0.390 | 32.6% / 0.326 | 34.4% / 0.332 | 0.342 |
| meannorm_prior (chosen) | 37.7% / 0.350 | 47.3% / 0.396 | 53.2% / 0.317 | 52.9% / 0.319 | 0.345 |

Cells: eval accuracy / macro-F1.

Train mean of p (meannorm divides by this):

| Condition | check | align | acknowledge | reply_y | reply_n | ready |
|---|---|---|---|---|---|---|
| text_only | 0.013 | 0.066 | 0.566 | 0.170 | 0.088 | 0.098 |
| text_context | 0.025 | 0.104 | 0.498 | 0.209 | 0.087 | 0.076 |
| audio_only | 0.042 | 0.209 | 0.390 | 0.158 | 0.056 | 0.146 |
| audio_context | 0.059 | 0.324 | 0.367 | 0.115 | 0.053 | 0.082 |
| train prior | 0.001 | 0.096 | 0.421 | 0.268 | 0.067 | 0.146 |
