# Six-tag label scoring: calibration chosen on the eval split

| Rule | text_only | text_context | audio_only | audio_context | Mean macro-F1 |
|---|---|---|---|---|---|
| raw | 29.2% / 0.217 | 34.5% / 0.280 | 26.1% / 0.119 | 17.7% / 0.087 | 0.176 |
| meannorm (chosen) | 37.9% / 0.366 | 39.7% / 0.396 | 41.7% / 0.384 | 35.8% / 0.332 | 0.369 |
| meannorm_prior | 29.2% / 0.230 | 47.1% / 0.385 | 41.0% / 0.243 | 41.5% / 0.181 | 0.260 |

Cells: eval accuracy / macro-F1.

Train mean of p (meannorm divides by this):

| Condition | check | align | acknowledge | reply_y | reply_n | ready |
|---|---|---|---|---|---|---|
| text_only | 0.166 | 0.319 | 0.387 | 0.017 | 0.054 | 0.058 |
| text_context | 0.146 | 0.322 | 0.406 | 0.039 | 0.060 | 0.027 |
| audio_only | 0.258 | 0.339 | 0.334 | 0.007 | 0.022 | 0.040 |
| audio_context | 0.260 | 0.373 | 0.289 | 0.009 | 0.032 | 0.036 |
| train prior | 0.001 | 0.096 | 0.421 | 0.268 | 0.067 | 0.146 |
