# Zero-shot Qwen2.5-Omni-3B on original, pitch-flattened and transplanted test audio

Seven-tag label scoring; meannorm calibration (each tag's probability divided by its mean on eval, no labels used). Matched clips: both versions scored.

### audio_only: original vs pitch_flat_v1 (2641 clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.386 | 0.346 [0.321, 0.371] | ref |
| pitch_flat_v1 | 0.363 | 0.319 [0.297, 0.341] | -0.027 [-0.038, -0.016] |
| original (raw) | 0.192 | 0.161 [0.144, 0.178] | ref |
| pitch_flat_v1 (raw) | 0.186 | 0.153 [0.132, 0.173] | -0.009 [-0.019, +0.002] |

Flip rate 0.252; mean change in log p(true tag) -0.0193

### audio_only: original vs transplant_v1 (2575 clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.383 | 0.330 [0.305, 0.354] | ref |
| transplant_v1 | 0.325 | 0.289 [0.261, 0.318] | -0.040 [-0.058, -0.026] |
| original (raw) | 0.194 | 0.163 [0.146, 0.180] | ref |
| transplant_v1 (raw) | 0.162 | 0.138 [0.115, 0.160] | -0.025 [-0.043, -0.007] |

Flip rate 0.307; mean change in log p(true tag) -0.0463; moved to twin's tag 0.070 of 1895 (flattened control 0.075)

### audio_context: original vs pitch_flat_v1 (2641 clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.326 | 0.298 [0.282, 0.316] | ref |
| pitch_flat_v1 | 0.317 | 0.292 [0.278, 0.307] | -0.006 [-0.015, +0.003] |
| original (raw) | 0.155 | 0.098 [0.083, 0.113] | ref |
| pitch_flat_v1 (raw) | 0.147 | 0.088 [0.075, 0.102] | -0.011 [-0.019, -0.003] |

Flip rate 0.212; mean change in log p(true tag) -0.0100

### audio_context: original vs transplant_v1 (2575 clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.323 | 0.290 [0.275, 0.307] | ref |
| transplant_v1 | 0.285 | 0.264 [0.246, 0.280] | -0.026 [-0.040, -0.015] |
| original (raw) | 0.157 | 0.099 [0.084, 0.114] | ref |
| transplant_v1 (raw) | 0.141 | 0.081 [0.068, 0.094] | -0.018 [-0.029, -0.009] |

Flip rate 0.273; mean change in log p(true tag) -0.0321; moved to twin's tag 0.074 of 1988 (flattened control 0.0574)
