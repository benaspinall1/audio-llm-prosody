# Paired comparisons (conversation bootstrap, 2,000 resamples, seed 576, macro-F1)

Δ = first minus second. * marks a 95% CI that excludes 0. p is the two-sided bootstrap p.

### Systems on original audio, audio_only (E6 uses text_only)

Macro-F1 on shared clips: ZS 0.346, E7 0.638, E8 0.584, E6-text 0.419

| Comparison | n | Δ macro-F1 [95% CI] | p |
|---|---|---|---|
| E7 − ZS | 2667 | +0.292 [+0.263, +0.314] * | 0.0005 |
| E8 − ZS | 2667 | +0.238 [+0.202, +0.269] * | 0.0005 |
| E8 − E7 | 2667 | -0.054 [-0.086, -0.019] * | 0.0040 |
| E7 − E6-text | 2667 | +0.218 [+0.180, +0.251] * | 0.0005 |
| E8 − E6-text | 2667 | +0.165 [+0.133, +0.196] * | 0.0005 |

### Drop from pitch-flattened audio, audio_only (original − flat; clips with both versions)

Macro-F1 on shared clips: ZS 0.346, ZS-flat 0.319, E7 0.637, E7-flat 0.606, E8 0.584, E8-flat 0.537

| Comparison | n | Δ macro-F1 [95% CI] | p |
|---|---|---|---|
| ZS − ZS-flat | 2641 | +0.027 [+0.016, +0.038] * | 0.0005 |
| E7 − E7-flat | 2641 | +0.031 [+0.017, +0.048] * | 0.0005 |
| E8 − E8-flat | 2641 | +0.047 [+0.034, +0.061] * | 0.0005 |
| (E8 − E8-flat) − (E7 − E7-flat) | 2641 | +0.016 [-0.005, +0.035] | 0.1380 |
| (E7 − E7-flat) − (ZS − ZS-flat) | 2641 | +0.004 [-0.015, +0.026] | 0.6480 |
| (E8 − E8-flat) − (ZS − ZS-flat) | 2641 | +0.020 [+0.003, +0.037] * | 0.0250 |

### Drop from transplanted audio, audio_only (original − trans; clips with both versions)

Macro-F1 on shared clips: ZS 0.385, ZS-trans 0.337, E7 0.611, E7-trans 0.556, E8 0.545, E8-trans 0.464

| Comparison | n | Δ macro-F1 [95% CI] | p |
|---|---|---|---|
| ZS − ZS-trans | 2575 | +0.047 [+0.030, +0.068] * | 0.0005 |
| E7 − E7-trans | 2575 | +0.055 [+0.038, +0.072] * | 0.0005 |
| E8 − E8-trans | 2575 | +0.081 [+0.063, +0.100] * | 0.0005 |
| (E8 − E8-trans) − (E7 − E7-trans) | 2575 | +0.026 [+0.003, +0.050] * | 0.0340 |
| (E7 − E7-trans) − (ZS − ZS-trans) | 2575 | +0.008 [-0.015, +0.029] | 0.4730 |
| (E8 − E8-trans) − (ZS − ZS-trans) | 2575 | +0.034 [+0.013, +0.052] * | 0.0020 |

### Systems on original audio, audio_context (E6 uses text_context)

Macro-F1 on shared clips: ZS 0.299, E7 0.686, E8 0.568, E6-text 0.656

| Comparison | n | Δ macro-F1 [95% CI] | p |
|---|---|---|---|
| E7 − ZS | 2667 | +0.387 [+0.354, +0.412] * | 0.0005 |
| E8 − ZS | 2667 | +0.269 [+0.213, +0.307] * | 0.0005 |
| E8 − E7 | 2667 | -0.118 [-0.159, -0.088] * | 0.0005 |
| E7 − E6-text | 2667 | +0.030 [+0.005, +0.058] * | 0.0170 |
| E8 − E6-text | 2667 | -0.088 [-0.128, -0.054] * | 0.0005 |

### Drop from pitch-flattened audio, audio_context (original − flat; clips with both versions)

Macro-F1 on shared clips: ZS 0.298, ZS-flat 0.292, E7 0.685, E7-flat 0.668, E8 0.567, E8-flat 0.536

| Comparison | n | Δ macro-F1 [95% CI] | p |
|---|---|---|---|
| ZS − ZS-flat | 2641 | +0.006 [-0.003, +0.015] | 0.1900 |
| E7 − E7-flat | 2641 | +0.017 [+0.002, +0.032] * | 0.0300 |
| E8 − E8-flat | 2641 | +0.031 [+0.005, +0.048] * | 0.0340 |
| (E8 − E8-flat) − (E7 − E7-flat) | 2641 | +0.014 [-0.013, +0.035] | 0.2590 |
| (E7 − E7-flat) − (ZS − ZS-flat) | 2641 | +0.011 [-0.007, +0.029] | 0.2470 |
| (E8 − E8-flat) − (ZS − ZS-flat) | 2641 | +0.025 [-0.002, +0.043] | 0.0650 |

### Drop from transplanted audio, audio_context (original − trans; clips with both versions)

Macro-F1 on shared clips: ZS 0.339, ZS-trans 0.308, E7 0.654, E7-trans 0.625, E8 0.541, E8-trans 0.469

| Comparison | n | Δ macro-F1 [95% CI] | p |
|---|---|---|---|
| ZS − ZS-trans | 2575 | +0.031 [+0.017, +0.047] * | 0.0005 |
| E7 − E7-trans | 2575 | +0.029 [+0.017, +0.044] * | 0.0005 |
| E8 − E8-trans | 2575 | +0.072 [+0.052, +0.093] * | 0.0005 |
| (E8 − E8-trans) − (E7 − E7-trans) | 2575 | +0.043 [+0.022, +0.062] * | 0.0005 |
| (E7 − E7-trans) − (ZS − ZS-trans) | 2575 | -0.002 [-0.018, +0.016] | 0.8920 |
| (E8 − E8-trans) − (ZS − ZS-trans) | 2575 | +0.041 [+0.019, +0.064] * | 0.0005 |

### Context effect (with context − without), original audio

Macro-F1 on shared clips: E7+ctx 0.686, E7 0.638, E8+ctx 0.568, E8 0.584, ZS+ctx 0.299, ZS 0.346, E6+ctx 0.656, E6 0.419

| Comparison | n | Δ macro-F1 [95% CI] | p |
|---|---|---|---|
| E7+ctx − E7 | 2667 | +0.048 [+0.034, +0.064] * | 0.0005 |
| E8+ctx − E8 | 2667 | -0.016 [-0.048, +0.002] | 0.0850 |
| ZS+ctx − ZS | 2667 | -0.046 [-0.066, -0.026] * | 0.0005 |
| E6+ctx − E6 | 2667 | +0.236 [+0.211, +0.258] * | 0.0005 |
