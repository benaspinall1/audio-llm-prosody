# Pitch-feature classifier (logistic regression, seven tags, updated split)

Test clips: 2667 (0 without usable audio get zero prosody features and a missing flag). Settings chosen on eval: word: C=10.0, weights=balanced; prosody: C=10.0, weights=None; word+prosody: C=0.1, weights=None; word+context: C=1.0, weights=balanced; word+context+prosody: C=1.0, weights=None.

### All test clips (reference: word only)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| word | 0.470 | 0.477 [0.439, 0.509] | ref |
| prosody | 0.510 | 0.323 [0.284, 0.365] | -0.154 [-0.200, -0.091] |
| word+prosody | 0.646 | 0.556 [0.505, 0.593] | +0.078 [+0.038, +0.119] |
| word+context | 0.573 | 0.565 [0.516, 0.615] | +0.087 [+0.050, +0.136] |
| word+context+prosody | 0.667 | 0.573 [0.521, 0.606] | +0.095 [+0.064, +0.121] |
| train majority tag | 0.450 | 0.089 [0.083, 0.095] | -0.389 [-0.423, -0.349] |
| word majority tag (lookup) | 0.616 | 0.446 [0.417, 0.466] | -0.032 [-0.058, -0.001] |

### Ambiguous words only (aye, ehm, mm, mmhmm, no, okay, right, uh-huh, yeah, yes)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| word | 0.470 | 0.477 [0.439, 0.509] | ref |
| prosody | 0.510 | 0.323 [0.284, 0.365] | -0.154 [-0.200, -0.091] |
| word+prosody | 0.646 | 0.556 [0.505, 0.593] | +0.078 [+0.038, +0.119] |
| word+context | 0.573 | 0.565 [0.516, 0.615] | +0.087 [+0.050, +0.136] |
| word+context+prosody | 0.667 | 0.573 [0.521, 0.606] | +0.095 [+0.064, +0.121] |
| train majority tag | 0.450 | 0.089 [0.083, 0.095] | -0.389 [-0.423, -0.349] |
| word majority tag (lookup) | 0.616 | 0.446 [0.417, 0.466] | -0.032 [-0.058, -0.001] |

### Context vs prosody (reference: word + context)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| word | 0.470 | 0.477 [0.439, 0.509] | -0.087 [-0.136, -0.050] |
| word+context | 0.573 | 0.565 [0.516, 0.615] | ref |
| word+prosody | 0.646 | 0.556 [0.505, 0.593] | -0.009 [-0.074, +0.042] |
| word+context+prosody | 0.667 | 0.573 [0.521, 0.606] | +0.008 [-0.049, +0.047] |

### prosody: original vs pitch-flattened features (2641 matched clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.511 | 0.323 [0.283, 0.366] | ref |
| flattened | 0.472 | 0.290 [0.257, 0.321] | -0.034 [-0.069, -0.010] |

### word+prosody: original vs pitch-flattened features (2641 matched clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.647 | 0.556 [0.506, 0.593] | ref |
| flattened | 0.644 | 0.563 [0.530, 0.591] | +0.007 [-0.026, +0.051] |

### word+context+prosody: original vs pitch-flattened features (2641 matched clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.669 | 0.574 [0.522, 0.608] | ref |
| flattened | 0.668 | 0.590 [0.555, 0.619] | +0.017 [-0.007, +0.057] |
