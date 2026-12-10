# Linear probes on Qwen2.5-Omni-3B hidden states (audio_only prompt)

Best layer on eval: audio layer 12 (C=0.001).

### All test clips

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| word majority tag (lookup) | 0.616 | 0.446 [0.417, 0.466] | ref |
| probe (best eval layer) | 0.650 | 0.590 [0.550, 0.618] | +0.144 [+0.106, +0.175] |

### Ambiguous words

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| word majority tag (lookup) | 0.616 | 0.446 [0.417, 0.466] | ref |
| probe (best eval layer) | 0.650 | 0.590 [0.550, 0.618] | +0.144 [+0.106, +0.175] |

### Same probe, original vs pitch-flattened audio (2641 matched clips)

| System | Acc | Macro-F1 [95% CI] |  Δ macro-F1 vs reference [95% CI] |
|---|---|---|---|
| original | 0.649 | 0.589 [0.549, 0.618] | ref |
| flattened | 0.631 | 0.552 [0.511, 0.590] | -0.037 [-0.063, -0.011] |

### Per layer

| kind | layer | eval F1 | test F1 | matched orig F1 | matched flat F1 |
|---|---|---|---|---|---|
| last | 0 | 0.089 | 0.089 | 0.089 | 0.089 |
| last | 4 | 0.575 | 0.555 | 0.555 | 0.538 |
| last | 8 | 0.582 | 0.588 | 0.588 | 0.560 |
| last | 12 | 0.579 | 0.583 | 0.584 | 0.552 |
| last | 16 | 0.564 | 0.591 | 0.592 | 0.550 |
| last | 20 | 0.570 | 0.603 | 0.604 | 0.560 |
| last | 24 | 0.574 | 0.611 | 0.610 | 0.569 |
| last | 28 | 0.577 | 0.593 | 0.593 | 0.564 |
| last | 32 | 0.588 | 0.594 | 0.594 | 0.564 |
| last | 36 | 0.607 | 0.609 | 0.608 | 0.572 |
| audio | 0 | 0.625 | 0.587 | 0.588 | 0.559 |
| audio | 4 | 0.652 | 0.596 | 0.596 | 0.560 |
| audio | 8 | 0.657 | 0.595 | 0.598 | 0.556 |
| audio | 12 | 0.660 | 0.590 | 0.589 | 0.552 |
| audio | 16 | 0.602 | 0.614 | 0.615 | 0.575 |
| audio | 20 | 0.597 | 0.611 | 0.612 | 0.562 |
| audio | 24 | 0.626 | 0.583 | 0.584 | 0.544 |
| audio | 28 | 0.591 | 0.618 | 0.619 | 0.563 |
| audio | 32 | 0.597 | 0.573 | 0.573 | 0.540 |
| audio | 36 | 0.587 | 0.596 | 0.597 | 0.571 |
