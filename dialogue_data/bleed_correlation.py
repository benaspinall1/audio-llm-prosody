"""Compare the talking channel with the other channel on a target span.

``check_instance_boundaries`` flags a span when the talking channel is not the
louder channel. This module asks whether the other channel is a delayed copy
of the talking channel. A high Pearson correlation at a small lag supports
mic bleed. A low correlation means the other channel does not match that voice.

The two signals are always the two different channels. When the talking
channel is the quieter one, the other channel is louder. The correlation still
uses both channels.
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

from .channel_map import ASSUMED_SPEAKER_CHANNELS
from .speaker_clip import (
    _context_rows, _read_stereo, check_instance_boundaries, intervals_overlap,
    partner_word_intervals, select_covering_window,
)

# A few metres of path difference at 20 kHz is well inside 20 ms.
DEFAULT_MAX_LAG_SECONDS = 0.02
# Same-voice bleed is a strong match, and the delay is only a few milliseconds.
SUPPORT_MIN_CORRELATION = 0.5
SUPPORT_MAX_LAG_SECONDS = 0.005


@dataclass(frozen=True)
class BleedCorrelation:
    move: str
    speaker: str
    talking_channel: int
    other_channel: int
    quieter_channel: int
    peak_correlation: float
    lag_samples: int
    lag_seconds: float
    lag_zero_correlation: float
    sample_rate: int
    n_samples: int
    boundary_flagged: bool
    solo: bool

    @property
    def supports_bleed(self):
        """True when the best match is strong and the lag is only a few milliseconds."""
        return (
            self.peak_correlation >= SUPPORT_MIN_CORRELATION
            and abs(self.lag_seconds) <= SUPPORT_MAX_LAG_SECONDS
        )


def normalized_cross_correlation(talking, other, max_lag):
    """Pearson correlation of ``talking`` with ``other`` at each lag.

    A positive lag means ``other`` is delayed: ``other[i + lag]`` lines up with
    ``talking[i]``. Return ``(peak, lag_samples, lag_zero)``. ``peak`` is the
    largest correlation inside ``-max_lag`` through ``max_lag``.
    """
    talking = [float(value) for value in talking]
    other = [float(value) for value in other]
    n = min(len(talking), len(other))
    if n < 2:
        raise ValueError("need at least two samples on each channel")
    if max_lag < 0:
        raise ValueError("max_lag must be non-negative")
    talking = talking[:n]
    other = other[:n]
    max_lag = min(max_lag, n - 2)
    best_r = None
    best_lag = 0
    lag_zero = None
    for lag in range(-max_lag, max_lag + 1):
        r = _pearson_at_lag(talking, other, lag)
        if lag == 0:
            lag_zero = r
        closer = best_r is not None and abs(r - best_r) <= 1e-12 and abs(lag) < abs(best_lag)
        if best_r is None or r > best_r + 1e-12 or closer:
            best_r = r
            best_lag = lag
    return best_r, best_lag, lag_zero


def instance_bleed_correlation(instance_dir, conversation, max_lag_seconds=DEFAULT_MAX_LAG_SECONDS):
    """Correlate the talking channel with the other channel on the target span.

    The span is the target interval in the instance JSON. The audio comes from
    the surrounding stereo wav that covers that interval. This function does
    not write a file.
    """
    instance_dir = Path(instance_dir)
    name = instance_dir.name
    record = json.loads((instance_dir / f"{name}.json").read_text())
    speaker = record["speaker_id"]
    if speaker not in ASSUMED_SPEAKER_CHANNELS:
        raise ValueError(f"speaker {speaker!r} is absent from the channel map")
    talking_channel = ASSUMED_SPEAKER_CHANNELS[speaker]
    other_channel = 1 - talking_channel
    windows = _context_rows(instance_dir, "surrounding")
    window = select_covering_window(windows, record["start"], record["end"], 0.0)
    if window is None:
        raise ValueError("no surrounding clip covers the target")
    rate, samples = _read_stereo(instance_dir / "surrounding" / window["audio"])
    nframes = len(samples) // 2
    first = max(0, int((record["start"] - window["start"]) * rate))
    last = min(nframes, int(math.ceil((record["end"] - window["start"]) * rate)))
    if last - first < 2:
        raise ValueError("target span has fewer than two samples")
    channels = [[], []]
    sums = [0.0, 0.0]
    for frame in range(first, last):
        for channel in (0, 1):
            value = samples[frame * 2 + channel]
            channels[channel].append(value)
            sums[channel] += value * value
    quieter = 0 if sums[0] < sums[1] else 1
    max_lag = int(max_lag_seconds * rate)
    peak, lag, lag_zero = normalized_cross_correlation(
        channels[talking_channel], channels[other_channel], max_lag)
    boundary = check_instance_boundaries(instance_dir, conversation)
    solo = not intervals_overlap(
        record["start"], record["end"], partner_word_intervals(conversation, speaker))
    return BleedCorrelation(
        move=record["move"],
        speaker=speaker,
        talking_channel=talking_channel,
        other_channel=other_channel,
        quieter_channel=quieter,
        peak_correlation=peak,
        lag_samples=lag,
        lag_seconds=lag / rate,
        lag_zero_correlation=lag_zero,
        sample_rate=rate,
        n_samples=last - first,
        boundary_flagged="speaker channel is not the louder channel" in boundary["mismatches"],
        solo=solo,
    )


def _pearson_at_lag(talking, other, lag):
    if lag >= 0:
        left = talking[:len(talking) - lag]
        right = other[lag:]
    else:
        left = talking[-lag:]
        right = other[:len(other) + lag]
    n = len(left)
    mean_left = sum(left) / n
    mean_right = sum(right) / n
    covariance = 0.0
    left_energy = 0.0
    right_energy = 0.0
    for x, y in zip(left, right):
        dx = x - mean_left
        dy = y - mean_right
        covariance += dx * dy
        left_energy += dx * dx
        right_energy += dy * dy
    if left_energy == 0.0 or right_energy == 0.0:
        return 0.0
    return covariance / math.sqrt(left_energy * right_energy)
