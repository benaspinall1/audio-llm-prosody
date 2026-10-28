"""WAV extraction on a conversation timeline; no corpus filename assumptions."""

import array
import base64
import io
import math
import sys
import wave
from dataclasses import dataclass

from .models import AudioSource


@dataclass
class AudioClip:
    data: bytes
    start: float
    end: float
    sample_rate: int
    channels: int
    source_sample_rate: int
    source_channels: int
    channel: int | None

    def metadata(self):
        return {key: value for key, value in vars(self).items() if key != "data"}


def _resample(samples, channels, src_rate, dst_rate):
    """Original linear interpolation; retained for compatibility."""
    n_in = len(samples) // channels
    n_out = int(n_in * dst_rate / src_rate)
    out = array.array("h", bytes(2 * n_out * channels))
    step = src_rate / dst_rate
    for i in range(n_out):
        pos = i * step
        j = int(pos)
        frac = pos - j
        k = min(j + 1, n_in - 1)
        for c in range(channels):
            a, b = samples[j * channels + c], samples[k * channels + c]
            out[i * channels + c] = int(a + (b - a) * frac)
    return out


def extract_audio(source: AudioSource, start, end, padding=0.0, mono=False, rate=None, channel=None):
    """Return WAV bytes and actual source bounds, clipped to the available recording.

    Preserve source channels/rate unless explicitly requested. Channel indices are
    zero-based; speaker-to-channel associations must come from verified metadata.
    """
    if start is None or end is None:
        raise ValueError("audio extraction requires aligned timestamps")
    if not all(math.isfinite(v) for v in (start, end, padding, source.timeline_offset)):
        raise ValueError("timestamps and padding must be finite")
    if end <= start or padding < 0:
        raise ValueError("require start < end and nonnegative padding")
    if rate is not None and (not isinstance(rate, int) or rate <= 0):
        raise ValueError("sample rate must be a positive integer")
    if not source.available:
        raise FileNotFoundError(f"audio unavailable for {source.id!r}: {source.path}")
    with wave.open(str(source.path), "rb") as src:
        channels, width, framerate, nframes = (
            src.getnchannels(), src.getsampwidth(), src.getframerate(), src.getnframes())
        first = max(0, int((start - padding - source.timeline_offset) * framerate))
        last = min(nframes, int((end + padding - source.timeline_offset) * framerate))
        if first >= last:
            raise ValueError("requested interval does not overlap the recording")
        src.setpos(first)
        frames = src.readframes(last - first)

    source_rate, source_channels = framerate, channels
    if channel is not None and (not isinstance(channel, int) or not 0 <= channel < channels):
        raise ValueError(f"channel must be in 0..{channels - 1}")
    if mono and channel is None and channels > 2:
        raise ValueError("mono conversion supports at most two channels")
    if channel is not None or (mono and channels == 2) or (rate and rate != framerate):
        if width != 2:
            raise ValueError("channel/mono/rate conversion only supports 16-bit audio")
        samples = array.array("h", frames)
        if sys.byteorder == "big":
            samples.byteswap()
        if channel is not None:
            samples = samples[channel::channels]
            channels = 1
        if mono and channels == 2:
            samples = array.array("h", ((a + b) // 2 for a, b in zip(samples[0::2], samples[1::2])))
            channels = 1
        if rate and rate != framerate:
            samples = _resample(samples, channels, framerate, rate)
            framerate = rate
        if sys.byteorder == "big":
            samples.byteswap()
        frames = samples.tobytes()

    buf = io.BytesIO()
    with wave.open(buf, "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(width)
        dst.setframerate(framerate)
        dst.writeframes(frames)
    return AudioClip(buf.getvalue(), first / source_rate + source.timeline_offset,
                     last / source_rate + source.timeline_offset, framerate, channels,
                     source_rate, source_channels, channel)


def clip_to_base64(wav_bytes):
    return base64.b64encode(wav_bytes).decode("utf-8")
