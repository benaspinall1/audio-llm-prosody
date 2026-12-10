"""Target audio for the audio conditions.

The target clip should hold only the target move, but it is still checked
before use. The clip's length has to agree with the ``start`` and ``end`` in
the instance record, and the clip is cropped to the annotated target interval.
The context-window clips (``before/N.wav`` and so on) are not opened here.
Only files that exist locally are used.

Error messages are fixed strings without paths. Export paths contain the true
label, so they stay out of anything that gets written.
"""

import io
import math
import wave
from dataclasses import dataclass

from dialogue_data.audio import extract_audio
from dialogue_data.models import AudioSource

AUDIO_POLICY = "target_interval_v1"


class AudioInputError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status  # "missing_audio" or "input_error"


@dataclass(frozen=True)
class AudioInput:
    wav_bytes: bytes
    sample_rate: int
    channels: int
    num_frames: int
    start: float  # conversation-timeline bounds of the frames supplied
    end: float
    method: str  # "crop_exported_clip" or "extract_source"
    overlapping_context: int  # known context utterances overlapping the target interval

    def describe(self):
        return {"sample_rate": self.sample_rate, "channels": self.channels,
                "num_frames": self.num_frames, "start": self.start, "end": self.end,
                "method": self.method, "overlapping_context": self.overlapping_context}


def _finite(*values):
    return all(isinstance(v, (int, float)) and math.isfinite(v) for v in values)


def _frame(seconds, rate):
    return math.floor(seconds * rate + 1e-6)


def _crop_clip(path, clip_start, clip_end, start, end):
    if not _finite(clip_start, clip_end) or clip_end <= clip_start:
        raise AudioInputError("input_error", "exported clip lacks valid start/end bounds")
    try:
        with wave.open(str(path), "rb") as src:
            channels, width, rate, total = (src.getnchannels(), src.getsampwidth(),
                                            src.getframerate(), src.getnframes())
            if abs(total - (clip_end - clip_start) * rate) > 1.5:
                raise AudioInputError("input_error", "exported clip length disagrees with its metadata")
            # Exported clips can be up to two frames shorter than the annotated
            # interval (frame rounding when the clip is cut); the crop below is
            # clamped to the frames that exist.
            tolerance = 2.5 / rate
            if start < clip_start - tolerance or end > clip_end + tolerance:
                raise AudioInputError("input_error", "target interval lies outside the exported clip")
            first = min(max(0, _frame(start - clip_start, rate)), total)
            last = min(max(0, _frame(end - clip_start, rate)), total)
            if first >= last:
                raise AudioInputError("input_error", "target interval contains no audio frames")
            src.setpos(first)
            frames = src.readframes(last - first)
    except (wave.Error, EOFError):
        raise AudioInputError("input_error", "exported clip is not a readable WAV file") from None
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as dst:
        dst.setnchannels(channels)
        dst.setsampwidth(width)
        dst.setframerate(rate)
        dst.writeframes(frames)
    return (buffer.getvalue(), rate, channels, last - first,
            clip_start + first / rate, clip_start + last / rate)


# The padded-clip policy of the team's seven-tag runs (hcrc_native_seven_v1, from Tyler's
# kits/updated-top10-baselines-v1 padded_kit.audio): the whole padded speaker-channel wav.
PADDED_TARGET_POLICY = "padded_target_full_wav_v1"


def _whole_wav(path):
    """The file's bytes unchanged (no crop, no re-encode), as padded_kit.audio passes them."""
    try:
        data = path.read_bytes()
        with wave.open(io.BytesIO(data), "rb") as src:
            channels, rate, total = src.getnchannels(), src.getframerate(), src.getnframes()
    except (wave.Error, EOFError, OSError):
        raise AudioInputError("input_error", "padded clip is not a readable WAV file") from None
    if total == 0:
        raise AudioInputError("input_error", "padded clip has no audio frames")
    return data, rate, channels, total


def _padded_target_audio(example, start, end, overlapping):
    """The whole padded speaker-channel clip (``<instance>/padded/<instance>.padded.target.wav``).

    A pitch variant made from it (``<instance>/variants/<id>.wav``, set by
    ``baselines.data.with_variant``) is read whole the same way.
    """
    import json
    from dialogue_data.speaker_clip import padded_clip_path

    clip = example.audio.clip_path
    if clip is None:
        raise AudioInputError("missing_audio", "no exported clip")
    path = clip if clip.parent.name == "variants" else padded_clip_path(clip.parent)
    if not path.is_file():
        raise AudioInputError("missing_audio", "no padded clip on disk")
    data, rate, channels, frames = _whole_wav(path)
    sidecar = padded_clip_path(path.parent.parent if path.parent.name == "variants" else clip.parent)
    record = {}
    if sidecar.with_suffix(".json").is_file():
        try:
            record = json.loads(sidecar.with_suffix(".json").read_text())
        except ValueError:
            record = {}
    clip_start = record.get("start") if _finite(record.get("start"), 0) else start
    clip_end = record.get("end") if _finite(record.get("end"), 0) else end
    return AudioInput(data, rate, channels, frames, clip_start, clip_end, "padded_speaker_clip", overlapping)


def prepare_target_audio(example, config=None):
    """Return an ``AudioInput`` containing only the target interval, or raise AudioInputError.

    With ``audio_policy.name == "padded_target_full_wav_v1"`` in ``config`` the whole padded
    speaker-channel clip is returned instead (see ``_padded_target_audio``).
    """
    start, end = example.target_start, example.target_end
    if start is None or end is None:
        raise AudioInputError("input_error", "target has no aligned timing")
    if not _finite(start, end) or end <= start:
        raise AudioInputError("input_error", "target timing is invalid")
    overlapping = sum(1 for c in example.context
                      if c.start is not None and c.end is not None and c.start < end and c.end > start)
    if ((config or {}).get("audio_policy") or {}).get("name") == PADDED_TARGET_POLICY:
        return _padded_target_audio(example, start, end, overlapping)
    audio = example.audio
    if audio.clip_path is not None and audio.clip_path.is_file():
        data, rate, channels, frames, actual_start, actual_end = _crop_clip(
            audio.clip_path, audio.clip_start, audio.clip_end, start, end)
        method = "crop_exported_clip"
    elif audio.source_path is not None and audio.source_path.is_file():
        source = AudioSource(audio.audio_source_id or "source", audio.source_path,
                             audio.source_timeline_offset)
        try:
            clip = extract_audio(source, start, end)
        except (ValueError, wave.Error, EOFError):
            raise AudioInputError("input_error", "source recording does not cover the target") from None
        with wave.open(io.BytesIO(clip.data), "rb") as check:
            frames = check.getnframes()
        data, rate, channels = clip.data, clip.sample_rate, clip.channels
        actual_start, actual_end, method = clip.start, clip.end, "extract_source"
    else:
        raise AudioInputError("missing_audio", "no local exported clip or source recording")
    return AudioInput(data, rate, channels, frames, actual_start, actual_end, method, overlapping)
