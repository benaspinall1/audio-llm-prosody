"""Target audio for the padded-clip runs.

``padded`` (default): the whole ``<instance>/padded/<instance>.padded.target.wav``
written by ``python -m dialogue_data.speaker_clip padded`` (speaker channel, mono,
16-bit, 20 kHz, target interval plus up to 0.15 s each side). The file's bytes go
to the backend unchanged: no crop, no re-encode. A missing padded clip is
``missing_audio``; there is no fallback to the original clip or the source mix.

``original``: the exported ``instance_N.wav`` (stereo) cropped to the annotated
target interval, as ``baselines.audio_input.prepare_target_audio`` does, with the
source-recording fallback switched off.

Error messages are fixed strings without paths: export paths start with the true tag.
"""

import hashlib
import math
import wave
from dataclasses import dataclass, replace

from baselines.audio_input import AudioInput, AudioInputError, prepare_target_audio
from dialogue_data.speaker_clip import padded_clip_path

SOURCE_RATE = 20000  # every exported clip in updated-top10-sol-v1 (BUILD_INFO headers)
MODEL_RATE = 16000
POLICIES = {"padded": "padded_target_full_wav_v1", "original": "target_interval_v1_no_source_fallback"}
# Sidecar interval vs annotation; both come from the same timed-units, so they should agree exactly.
INTERVAL_TOLERANCE = 1e-3


@dataclass(frozen=True)
class PaddedAudioInput(AudioInput):
    wav_sha256: str = ""
    full_pad: bool | None = None
    expected_model_samples: int = 0

    def describe(self):
        return {**super().describe(), "wav_sha256": self.wav_sha256, "full_pad": self.full_pad,
                "expected_model_samples": self.expected_model_samples}


def model_samples(frames, rate, target=MODEL_RATE):
    """Length ``wav_to_mono_float`` gives after resampling ``frames`` at ``rate``."""
    return max(1, int(round(frames * target / rate)))


def _overlapping(example, start, end):
    return sum(1 for c in example.context
               if c.start is not None and c.end is not None and c.start < end and c.end > start)


def padded_target_audio(example, config=None):
    """Return a ``PaddedAudioInput`` holding the full padded target wav, or raise AudioInputError."""
    import json

    clip = example.audio.clip_path
    if clip is None:
        raise AudioInputError("missing_audio", "no instance folder")
    path = padded_clip_path(clip.parent, "target")
    sidecar = path.with_suffix(".json")
    if not path.is_file() or not sidecar.is_file():
        raise AudioInputError("missing_audio", "no padded target clip")
    try:
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        start, end = float(meta["start"]), float(meta["end"])
        interval = (float(meta["interval_start"]), float(meta["interval_end"]))
    except (OSError, ValueError, KeyError, TypeError):
        raise AudioInputError("input_error", "padded sidecar is unreadable") from None
    if not (math.isfinite(start) and math.isfinite(end) and end > start):
        raise AudioInputError("input_error", "padded sidecar bounds are invalid")
    if example.target_start is None or example.target_end is None or (
            abs(interval[0] - example.target_start) > INTERVAL_TOLERANCE
            or abs(interval[1] - example.target_end) > INTERVAL_TOLERANCE):
        raise AudioInputError("input_error", "padded sidecar interval differs from the annotation")
    if start > interval[0] + INTERVAL_TOLERANCE or end < interval[1] - INTERVAL_TOLERANCE:
        raise AudioInputError("input_error", "padded clip does not cover the target interval")
    data = path.read_bytes()
    try:
        import io
        with wave.open(io.BytesIO(data), "rb") as src:
            channels, width, rate, frames = (src.getnchannels(), src.getsampwidth(),
                                             src.getframerate(), src.getnframes())
    except (wave.Error, EOFError):
        raise AudioInputError("input_error", "padded clip is not a readable WAV file") from None
    if (channels, width, rate) != (1, 2, SOURCE_RATE):
        raise AudioInputError("input_error", "padded clip is not mono 16-bit 20 kHz")
    if frames <= 0:
        raise AudioInputError("input_error", "padded clip has no frames")
    if abs(frames - (end - start) * rate) > 1.5:
        raise AudioInputError("input_error", "padded clip length disagrees with its sidecar")
    return PaddedAudioInput(data, rate, channels, frames, start, end, "padded_full_wav",
                            _overlapping(example, start, end),
                            wav_sha256=hashlib.sha256(data).hexdigest(),
                            full_pad=meta.get("full_pad"),
                            expected_model_samples=model_samples(frames, rate))


def original_target_audio(example, config=None):
    """The original clip cropped to the target interval; never the source recording."""
    no_fallback = replace(example, audio=replace(example.audio, source_path=None))
    return prepare_target_audio(no_fallback, config)


LOADERS = {"padded": padded_target_audio, "original": original_target_audio}
