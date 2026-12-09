"""Prosodic features, pitch flattening and pitch transplants.

Pitch is tracked with Praat's autocorrelation method and resynthesized with
PSOLA (Praat "Get resynthesis (overlap-add)") through ``parselmouth``. Words,
speaker and timing stay the same. Only the F0 contour changes. Every output
is re-tracked and rejected if its pitch misses the intended contour.

Needs numpy and praat-parselmouth (finetune/requirements-sol.txt).
"""

import io
import math
import wave

PITCH_STEP = 0.01  # seconds per feature frame
PITCH_FLOOR = 75.0
PITCH_CEILING = 500.0
MAX_FRAMES = 500  # longer clips are resampled to this many frames
FEATURE_NAMES = ("z_log_f0", "voiced", "z_energy_db", "delta_z_log_f0", "log_duration")
FEATURE_DIM = len(FEATURE_NAMES)
MIN_VOICED_FRAMES = 3
# Re-tracked pitch must be within this many semitones (median over voiced frames).
MAX_FLAT_ERROR = 1.5
MAX_TRANSPLANT_ERROR = 2.0
GLOBAL_SPEAKER = "__global__"


class ProsodyError(ValueError):
    """The clip has too little voiced speech, or a resynthesis failed its check."""


def read_wav(source):
    """Decode a 16-bit PCM WAV (path or bytes) to mono float64 in [-1, 1]. Returns (samples, rate, frames)."""
    import numpy as np

    handle = wave.open(io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source), "rb")
    with handle as audio:
        channels, width, rate, frames = (audio.getnchannels(), audio.getsampwidth(),
                                         audio.getframerate(), audio.getnframes())
        data = audio.readframes(frames)
    if width != 2:
        raise ValueError("only 16-bit PCM WAV is supported")
    samples = np.frombuffer(data, dtype="<i2").astype(np.float64) / 32768.0
    return samples.reshape(-1, channels).mean(axis=1), rate, frames


def write_wav(path, samples, rate, frames):
    """Write mono 16-bit PCM with exactly ``frames`` frames, so the clip still matches its record."""
    import numpy as np

    samples = np.asarray(samples, dtype=np.float64).ravel()[:frames]
    if len(samples) < frames:
        samples = np.concatenate([samples, np.zeros(frames - len(samples))])
    pcm = (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2")
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(pcm.tobytes())


def _sound(samples, rate):
    import parselmouth
    return parselmouth.Sound(samples, sampling_frequency=rate)


def track_pitch(samples, rate):
    """Return (times, f0) at PITCH_STEP. f0 is 0 where unvoiced. Too-short clips give empty arrays."""
    import numpy as np
    import parselmouth

    try:
        pitch = _sound(samples, rate).to_pitch_ac(time_step=PITCH_STEP, pitch_floor=PITCH_FLOOR,
                                                  pitch_ceiling=PITCH_CEILING)
    except parselmouth.PraatError:
        return np.zeros(0), np.zeros(0)
    return np.asarray(pitch.xs()), np.asarray(pitch.selected_array["frequency"], dtype=np.float64)


def frame_energy_db(samples, rate, times, window=0.025):
    """RMS energy in dB of a ``window``-second frame centred on each time."""
    import numpy as np

    half = max(1, int(window * rate / 2))
    centres = (np.asarray(times) * rate).astype(int)
    out = np.empty(len(centres))
    for i, c in enumerate(centres):
        frame = samples[max(0, c - half):c + half]
        rms = math.sqrt(float(np.mean(frame ** 2))) if len(frame) else 0.0
        out[i] = 20.0 * math.log10(max(rms, 1e-5))
    return out


def clip_measurements(samples, rate):
    """Raw per-clip arrays used for both speaker stats and features."""
    import numpy as np

    times, f0 = track_pitch(samples, rate)
    if not len(times):
        duration = len(samples) / rate
        times = np.arange(PITCH_STEP / 2, max(duration, PITCH_STEP), PITCH_STEP)
        f0 = np.zeros(len(times))
    return times, f0, frame_energy_db(samples, rate, times)


def speaker_stats(measurements):
    """Mean/std of voiced log-F0 and of frame energy over a speaker's clips.

    ``measurements`` is an iterable of (f0, energy_db) arrays.
    """
    import numpy as np

    log_f0, energy = [], []
    for f0, db in measurements:
        voiced = f0 > 0
        log_f0.append(np.log(f0[voiced]))
        energy.append(db)
    log_f0 = np.concatenate(log_f0) if log_f0 else np.zeros(0)
    energy = np.concatenate(energy) if energy else np.zeros(0)
    if len(log_f0) < 10:
        return None
    return {"mean_log_f0": float(log_f0.mean()), "std_log_f0": float(max(log_f0.std(), 0.05)),
            "mean_db": float(energy.mean()), "std_db": float(max(energy.std(), 1.0)),
            "voiced_frames": int(len(log_f0))}


def stats_for(stats_table, speaker_key):
    """The speaker's stats, or the pooled stats when the speaker has too little voiced audio."""
    return stats_table.get(speaker_key) or stats_table[GLOBAL_SPEAKER]


def features(samples, rate, stats):
    """Frame features (T, FEATURE_DIM) float32, speaker-normalized. T is between 1 and MAX_FRAMES."""
    import numpy as np

    times, f0, db = clip_measurements(samples, rate)
    voiced = f0 > 0
    z_f0 = np.zeros(len(f0))
    z_f0[voiced] = (np.log(f0[voiced]) - stats["mean_log_f0"]) / stats["std_log_f0"]
    delta = np.zeros(len(f0))
    both = voiced[1:] & voiced[:-1]
    delta[1:][both] = (z_f0[1:] - z_f0[:-1])[both]
    z_db = (db - stats["mean_db"]) / stats["std_db"]
    duration = np.full(len(f0), math.log(max(len(samples) / rate, 1e-3)))
    table = np.stack([z_f0, voiced.astype(np.float64), z_db, delta, duration], axis=1)
    if len(table) > MAX_FRAMES:
        table = table[np.linspace(0, len(table) - 1, MAX_FRAMES).round().astype(int)]
    if not len(table):
        table = np.zeros((1, FEATURE_DIM))
    return np.clip(table, -10, 10).astype(np.float32)


def _voiced(samples, rate):
    times, f0 = track_pitch(samples, rate)
    keep = f0 > 0
    if keep.sum() < MIN_VOICED_FRAMES:
        raise ProsodyError("too few voiced frames")
    return times[keep], f0[keep]


def _resynthesize(samples, rate, points):
    """PSOLA resynthesis with the pitch tier replaced by ``points`` [(time, hz)]."""
    from parselmouth.praat import call

    sound = _sound(samples, rate)
    manipulation = call(sound, "To Manipulation", PITCH_STEP, PITCH_FLOOR, PITCH_CEILING)
    tier = call("Create PitchTier", "target", sound.xmin, sound.xmax)
    for time, hz in points:
        call(tier, "Add point", float(time), float(hz))
    call([tier, manipulation], "Replace pitch tier")
    return call(manipulation, "Get resynthesis (overlap-add)").values.mean(axis=0)


def _semitone_error(samples, rate, times, intended):
    """Median |semitones| between the re-tracked pitch and the intended contour, on voiced frames."""
    import numpy as np

    got_times, got = track_pitch(samples, rate)
    keep = (got > 0) & (got_times >= times[0]) & (got_times <= times[-1])
    if keep.sum() < MIN_VOICED_FRAMES:
        raise ProsodyError("resynthesized clip has too few voiced frames")
    want = np.interp(got_times[keep], times, intended)
    return float(np.median(np.abs(12.0 * np.log2(got[keep] / want))))


def flatten(samples, rate):
    """Replace the contour with the clip's median voiced F0. Returns (samples, check_error_semitones)."""
    import numpy as np

    times, f0 = _voiced(samples, rate)
    level = float(np.median(f0))
    out = _resynthesize(samples, rate, [(times[0], level), (times[-1], level)])
    error = _semitone_error(out, rate, np.array([times[0], times[-1]]), np.array([level, level]))
    if error > MAX_FLAT_ERROR:
        raise ProsodyError(f"flattened pitch is {error:.2f} semitones off")
    return out, error


def transplant(target, target_rate, target_stats, partner, partner_rate, partner_stats):
    """Give ``target`` the partner's pitch contour, time-normalized and shifted to the target speaker's range.

    The partner's voiced contour is stretched over the target's voiced span.
    Each point is moved by its z-score from the partner speaker's log-F0 to
    the same z-score in the target speaker's range. Returns (samples, error).
    """
    import numpy as np

    target_times, _ = _voiced(target, target_rate)
    partner_times, partner_f0 = _voiced(partner, partner_rate)
    span = partner_times[-1] - partner_times[0]
    if span <= 0:
        raise ProsodyError("partner contour has no duration")
    position = (partner_times - partner_times[0]) / span
    times = target_times[0] + position * (target_times[-1] - target_times[0])
    z = (np.log(partner_f0) - partner_stats["mean_log_f0"]) / partner_stats["std_log_f0"]
    hz = np.clip(np.exp(target_stats["mean_log_f0"] + z * target_stats["std_log_f0"]),
                 PITCH_FLOOR, PITCH_CEILING)
    out = _resynthesize(target, target_rate, list(zip(times, hz)))
    error = _semitone_error(out, target_rate, times, hz)
    if error > MAX_TRANSPLANT_ERROR:
        raise ProsodyError(f"transplanted pitch is {error:.2f} semitones off")
    return out, error
