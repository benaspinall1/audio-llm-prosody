"""Pinned models and a Qwen backend that checks the 20 kHz -> 16 kHz step on every audio request."""

from baselines.qwen_backend import MODEL_SAMPLE_RATE, QwenBackend, wav_to_mono_float

from .audio import SOURCE_RATE, model_samples

# Exact Hugging Face commits. 3B: the revision of every earlier 3B run in this project.
# 7B: the revision in scripts/sol/setup_qwen7b.sh (main at d8becb4e).
MODELS = {
    "3b": ("Qwen/Qwen2.5-Omni-3B", "f75b40e3da2003cdd6e1829b1f420ca70797c34e"),
    "7b": ("Qwen/Qwen2.5-Omni-7B", "ae9e1690543ffd5c0221dc27f79834d0294cba00"),
}


class CheckedQwenBackend(QwenBackend):
    """``QwenBackend`` plus per-request checks of the audio that reaches the processor.

    Before the processor runs: the clip is 20 kHz, the processor's feature extractor
    expects 16 kHz, and ``wav_to_mono_float`` returns the expected number of finite
    16 kHz samples. A failed check raises, so the row becomes ``inference_error``
    and the run gate fails.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.audio_checks = {"requests": 0, "source_rates": {}, "max_abs_length_error": 0}

    def _ensure_loaded(self):
        fresh = self._model is None
        super()._ensure_loaded()
        if fresh:
            extractor = getattr(self._processor, "feature_extractor", None)
            rate = getattr(extractor, "sampling_rate", None)
            if rate != MODEL_SAMPLE_RATE:
                raise RuntimeError(f"feature extractor sampling_rate {rate} != {MODEL_SAMPLE_RATE}")
            self._info["feature_extractor_sampling_rate"] = rate

    def _inputs(self, request):
        if request.audio is not None:
            import numpy as np

            audio = request.audio
            if audio.sample_rate != SOURCE_RATE:
                raise RuntimeError(f"audio is {audio.sample_rate} Hz, expected {SOURCE_RATE}")
            samples = wav_to_mono_float(audio.wav_bytes)
            expected = model_samples(audio.num_frames, audio.sample_rate, MODEL_SAMPLE_RATE)
            error = abs(len(samples) - expected)
            if error or samples.dtype != np.float32 or not np.isfinite(samples).all():
                raise RuntimeError("resampled audio has the wrong length, dtype or non-finite values")
            checks = self.audio_checks
            checks["requests"] += 1
            key = str(audio.sample_rate)
            checks["source_rates"][key] = checks["source_rates"].get(key, 0) + 1
            checks["max_abs_length_error"] = max(checks["max_abs_length_error"], error)
        return super()._inputs(request)

    def runtime_info(self):
        return {**super().runtime_info(), "audio_checks": self.audio_checks,
                "model_sample_rate": MODEL_SAMPLE_RATE}
