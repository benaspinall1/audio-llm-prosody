"""Local Qwen2.5-Omni-3B backend. Text output only.

Checked on 2026-11-07 against the model card and the Transformers v5.20.2
sources in the model environment. Imports and weight loading are lazy, so the
fake backend and the offline tests do not import torch or transformers.
Weights load with ``local_files_only=True`` by default.
"""

import io
import json
import time
import wave

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-Omni-3B"
DEFAULT_REVISION = "f75b40e3da2003cdd6e1829b1f420ca70797c34e"
MODEL_SAMPLE_RATE = 16000  # preprocessor_config.json: WhisperFeatureExtractor sampling_rate


def wav_to_mono_float(wav_bytes, target_rate=MODEL_SAMPLE_RATE):
    """Decode 16-bit PCM WAV, average channels to mono, FFT-resample to ``target_rate``.

    Returns a float32 numpy array in [-1, 1]. Requires numpy (model environment).
    """
    import numpy as np

    with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
        channels, width, rate, frames = (audio.getnchannels(), audio.getsampwidth(),
                                         audio.getframerate(), audio.getnframes())
        data = audio.readframes(frames)
    if width != 2:
        raise ValueError("only 16-bit PCM WAV is supported")
    samples = np.frombuffer(data, dtype="<i2").astype(np.float32) / 32768.0
    samples = samples.reshape(-1, channels).mean(axis=1)
    if rate != target_rate and len(samples):
        n_out = max(1, int(round(len(samples) * target_rate / rate)))
        spectrum = np.fft.rfft(samples)
        bins = n_out // 2 + 1
        if bins <= len(spectrum):
            spectrum = spectrum[:bins]
        else:
            spectrum = np.concatenate([spectrum, np.zeros(bins - len(spectrum), dtype=spectrum.dtype)])
        samples = np.fft.irfft(spectrum, n_out) * (n_out / len(samples))
    return np.clip(samples, -1.0, 1.0).astype(np.float32)


def build_messages(request):
    user = []
    if request.audio is not None:
        # The waveform goes to the processor separately.
        user.append({"type": "audio", "audio": "target_interval"})
    user.append({"type": "text", "text": request.user_prompt})
    return [{"role": "system", "content": [{"type": "text", "text": request.system_prompt}]},
            {"role": "user", "content": user}]


class QwenBackend:
    name = "qwen"
    real_model = True
    model_class = "Qwen2_5OmniThinkerForConditionalGeneration"

    def __init__(self, model_id=DEFAULT_MODEL_ID, revision=DEFAULT_REVISION, device="cuda",
                 dtype="bfloat16", attn_implementation="sdpa", local_files_only=True,
                 loader=None):
        """``loader()`` -> (processor, model) is injectable for tests."""
        if not revision or len(revision) != 40:
            raise ValueError("pin an exact 40-character commit revision")
        self.model_id, self.revision, self.device, self.dtype = model_id, revision, device, dtype
        self.attn_implementation, self.local_files_only = attn_implementation, local_files_only
        self._loader = loader or self._load
        # A loader injected by the tests is not a real model run.
        self.real_model = loader is None
        self._processor = self._model = None
        self._stop_ids, self._pad_id = None, None
        self._info = {}
        # When True the runner calls score_labels() instead of generate() (--score-labels).
        self.label_scoring = False

    @property
    def experiment_prefix(self):
        """``Qwen/Qwen2.5-Omni-3B`` -> ``qwen25omni3b``; ``Qwen/Qwen2.5-Omni-7B`` -> ``qwen25omni7b``.

        ``--audio-variant`` sets it (e.g. ``qwen25omni3b_pitch_flat_v1``), so it needs a setter.
        """
        override = getattr(self, "_experiment_prefix", None)
        if override:
            return override
        return "".join(ch for ch in self.model_id.rsplit("/", 1)[-1].lower() if ch.isalnum())

    @experiment_prefix.setter
    def experiment_prefix(self, value):
        self._experiment_prefix = value

    @property
    def experiment_prefix(self):
        """``Qwen/Qwen2.5-Omni-3B`` -> ``qwen25omni3b``; ``Qwen/Qwen2.5-Omni-7B`` -> ``qwen25omni7b``."""
        return "".join(ch for ch in self.model_id.rsplit("/", 1)[-1].lower() if ch.isalnum())

    def describe(self):
        return {"backend": self.name, "real_model": self.real_model,
                "injected_loader": not self.real_model, "model_id": self.model_id,
                "revision": self.revision, "model_class": self.model_class,
                "talker_loaded": False, "dtype": self.dtype, "device": self.device,
                "attn_implementation": self.attn_implementation,
                "local_files_only": self.local_files_only,
                "audio_preprocessing": f"16-bit PCM -> mono mean -> FFT resample to {MODEL_SAMPLE_RATE} Hz",
                "decoding": ("label likelihood: each allowed answer {\"label\": \"<label>\"}<|im_end|> "
                             "is teacher-forced after the prompt and scored by its summed token "
                             "log-probs; the answer is the argmax" if self.label_scoring else
                             "greedy (do_sample=False); stop at <|im_end|>; new tokens only, "
                             "special tokens skipped")}

    def _load(self):
        import torch
        import transformers
        from transformers import Qwen2_5OmniProcessor, Qwen2_5OmniThinkerForConditionalGeneration

        started = time.perf_counter()
        common = {"revision": self.revision, "local_files_only": self.local_files_only}
        processor = Qwen2_5OmniProcessor.from_pretrained(self.model_id, **common)
        model = Qwen2_5OmniThinkerForConditionalGeneration.from_pretrained(
            self.model_id, dtype=getattr(torch, self.dtype), device_map=self.device,
            attn_implementation=self.attn_implementation, **common)
        model.eval()
        from huggingface_hub import snapshot_download
        snapshot = snapshot_download(self.model_id, revision=self.revision, local_files_only=True)
        from pathlib import Path
        if Path(snapshot).name != self.revision:
            raise RuntimeError(f"resolved snapshot {Path(snapshot).name} != pinned {self.revision}")
        self._info = {"torch": torch.__version__, "torch_cuda": torch.version.cuda,
                      "transformers": transformers.__version__,
                      "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                      "resolved_snapshot_revision": Path(snapshot).name,
                      "model_load_seconds": round(time.perf_counter() - started, 2)}
        return processor, model

    def _ensure_loaded(self):
        if self._model is None:
            self._processor, self._model = self._loader()
            # The checkpoint's generation_config.json sets no end token; without this,
            # greedy decoding runs past the assistant turn to max_new_tokens.
            tokenizer = self._processor.tokenizer
            stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
            if not isinstance(stop, int) or stop == tokenizer.unk_token_id:
                raise RuntimeError("tokenizer lacks <|im_end|>")
            self._stop_ids = [stop]
            self._pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else stop
            self._info["eos_token_ids"] = self._stop_ids

    def runtime_info(self):
        info = dict(self._info)
        try:
            import torch
            if self._model is not None and torch.cuda.is_available():
                info["cuda_max_memory_allocated_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
                info["cuda_max_memory_reserved_gib"] = round(torch.cuda.max_memory_reserved() / 2**30, 3)
        except ImportError:
            pass
        return info

    def _inputs(self, request):
        """Processor inputs for the chat-templated prompt, on the model's device."""
        processor, model = self._processor, self._model
        text = processor.apply_chat_template(build_messages(request), add_generation_prompt=True,
                                             tokenize=False)
        kwargs = {"text": text, "return_tensors": "pt", "padding": True}
        if request.audio is not None:
            kwargs["audio"] = [wav_to_mono_float(request.audio.wav_bytes)]
            kwargs["sampling_rate"] = MODEL_SAMPLE_RATE
        inputs = processor(**kwargs)
        inputs = inputs.to(model.device)
        if "input_features" in inputs:
            inputs["input_features"] = inputs["input_features"].to(model.dtype)
        return inputs

    def generate(self, request):
        self._ensure_loaded()
        processor, model = self._processor, self._model
        generation = dict(request.generation)
        seed = generation.pop("seed", None)
        inputs = self._inputs(request)
        if seed is not None and self.real_model:  # injected test loaders need no torch
            import torch
            torch.manual_seed(seed)
        output = model.generate(**inputs, max_new_tokens=generation.get("max_new_tokens", 20),
                                do_sample=generation.get("do_sample", False),
                                eos_token_id=self._stop_ids, pad_token_id=self._pad_id)
        prompt_length = inputs["input_ids"].shape[1]
        return processor.batch_decode(output[:, prompt_length:], skip_special_tokens=True,
                                      clean_up_tokenization_spaces=False)[0]

    def answer_strings(self, request):
        """The exact answer text for each allowed label, as the prompt asks for it."""
        return {label: json.dumps({"label": label}) for label in request.allowed_labels}

    def score_labels(self, request):
        """Log-probability of each allowed answer, teacher-forced after the prompt.

        Each candidate is ``{"label": "<label>"}`` followed by ``<|im_end|>``, so a
        label that is a prefix of another is not favoured. The prompt (and audio)
        runs once; its KV cache is repeated for the candidates, which are scored
        in one right-padded batch. A score is the sum of the answer tokens'
        log-probs. Returns {label: log-prob}. Greedy decoding is not run.
        """
        import torch

        self._ensure_loaded()
        processor, model = self._processor, self._model
        inputs = self._inputs(request)
        prompt = inputs["input_ids"]
        if prompt.shape[0] != 1:
            raise RuntimeError("expected one prompt")
        tokenizer = processor.tokenizer
        labels = list(request.allowed_labels)
        answers = [tokenizer.encode(text, add_special_tokens=False) + [self._stop_ids[0]]
                   for text in self.answer_strings(request).values()]
        n, p, width = len(labels), prompt.shape[1], max(len(a) for a in answers)
        ids = torch.full((n, width), self._pad_id, dtype=prompt.dtype, device=prompt.device)
        mask = torch.zeros((n, width), dtype=torch.long, device=prompt.device)
        for row, answer in enumerate(answers):
            ids[row, :len(answer)] = torch.tensor(answer, dtype=prompt.dtype, device=prompt.device)
            mask[row, :len(answer)] = 1
        with torch.inference_mode():
            prefill = model(**inputs, use_cache=True)
            first = torch.log_softmax(prefill.logits[0, -1].float(), dim=-1)
            cache = prefill.past_key_values
            cache.batch_repeat_interleave(n)
            # Text after the prompt has the same position on all three M-RoPE axes:
            # its index plus the offset the prefill computed (audio tokens shift it).
            delta = model.rope_deltas.reshape(-1)[0]
            positions = (torch.arange(p, p + width, device=prompt.device) + delta).view(1, 1, width)
            positions = positions.expand(3, n, width)
            attention = torch.cat([torch.ones((n, p), dtype=torch.long, device=prompt.device), mask], dim=1)
            rest = model(input_ids=ids, attention_mask=attention, position_ids=positions,
                         past_key_values=cache, use_cache=True).logits.float()
        logprobs = torch.cat([first.expand(n, 1, -1), torch.log_softmax(rest[:, :-1], dim=-1)], dim=1)
        picked = logprobs.gather(-1, ids.unsqueeze(-1)).squeeze(-1) * mask
        totals = picked.sum(dim=1).tolist()
        return {label: round(float(total), 6) for label, total in zip(labels, totals)}
