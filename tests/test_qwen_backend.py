"""Mocked processor/model tests. These never load weights and are NOT evidence of
real Qwen execution."""

import importlib.util
import io
import json
import math
import struct
import sys
import tempfile
import unittest
import wave
from pathlib import Path

from baselines.audio_input import AudioInput
from baselines.prompts import Request
from baselines.qwen_backend import MODEL_SAMPLE_RATE, QwenBackend, build_messages, wav_to_mono_float

HAS_NUMPY = importlib.util.find_spec("numpy") is not None
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _wav(rate=20000, seconds=0.5, channels=2):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        frames = int(rate * seconds)
        audio.writeframes(b"".join(
            struct.pack("<" + "h" * channels, *[int(16000 * math.sin(2 * math.pi * 440 * i / rate))] * channels)
            for i in range(frames)))
    return buffer.getvalue(), frames


def _request(audio=None):
    return Request("s1", "audio_only" if audio else "text_only", "SYSTEM", "USER PROMPT",
                   ("agree", "query"), audio, {"max_new_tokens": 12, "do_sample": False, "seed": 0})


class _Tokenizer:
    pad_token_id = 3
    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 7}[token]


class _Tensor:
    def __init__(self, name, shape=(1, 5)):
        self.name, self.shape, self.dtype = name, shape, None

    def to(self, dtype):
        self.dtype = dtype
        return self


class _Inputs(dict):
    def to(self, device):
        self["_device"] = device
        return self


class _Output:
    def __getitem__(self, key):
        return ("NEW", key)


class _Processor:
    def __init__(self):
        self.tokenizer, self.calls = _Tokenizer(), []

    def apply_chat_template(self, messages, **kwargs):
        self.calls.append(("template", messages, kwargs))
        return "RENDERED"

    def __call__(self, **kwargs):
        self.calls.append(("call", kwargs))
        inputs = _Inputs(input_ids=_Tensor("ids"))
        if "audio" in kwargs:
            inputs["input_features"] = _Tensor("features")
        return inputs

    def batch_decode(self, ids, **kwargs):
        self.calls.append(("decode", ids, kwargs))
        return ['{"label": "agree"}']


class _Model:
    device, dtype = "cuda:0", "bf16"

    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return _Output()


class QwenBackendMockTests(unittest.TestCase):
    def setUp(self):
        self.processor, self.model = _Processor(), _Model()
        self.loads = 0

        def loader():
            self.loads += 1
            return self.processor, self.model
        self.backend = QwenBackend(loader=loader)

    def test_construction_is_lazy_and_mock_is_not_reported_as_real(self):
        if "torch" not in sys.modules:
            QwenBackend()
            self.assertNotIn("torch", sys.modules)
        self.assertEqual(self.loads, 0)
        self.assertFalse(self.backend.real_model)
        self.assertTrue(self.backend.describe()["injected_loader"])
        self.assertTrue(QwenBackend().describe()["real_model"])
        with self.assertRaises(ValueError):
            QwenBackend(revision="main")

    def test_experiment_prefix_follows_the_model_and_can_be_set(self):
        # baselines.__main__ sets it for --audio-variant; it used to raise AttributeError.
        self.assertEqual(self.backend.experiment_prefix, "qwen25omni3b")
        self.assertEqual(QwenBackend(model_id="Qwen/Qwen2.5-Omni-7B").experiment_prefix, "qwen25omni7b")
        prefix = self.backend.experiment_prefix
        self.backend.experiment_prefix = f"{prefix}_pitch_flat_v1"
        self.assertEqual(self.backend.experiment_prefix, "qwen25omni3b_pitch_flat_v1")

    def test_text_request(self):
        self.assertEqual(self.backend.generate(_request()), '{"label": "agree"}')
        self.backend.generate(_request())
        self.assertEqual(self.loads, 1)
        _, messages, template_kwargs = self.processor.calls[0]
        self.assertEqual(messages, [{"role": "system", "content": [{"type": "text", "text": "SYSTEM"}]},
                                    {"role": "user", "content": [{"type": "text", "text": "USER PROMPT"}]}])
        self.assertEqual(template_kwargs, {"add_generation_prompt": True, "tokenize": False})
        _, call = self.processor.calls[1]
        self.assertEqual(call, {"text": "RENDERED", "return_tensors": "pt", "padding": True})
        generate = self.model.calls[0]
        self.assertEqual((generate["max_new_tokens"], generate["do_sample"]), (12, False))
        self.assertEqual((generate["eos_token_id"], generate["pad_token_id"]), ([7], 3))
        self.assertNotIn("seed", generate)
        _, ids, decode_kwargs = self.processor.calls[2]
        self.assertEqual(ids, ("NEW", (slice(None), slice(5, None))))  # new tokens only
        self.assertTrue(decode_kwargs["skip_special_tokens"])

    @unittest.skipUnless(HAS_NUMPY, "numpy required (model environment)")
    def test_audio_request_preprocessing(self):
        data, frames = _wav()
        audio = AudioInput(data, 20000, 2, frames, 1.0, 1.5, "crop_exported_clip", 0)
        self.backend.generate(_request(audio))
        _, messages, _ = self.processor.calls[0]
        self.assertEqual(messages[1]["content"][0]["type"], "audio")
        self.assertEqual(messages[1]["content"][1], {"type": "text", "text": "USER PROMPT"})
        _, call = self.processor.calls[1]
        self.assertEqual(call["sampling_rate"], MODEL_SAMPLE_RATE)
        (waveform,) = call["audio"]
        self.assertEqual(waveform.shape, (8000,))
        self.assertEqual(str(waveform.dtype), "float32")
        self.assertEqual(self.model.calls[0]["input_features"].dtype, "bf16")

    @unittest.skipUnless(HAS_NUMPY, "numpy required (model environment)")
    def test_wav_conversion_preserves_tone(self):
        import numpy as np
        data, _ = _wav(rate=20000, seconds=1.0)
        samples = wav_to_mono_float(data)
        self.assertEqual(len(samples), 16000)
        spectrum = np.abs(np.fft.rfft(samples))
        self.assertAlmostEqual(int(np.argmax(spectrum)), 440, delta=1)
        self.assertAlmostEqual(float(np.max(np.abs(samples))), 16000 / 32768, delta=0.02)

    def test_messages_have_no_audio_slot_for_text(self):
        self.assertEqual([c["type"] for c in build_messages(_request())[1]["content"]], ["text"])

    def test_runner_with_mocked_qwen_is_not_marked_real(self):
        from baselines.data import load_examples
        from baselines.fixtures import build_fixture
        from baselines.prompts import load_config
        from baselines.runner import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_fixture(Path(tmp) / "fx")
            examples, inputs = load_examples(fixture["directories"], conversations=fixture["conversations"])
            config = load_config(Path(__file__).resolve().parents[1] / "baselines" / "configs" / "fixture_v1.json")
            conditions = ["text_only", "text_context"] + ([] if not HAS_NUMPY else ["audio_only"])
            metadata = run_experiment(examples, config, self.backend, Path(tmp) / "run", conditions,
                                      inputs_provenance=inputs)
            self.assertFalse(metadata["backend_is_real_model"])
            self.assertIn("no real model executed (fake or mocked backend)", metadata["benchmark_blockers"])
            self.assertTrue(all(e["experiment_id"].startswith("fixture_qwen25omni3b_")
                                for e in metadata["experiments"]))


class _ScoringTokenizer:
    """Characters are tokens: id = ord(ch) % 50 + 10. <|im_end|> is 7, pad 3."""
    pad_token_id = 3
    unk_token_id = None

    def convert_tokens_to_ids(self, token):
        return {"<|im_end|>": 7}[token]

    def encode(self, text, add_special_tokens=False):
        return [ord(ch) % 50 + 10 for ch in text]


class _ScoringProcessor:
    def __init__(self, with_audio):
        self.tokenizer, self.with_audio = _ScoringTokenizer(), with_audio

    def apply_chat_template(self, messages, **kwargs):
        return "RENDERED"

    def __call__(self, **kwargs):
        import torch

        class Inputs(dict):
            def to(self, device):
                return self
        inputs = Inputs(input_ids=torch.tensor([[11, 12, 13, 14]]))
        if self.with_audio:
            inputs["input_features"] = torch.ones(1, 2, 6)
            inputs["feature_attention_mask"] = torch.ones(1, 6, dtype=torch.long)
        return inputs


class _Cache:
    def __init__(self):
        self.repeats = None

    def batch_repeat_interleave(self, repeats):
        self.repeats = repeats


class _BigramModel:
    """Logits at each position depend only on that position's token, so padding after
    an answer cannot change its score, and the expected score is easy to compute."""
    device, dtype = "cpu", None

    def __init__(self):
        import torch
        self.table = torch.randn(64, 64, generator=torch.Generator().manual_seed(0))
        self.rope_deltas = torch.tensor([[-2]])
        self.calls, self.caches = [], []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)

        class Out:
            pass
        out = Out()
        out.logits = self.table[kwargs["input_ids"]]
        out.past_key_values = _Cache()
        self.caches.append(out.past_key_values)
        return out


@unittest.skipUnless(HAS_TORCH and HAS_NUMPY, "torch required (model environment)")
class LabelScoringTests(unittest.TestCase):
    LABELS = ("ready", "reply_y", "reply_n", "acknowledge")

    def _backend(self, with_audio=False):
        processor, model = _ScoringProcessor(with_audio), _BigramModel()
        return QwenBackend(loader=lambda: (processor, model)), model

    def _request(self):
        return Request("k", "text_only", "SYSTEM", "USER PROMPT", self.LABELS, None, {})

    def test_scores_are_summed_answer_logprobs(self):
        import torch
        backend, model = self._backend()
        scores = backend.score_labels(self._request())
        self.assertEqual(list(scores), list(self.LABELS))
        logprobs = torch.log_softmax(model.table, dim=-1)
        for label in self.LABELS:
            answer = backend._processor.tokenizer.encode(json.dumps({"label": label})) + [7]
            previous, expected = 14, 0.0  # the last prompt token predicts the first answer token
            for token in answer:
                expected += float(logprobs[previous, token])
                previous = token
            self.assertAlmostEqual(scores[label], expected, places=4)
        prefill, answers = model.calls
        self.assertEqual(tuple(prefill["input_ids"].shape), (1, 4))  # the prompt runs once
        self.assertEqual(model.caches[0].repeats, len(self.LABELS))
        self.assertIs(answers["past_key_values"], model.caches[0])
        n, width = answers["input_ids"].shape
        self.assertEqual(n, len(self.LABELS))
        self.assertEqual(tuple(answers["attention_mask"].shape), (n, 4 + width))
        self.assertTrue(bool((answers["attention_mask"][:, :4] == 1).all()))
        # Answer positions continue after the 4 prompt tokens, shifted by rope_deltas (-2).
        self.assertEqual(tuple(answers["position_ids"].shape), (3, n, width))
        self.assertEqual(answers["position_ids"][0, 0, :3].tolist(), [2, 3, 4])

    def test_audio_is_encoded_once(self):
        backend, model = self._backend(with_audio=True)
        backend.score_labels(self._request())
        prefill, answers = model.calls
        self.assertEqual(tuple(prefill["input_features"].shape), (1, 2, 6))  # audio encoded once
        self.assertNotIn("input_features", answers)

    def test_describe_reports_the_decoding_mode(self):
        backend, _ = self._backend()
        self.assertIn("greedy", backend.describe()["decoding"])
        backend.label_scoring = True
        self.assertIn("label likelihood", backend.describe()["decoding"])


class _ScoredFake:
    """Runner-side contract of a scoring backend, without torch."""
    name, real_model, label_scoring = "scoredfake", False, True

    def describe(self):
        return {"backend": self.name}

    def generate(self, request):
        raise AssertionError("generate must not be called when label_scoring is set")

    def score_labels(self, request):
        return {label: -float(i + 1) for i, label in enumerate(reversed(request.allowed_labels))}


class RunnerRecordsLabelScoresTests(unittest.TestCase):
    def test_argmax_is_written_and_logprobs_are_kept(self):
        from baselines.data import load_examples
        from baselines.fixtures import build_fixture
        from baselines.prompts import load_config
        from baselines.runner import run_experiment
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_fixture(Path(tmp) / "fx")
            examples, inputs = load_examples(fixture["directories"], conversations=fixture["conversations"])
            config = load_config(Path(__file__).resolve().parents[1] / "baselines" / "configs" / "fixture_v1.json")
            run_experiment(examples, config, _ScoredFake(), Path(tmp) / "run", ["text_only"],
                           inputs_provenance=inputs)
            rows = [json.loads(line) for line in (Path(tmp) / "run" / "diagnostics.jsonl").open()]
            labels = list(config["label_policy"]["labels"])
            self.assertTrue(rows)
            for row in rows:
                self.assertEqual(row["status"], "ok")
                self.assertEqual(row["predicted_label"], labels[-1])
                self.assertEqual(set(row["label_logprobs"]), set(labels))


if __name__ == "__main__":
    unittest.main()
