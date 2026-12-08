"""padded_kit: padded-audio loader, seven-tag config, resample check, CLI gate.

Synthetic tests run anywhere. Tests marked "real data" need PADDED_KIT_DATA_ROOT
(the folder holding the extracted updated-top10-sol-v1 exports/) and skip without it.
"""

import io
import json
import os
import tempfile
import unittest
import unittest.mock
import wave
from dataclasses import replace
from pathlib import Path

from baselines.audio_input import AudioInputError
from baselines.data import AudioReference, BaselineExample
from padded_kit.audio import PaddedAudioInput, model_samples, original_target_audio, padded_target_audio
from padded_kit.common import CONFIG, EXPECTED_ROWS, load_config

DATA_ROOT = os.environ.get("PADDED_KIT_DATA_ROOT")
try:
    import numpy  # noqa: F401
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False


def _wav(path, frames, rate=20000, channels=1):
    with wave.open(str(path), "wb") as out:
        out.setnchannels(channels)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes(bytes(range(256)) * (frames * 2 * channels // 256) + b"\0" * (frames * 2 * channels % 256))


def _instance(tmp, rate=20000, frames=None, start=10.0, end=10.8, interval=(10.15, 10.65), sidecar=True):
    folder = Path(tmp) / "acknowledge" / "conversations" / "q1ec1" / "instance_3"
    (folder / "padded").mkdir(parents=True)
    _wav(folder / "instance_3.wav", int(round((interval[1] - interval[0]) * 20000)))
    target = folder / "padded" / "instance_3.padded.target.wav"
    _wav(target, frames if frames is not None else int(round((end - start) * rate)), rate)
    if sidecar:
        (folder / "padded" / "instance_3.padded.target.json").write_text(json.dumps({
            "start": start, "end": end, "interval_start": interval[0], "interval_end": interval[1],
            "full_pad": True}))
    example = BaselineExample(
        "acknowledge/q1ec1.f.move.5/target/0", "export_sample_id", "hcrc", "q1ec1", "q1ec1.f.move.5", "f", "okay",
        interval[0], interval[1], (),
        AudioReference(folder / "instance_3.wav", interval[0], interval[1], "target", None, 0.0, None),
        true_label="acknowledge")
    return example, target


class PaddedLoaderTest(unittest.TestCase):
    def test_full_wav_bytes_are_passed_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, target = _instance(tmp)
            clip = padded_target_audio(example)
            self.assertIsInstance(clip, PaddedAudioInput)
            self.assertEqual(clip.wav_bytes, target.read_bytes())
            self.assertEqual((clip.sample_rate, clip.channels, clip.num_frames), (20000, 1, 16000))
            self.assertEqual((clip.start, clip.end, clip.method), (10.0, 10.8, "padded_full_wav"))
            self.assertEqual(clip.expected_model_samples, 12800)
            self.assertNotIn("instance_3", json.dumps(clip.describe()))

    def test_missing_padded_clip_is_missing_audio_without_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, target = _instance(tmp)
            target.unlink()
            with self.assertRaises(AudioInputError) as caught:
                padded_target_audio(example)
            self.assertEqual(caught.exception.status, "missing_audio")

    def test_missing_sidecar_is_missing_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, _ = _instance(tmp, sidecar=False)
            with self.assertRaises(AudioInputError) as caught:
                padded_target_audio(example)
            self.assertEqual(caught.exception.status, "missing_audio")

    def test_rejects_wrong_rate_length_or_interval(self):
        cases = [dict(rate=16000), dict(frames=15000), dict(interval=(10.2, 10.65))]
        for kwargs in cases:
            with self.subTest(**kwargs), tempfile.TemporaryDirectory() as tmp:
                example, _ = _instance(tmp, **kwargs)
                if "interval" in kwargs:  # sidecar says 10.2 but the annotation says 10.15
                    example = replace(example, target_start=10.15)
                with self.assertRaises(AudioInputError) as caught:
                    padded_target_audio(example)
                self.assertEqual(caught.exception.status, "input_error")

    def test_original_mode_never_uses_the_source_recording(self):
        with tempfile.TemporaryDirectory() as tmp:
            example, _ = _instance(tmp)
            source = Path(tmp) / "source.wav"
            _wav(source, 20000 * 20, channels=2)
            (example.audio.clip_path).unlink()
            example = replace(example, audio=replace(example.audio, source_path=source))
            with self.assertRaises(AudioInputError) as caught:
                original_target_audio(example)
            self.assertEqual(caught.exception.status, "missing_audio")

    def test_model_samples(self):
        self.assertEqual(model_samples(20000, 20000), 16000)
        self.assertEqual(model_samples(10222, 20000), 8178)


class SevenTagConfigTest(unittest.TestCase):
    def test_labels_and_class_indices(self):
        from baselines.runner import class_indices
        config = load_config()
        self.assertEqual(list(config["label_policy"]["labels"]),
                         ["check", "align", "acknowledge", "reply_y", "reply_n", "ready", "uncodable"])
        self.assertEqual(class_indices(config)["uncodable"], 12)
        self.assertTrue(CONFIG.is_file())

    def test_prompt_offers_seven_labels_and_no_ids(self):
        from baselines.prompts import build_request
        config = load_config()
        with tempfile.TemporaryDirectory() as tmp:
            example, _ = _instance(tmp)
            for condition in ("text_only", "text_context", "audio_only", "audio_context"):
                request = build_request(example, condition, config, audio_loader=padded_target_audio)
                text = json.dumps(request.describe())
                self.assertEqual(len(request.allowed_labels), 7)
                for needle in (example.sample_id, example.target_id, "q1ec1", "instance_3", tmp):
                    self.assertNotIn(needle, text)
                self.assertEqual(request.audio is not None, condition.startswith("audio_"))


@unittest.skipUnless(HAS_NUMPY, "numpy (model venv) needed")
class ResampleCheckTest(unittest.TestCase):
    def _backend(self):
        from padded_kit.models import CheckedQwenBackend

        class Extractor:
            sampling_rate = 16000

        class Processor:
            feature_extractor = Extractor()

        backend = CheckedQwenBackend(loader=lambda: (None, None))
        backend._processor = Processor()
        return backend

    def test_checks_20k_clip_and_counts_it(self):
        from baselines.prompts import Request
        backend = self._backend()
        with tempfile.TemporaryDirectory() as tmp:
            example, _ = _instance(tmp)
            clip = padded_target_audio(example)
        request = Request("k", "audio_only", "s", "u", ("a",), clip, {})
        with unittest.mock.patch("baselines.qwen_backend.QwenBackend._inputs", return_value="inputs"):
            self.assertEqual(backend._inputs(request), "inputs")
        self.assertEqual(backend.audio_checks["requests"], 1)
        self.assertEqual(backend.audio_checks["source_rates"], {"20000": 1})

    def test_rejects_other_rates(self):
        from baselines.prompts import Request
        backend = self._backend()
        with tempfile.TemporaryDirectory() as tmp:
            example, _ = _instance(tmp)
            clip = replace(padded_target_audio(example), sample_rate=16000)
        with self.assertRaises(RuntimeError):
            backend._inputs(Request("k", "audio_only", "s", "u", ("a",), clip, {}))


@unittest.skipUnless(DATA_ROOT, "real data: set PADDED_KIT_DATA_ROOT")
class RealDataTest(unittest.TestCase):
    def test_eval_alias_uncodable_and_gap_rows(self):
        from baselines.data import load_examples, split_records
        root = Path(DATA_ROOT)
        rows = split_records("eval", root / "exports" / "splits", repo_root=root)
        self.assertEqual(len(rows), EXPECTED_ROWS["eval"])
        wanted = [r for r in rows if r["true_label"] == "uncodable"][:1] + \
                 [r for r in rows if r["conversation_id"] == "q6ec2"][:1] + \
                 [r for r in rows if r["true_label"] == "reply_y" and r["conversation_id"] != "q6ec2"][:1]
        examples, _ = load_examples(wanted, context_words=8)
        uncodable, gap, ok = examples
        self.assertEqual(uncodable.true_label, "uncodable")
        padded_target_audio(uncodable)
        with self.assertRaises(AudioInputError) as caught:
            padded_target_audio(gap)
        self.assertEqual(caught.exception.status, "missing_audio")
        clip = padded_target_audio(ok)
        from dialogue_data.speaker_clip import padded_clip_path
        self.assertEqual(clip.wav_bytes, padded_clip_path(ok.audio.clip_path.parent, "target").read_bytes())

    def test_cli_smoke_subset_gate_both_modes(self):
        from padded_kit.run import main
        ids = Path(__file__).resolve().parents[2] / "smoke_ids_eval.txt"
        if not ids.is_file():
            self.skipTest("smoke_ids_eval.txt not written yet")
        for mode in ("padded", "original"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / "run"
                code = main(["--backend", "fake", "--data-root", DATA_ROOT, "--split", "eval",
                             "--sample-ids", str(ids), "--audio-mode", mode, "--output", str(out)])
                gate = json.loads((out / "GATE.json").read_text())
                self.assertEqual(code, 0, gate["problems"])
                self.assertEqual(gate["flagged_rows_in_selection"], 2)
                reasons = gate["reason_counts"]["audio_only"]
                self.assertEqual(reasons.get("missing_audio" if mode == "padded" else "input_error"), 2)
                self.assertEqual(reasons["ok"], 13)


if __name__ == "__main__":
    unittest.main()
