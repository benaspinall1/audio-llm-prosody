import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from baselines.audio_input import AudioInputError, prepare_target_audio
from baselines.data import ContextUtterance
from tests.baseline_helpers import NATIVE_LABELS, left_samples, synthetic_examples


def _examples(tmp, **kwargs):
    return synthetic_examples(tmp, **kwargs)[0]


class TargetAudioTests(unittest.TestCase):
    def test_exported_target_clip_holds_exactly_the_target_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp)["target/yes"]  # target 1-2 s of a 6 s recording
            audio = prepare_target_audio(example)
            self.assertEqual(audio.method, "crop_exported_clip")
            self.assertEqual(left_samples(audio.wav_bytes), list(range(100, 200)))
            self.assertEqual((audio.start, audio.end, audio.num_frames), (1.0, 2.0, 100))

    def test_wider_clip_is_cropped_to_target_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp)["target/yes"]
            # A context-spanning clip (here the whole 0-6 s recording) must never pass through whole.
            wide = replace(example, audio=replace(example.audio, clip_path=Path(tmp) / "recording.wav",
                                                  clip_start=0.0, clip_end=6.0))
            audio = prepare_target_audio(wide)
            self.assertEqual(left_samples(audio.wav_bytes), list(range(100, 200)))
            self.assertEqual((audio.start, audio.end), (1.0, 2.0))

    def test_nonzero_source_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            later = _examples(tmp, offset=0.5)["later!"]  # target 4-5 s; recording starts at 0.5 s
            self.assertEqual((later.audio.clip_start, later.audio.clip_end), (4.0, 5.0))
            audio = prepare_target_audio(later)
            self.assertEqual(left_samples(audio.wav_bytes), list(range(350, 450)))
            self.assertEqual((audio.start, audio.end), (4.0, 5.0))

    def test_missing_clip_falls_back_to_local_source_then_reports_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp)["target/yes"]
            example.audio.clip_path.unlink()
            audio = prepare_target_audio(example)
            self.assertEqual(audio.method, "extract_source")
            self.assertEqual(left_samples(audio.wav_bytes), list(range(100, 200)))
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp, keep_source=False)["target/yes"]
            example.audio.clip_path.unlink()
            with self.assertRaises(AudioInputError) as caught:
                prepare_target_audio(example)
            self.assertEqual(caught.exception.status, "missing_audio")

    def test_absent_and_invalid_timing(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp)["target/yes"]
            for start, end in [(None, 2.0), (1.0, None), (2.0, 2.0), (2.0, 1.0), (float("nan"), 2.0)]:
                with self.assertRaises(AudioInputError) as caught:
                    prepare_target_audio(replace(example, target_start=start, target_end=end))
                self.assertEqual(caught.exception.status, "input_error")

    def test_target_outside_clip_and_inconsistent_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp)["target/yes"]
            moved = replace(example, audio=replace(example.audio, clip_start=1.5, clip_end=2.5))
            with self.assertRaisesRegex(AudioInputError, "outside the exported clip"):
                prepare_target_audio(moved)
            stretched = replace(example, audio=replace(example.audio, clip_end=2.5))
            with self.assertRaisesRegex(AudioInputError, "disagrees"):
                prepare_target_audio(stretched)
            unbounded = replace(example, audio=replace(example.audio, clip_start=None))
            with self.assertRaisesRegex(AudioInputError, "bounds"):
                prepare_target_audio(unbounded)

    def test_clip_two_frames_shorter_than_the_annotation_is_accepted(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp)["target/yes"]  # clip holds 1.00-2.00 s at 100 frames per second
            audio = prepare_target_audio(replace(example, target_end=2.02))
            self.assertEqual(left_samples(audio.wav_bytes), list(range(100, 200)))
            self.assertEqual((audio.start, audio.end, audio.num_frames), (1.0, 2.0, 100))
            with self.assertRaisesRegex(AudioInputError, "outside the exported clip"):
                prepare_target_audio(replace(example, target_end=2.03))

    def test_corrupt_wav(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp)["target/yes"]
            example.audio.clip_path.write_bytes(b"not a wav")
            with self.assertRaisesRegex(AudioInputError, "readable"):
                prepare_target_audio(example)

    def test_overlapping_context_speech_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            examples = _examples(tmp)
            self.assertEqual(prepare_target_audio(examples["later!"]).overlapping_context, 0)
            overlapping = replace(examples["later!"], context=(
                ContextUtterance("run1", "B", "mm", 3.9, 4.2, "before"),))
            self.assertEqual(prepare_target_audio(overlapping).overlapping_context, 1)

    def test_errors_do_not_reveal_label_bearing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            example = _examples(tmp, root="TRUE_LABEL_SENTINEL", keep_source=False)["target/yes"]
            self.assertIn("TRUE_LABEL_SENTINEL", str(example.audio.clip_path))
            example.audio.clip_path.unlink()
            with self.assertRaises(AudioInputError) as caught:
                prepare_target_audio(example)
            self.assertNotIn("TRUE_LABEL_SENTINEL", str(caught.exception))
            for label in NATIVE_LABELS:
                self.assertNotIn(label, str(caught.exception).split())


if __name__ == "__main__":
    unittest.main()
