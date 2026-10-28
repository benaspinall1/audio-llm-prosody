import io
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from dialogue_data.audio import extract_audio
from dialogue_data.models import AudioSource
from tests.helpers import write_wav


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "recording.wav"
        write_wav(self.path)
        self.source = AudioSource("not-a-dialogue-id", self.path)

    def test_exact_frame_slice_and_stereo_preservation(self):
        clip = extract_audio(self.source, 1, 2)
        with wave.open(io.BytesIO(clip.data), "rb") as audio:
            self.assertEqual((audio.getnframes(), audio.getframerate(), audio.getnchannels()), (10, 10, 2))
            self.assertEqual(struct.unpack("<hh", audio.readframes(1)), (10, -10))

    def test_channel_selection_and_offset(self):
        self.source.timeline_offset = 100
        clip = extract_audio(self.source, 101, 102, channel=1)
        self.assertEqual((clip.start, clip.end), (101, 102))
        with wave.open(io.BytesIO(clip.data), "rb") as audio:
            self.assertEqual(audio.getnchannels(), 1)
            self.assertEqual(struct.unpack("<h", audio.readframes(1)), (-10,))

    def test_padding_clamps_to_recording_bounds(self):
        clip = extract_audio(self.source, 0.5, 9.5, padding=2)
        self.assertEqual((clip.start, clip.end), (0, 10))

    def test_downmix_and_resample(self):
        clip = extract_audio(self.source, 1, 2, mono=True, rate=20)
        with wave.open(io.BytesIO(clip.data), "rb") as audio:
            self.assertEqual((audio.getnframes(), audio.getframerate(), audio.getnchannels()), (20, 20, 1))
            self.assertEqual(audio.readframes(20), bytes(40))

    def test_invalid_ranges_and_transformations(self):
        for start, end, options in [(2, 1, {}), (0, 1, {"padding": -1}),
                                    (20, 21, {}), (-3, -2, {}),
                                    (0, float("nan"), {}), (0, 1, {"rate": 0}),
                                    (0, 1, {"channel": 2}), (None, 1, {})]:
            with self.subTest(start=start, end=end, options=options), self.assertRaises(ValueError):
                extract_audio(self.source, start, end, **options)

    def test_missing_recording(self):
        with self.assertRaises(FileNotFoundError):
            extract_audio(AudioSource("missing"), 0, 1)


if __name__ == "__main__":
    unittest.main()
