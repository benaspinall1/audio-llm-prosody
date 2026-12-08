import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from dialogue_data.bleed_correlation import (
    instance_bleed_correlation, normalized_cross_correlation,
)
from dialogue_data.models import Conversation, Utterance, Word


def _stereo(path, frames, rate):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"".join(struct.pack("<hh", left, right) for left, right in frames))


class BleedCorrelationTests(unittest.TestCase):
    def test_identical_signals_peak_at_lag_zero(self):
        signal = [float(i % 5) for i in range(30)]
        peak, lag, lag_zero = normalized_cross_correlation(signal, signal, 5)
        self.assertAlmostEqual(peak, 1.0)
        self.assertEqual(lag, 0)
        self.assertAlmostEqual(lag_zero, 1.0)

    def test_delayed_other_channel_peaks_at_that_lag(self):
        talking = [float((i * 3) % 11) for i in range(40)]
        other = [0.0, 0.0, 0.0] + talking[:-3]
        peak, lag, _lag_zero = normalized_cross_correlation(talking, other, 6)
        self.assertAlmostEqual(peak, 1.0, places=6)
        self.assertEqual(lag, 3)

    def test_unrelated_signals_stay_weak(self):
        talking = [float(i) for i in range(40)]
        other = [1.0, -1.0] * 20
        peak, _lag, lag_zero = normalized_cross_correlation(talking, other, 4)
        self.assertLess(abs(peak), 0.35)
        self.assertLess(abs(lag_zero), 0.35)

    def test_instance_correlates_the_two_channels_and_writes_nothing(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        instance = root / "instance_1"
        surrounding = instance / "surrounding"
        surrounding.mkdir(parents=True)
        rate = 1000
        talking = [0] * 500
        for index, value in enumerate((400, -200, 800, -600, 300, 100, -400, 500)):
            talking[20 + index] = value
        other = [0, 0] + [value // 2 for value in talking[:-2]]
        _stereo(surrounding / "1.wav", list(zip(talking, other)), rate)
        (instance / "instance_1.json").write_text(json.dumps({
            "move": "demo.g.move.1",
            "speaker_id": "g",
            "start": 0.0,
            "end": 0.5,
        }))
        (surrounding / "instance_1.json").write_text(json.dumps([{
            "start": 0.0, "end": 0.5, "context_words": 1, "audio": "1.wav",
        }]))
        before = instance / "before"
        after = instance / "after"
        before.mkdir()
        after.mkdir()
        (before / "instance_1.json").write_text("[]")
        (after / "instance_1.json").write_text("[]")
        conversation = Conversation(
            corpus="hcrc", id="demo",
            utterances=[Utterance(
                dialogue="demo", speaker="g", id="demo.g.move.1", label="acknowledge",
                start=0.0, end=0.5, text="aye",
                words=[Word(id="w", text="aye", start=0.0, end=0.5)],
            )],
        )
        result = instance_bleed_correlation(instance, conversation, max_lag_seconds=0.05)
        self.assertEqual(result.talking_channel, 0)
        self.assertEqual(result.other_channel, 1)
        self.assertEqual(result.quieter_channel, 1)
        self.assertEqual(result.lag_samples, 2)
        self.assertGreater(result.peak_correlation, 0.99)
        self.assertTrue(result.supports_bleed)
        self.assertTrue(result.solo)
        self.assertFalse(result.boundary_flagged)
        self.assertEqual(list(instance.rglob("*.wav")), [surrounding / "1.wav"])


if __name__ == "__main__":
    unittest.main()
