import struct
import tempfile
import unittest
import wave
from pathlib import Path

from dialogue_data.adapters.hcrc import HCRCAdapter
from dialogue_data.channel_map import (
    ASSUMED_SPEAKER_CHANNELS, check_available_mixes, check_speaker_channels, solo_intervals,
)
from dialogue_data.models import Conversation, Utterance, Word


def _conversation(giver=(0.0, 0.5), follower=(1.0, 1.5)):
    utterances = [
        Utterance("demo", "g", "g1", "instruct", giver[0], giver[1], "go",
                  [Word("gw", "go", giver[0], giver[1])]),
        Utterance("demo", "f", "f1", "acknowledge", follower[0], follower[1], "ok",
                  [Word("fw", "ok", follower[0], follower[1])]),
    ]
    return Conversation("hcrc", "demo", utterances, speakers={"g": "giver", "f": "follower"})


def _wav(path, channels, frames, rate=10):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(channels)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        width = "h" * channels
        audio.writeframes(b"".join(struct.pack("<" + width, *frame) for frame in frames))


class ChannelMapTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.conversation = _conversation()

    def test_assumed_map_is_giver_then_follower(self):
        self.assertEqual(ASSUMED_SPEAKER_CHANNELS, {"g": 0, "f": 1})
        source = HCRCAdapter(data_dir=self.root).audio_source("q1ec1")
        self.assertEqual(source.speaker_channels, {"g": 0, "f": 1})
        self.assertFalse(source.available)

    def test_missing_mix_leaves_agreement_empty(self):
        adapter = HCRCAdapter()
        conversation = adapter.load_conversation("q1ec1")
        report = check_speaker_channels(conversation, self.root / "missing.mix.wav")
        self.assertEqual(report.status, "audio_missing")
        self.assertFalse(report.examined)
        self.assertIsNone(report.agrees)
        self.assertGreater(report.solo_seconds["g"], 1)
        self.assertGreater(report.solo_seconds["f"], 1)

    def test_an_overlapping_word_is_left_out(self):
        overlap = _conversation(giver=(0.0, 1.0), follower=(0.5, 1.5))
        self.assertEqual(solo_intervals(overlap, "g"), [])
        self.assertEqual(solo_intervals(overlap, "f"), [])
        touch = _conversation(giver=(0.0, 1.0), follower=(1.0, 1.5))
        self.assertEqual(solo_intervals(touch, "g"), [(0.0, 1.0)])
        self.assertEqual(solo_intervals(touch, "f"), [(1.0, 1.5)])

    def test_matching_energy_agrees_after_the_file_is_read(self):
        path = self.root / "match.wav"
        _wav(path, 2, [(1000, 100)] * 5 + [(0, 0)] * 5 + [(100, 1000)] * 5)
        report = check_speaker_channels(self.conversation, path, min_solo_seconds=0.4)
        self.assertEqual(report.status, "agrees")
        self.assertTrue(report.examined)
        self.assertTrue(report.agrees)
        self.assertEqual(report.louder, {"g": 0, "f": 1})

    def test_swapped_energy_disagrees(self):
        path = self.root / "swap.wav"
        _wav(path, 2, [(100, 1000)] * 5 + [(0, 0)] * 5 + [(1000, 100)] * 5)
        report = check_speaker_channels(self.conversation, path, min_solo_seconds=0.4)
        self.assertEqual((report.status, report.examined, report.agrees), ("disagrees", True, False))
        self.assertEqual(report.louder, {"g": 1, "f": 0})

    def test_equal_energy_stays_ambiguous(self):
        path = self.root / "flat.wav"
        _wav(path, 2, [(1000, 1000)] * 15)
        report = check_speaker_channels(self.conversation, path, min_solo_seconds=0.4)
        self.assertEqual(report.status, "ambiguous")
        self.assertTrue(report.examined)
        self.assertIsNone(report.agrees)

    def test_mono_file_is_unsupported(self):
        path = self.root / "mono.wav"
        _wav(path, 1, [(1000,)] * 15)
        report = check_speaker_channels(self.conversation, path, min_solo_seconds=0.4)
        self.assertEqual(report.status, "unsupported_audio")
        self.assertFalse(report.examined)
        self.assertIsNone(report.agrees)

    def test_short_solo_speech_does_not_read_a_bad_file(self):
        path = self.root / "short.wav"
        path.write_text("not a wav")
        conversation = _conversation(giver=(0.0, 0.2), follower=(0.4, 0.6))
        report = check_speaker_channels(conversation, path)
        self.assertEqual(report.status, "insufficient_solo_speech")
        self.assertFalse(report.examined)
        self.assertIsNone(report.agrees)

    def test_available_mixes_reports_every_file_present(self):
        signals = self.root / "signals"
        signals.mkdir()
        _wav(signals / "one.mix.wav", 2, [(1000, 100)] * 5 + [(0, 0)] * 5 + [(100, 1000)] * 5)
        _wav(signals / "two.mix.wav", 2, [(100, 1000)] * 5 + [(0, 0)] * 5 + [(1000, 100)] * 5)
        one, two = _conversation(), _conversation()
        one.id, two.id = "one", "two"
        reports = check_available_mixes(
            signals, {"one": one, "two": two}.get, min_solo_seconds=0.4)
        self.assertEqual([report.conversation_id for report in reports], ["one", "two"])
        self.assertEqual([report.agrees for report in reports], [True, False])
        self.assertEqual(check_available_mixes(self.root / "empty", {}.get), [])

    def test_duplicate_channel_is_rejected(self):
        path = self.root / "unused.wav"
        with self.assertRaises(ValueError):
            check_speaker_channels(self.conversation, path, assumed={"g": 0, "f": 0})


if __name__ == "__main__":
    unittest.main()
