import io
import json
import struct
import tempfile
import unittest
import wave
from pathlib import Path

from dialogue_data.adapters.hcrc import HCRCAdapter
from dialogue_data.export import partner_overlap
from dialogue_data.models import Conversation, Utterance, Word
from dialogue_data.speaker_clip import (
    DEFAULT_PAD_SECONDS, build_instance_padded_clips, build_instance_speaker_clip,
    build_speaker_clip, check_instance_boundaries, intervals_overlap, main,
    padded_clip_path, save_export_overlap, save_export_speaker_clips,
    save_instance_speaker_clip,
    select_covering_window,
)

INSTANCE = (Path(__file__).resolve().parents[1]
            / "exports/acknowledge/conversations/no_eye_contact/unfamiliar/q2nc1/instance_1")


def _stereo(path, frames, rate=10):
    with wave.open(str(path), "wb") as audio:
        audio.setnchannels(2)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(b"".join(struct.pack("<hh", left, right) for left, right in frames))


def _samples(wav_bytes):
    with wave.open(io.BytesIO(wav_bytes), "rb") as audio:
        frames = audio.readframes(audio.getnframes())
        return audio.getnchannels(), audio.getframerate(), struct.unpack("<" + "h" * (len(frames) // 2), frames)


class SpeakerClipTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.wav = self.root / "clip.wav"
        frames = [(100 + index, 500 + index) for index in range(10)]
        _stereo(self.wav, frames)
        self.partner = [(0.75, 0.9)]

    def test_giver_pad_keeps_channel_0_inside_the_clip(self):
        clip = build_speaker_clip(
            self.wav, "g", 0.0, 1.0, 0.4, 0.6, self.partner, padding=0.2)
        channels, rate, samples = _samples(clip.wav)
        self.assertEqual((channels, rate, clip.channel), (1, 10, 0))
        self.assertEqual(samples, tuple(range(102, 108)))
        self.assertEqual((clip.start, clip.end), (0.2, 0.8))
        self.assertTrue(clip.full_pad)
        self.assertTrue(clip.partner_overlap)
        self.assertEqual(DEFAULT_PAD_SECONDS, 0.15)

    def test_follower_uses_channel_1_and_a_boundary_does_not_overlap(self):
        clip = build_speaker_clip(
            self.wav, "f", 0.0, 1.0, 0.4, 0.6, [(0.8, 0.9)], padding=0.2)
        _channels, _rate, samples = _samples(clip.wav)
        self.assertEqual(clip.channel, 1)
        self.assertEqual(samples, tuple(range(502, 508)))
        self.assertFalse(clip.partner_overlap)

    def test_pad_stops_at_the_clip_edge(self):
        clip = build_speaker_clip(self.wav, "g", 0.0, 1.0, 0.0, 0.2, padding=0.5)
        self.assertEqual((clip.start, clip.end), (0.0, 0.7))
        self.assertFalse(clip.full_pad)
        self.assertLess(clip.pad_before, 0.5)
        _channels, _rate, samples = _samples(clip.wav)
        self.assertEqual(samples, tuple(range(100, 107)))

    def test_mono_source_and_bad_times_are_rejected(self):
        mono = self.root / "mono.wav"
        with wave.open(str(mono), "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(10)
            audio.writeframes(struct.pack("<10h", *range(10)))
        with self.assertRaises(ValueError):
            build_speaker_clip(mono, "g", 0.0, 1.0, 0.0, 0.2)
        with self.assertRaises(ValueError):
            build_speaker_clip(self.wav, "x", 0.0, 1.0, 0.0, 0.2)
        with self.assertRaises(ValueError):
            build_speaker_clip(self.wav, "g", 0.0, 1.0, 0.0, 0.2, padding=-0.1)

    def test_overlap_rule_matches_the_export_flag(self):
        conversation = Conversation("hcrc", "demo", [
            Utterance("demo", "f", "target", "acknowledge", 0.4, 0.6, "aye",
                      [Word("t", "aye", 0.4, 0.6)]),
            Utterance("demo", "g", "other", "instruct", 0.7, 0.9, "go",
                      [Word("o", "go", 0.75, 0.9)]),
        ])
        target = conversation.utterances[0]
        self.assertFalse(partner_overlap(conversation, target))
        self.assertTrue(intervals_overlap(0.2, 0.8, [(0.75, 0.9)]))
        self.assertFalse(intervals_overlap(0.2, 0.75, [(0.75, 0.9)]))

    def test_shortest_covering_window_is_selected(self):
        rows = [
            {"start": 0.0, "end": 5.0, "context_words": 8, "audio": "8.wav"},
            {"start": 0.2, "end": 1.2, "context_words": 1, "audio": "1.wav"},
            {"start": 0.5, "end": 0.6, "context_words": 0, "audio": "tight.wav"},
        ]
        chosen = select_covering_window(rows, 0.4, 0.6, padding=0.2)
        self.assertEqual(chosen["audio"], "1.wav")
        self.assertIsNone(select_covering_window(
            [{"start": 1.0, "end": 2.0, "context_words": 1, "audio": "1.wav"}],
            0.4, 0.6, padding=0.0))

    def test_instance_folder_returns_a_clip_and_writes_nothing(self):
        folder = self.root / "instance_1"
        (folder / "surrounding").mkdir(parents=True)
        frames = [(index, 1000 + index) for index in range(10)]
        _stereo(folder / "surrounding" / "1.wav", frames)
        record = {
            "move": "target", "speaker_id": "f", "start": 0.4, "end": 0.6,
        }
        windows = [{"start": 0.0, "end": 1.0, "context_words": 1, "audio": "1.wav"}]
        (folder / "instance_1.json").write_text(json.dumps(record))
        (folder / "surrounding" / "instance_1.json").write_text(json.dumps(windows))
        conversation = Conversation("hcrc", "demo", [
            Utterance("demo", "f", "target", "acknowledge", 0.4, 0.6, "aye",
                      [Word("t", "aye", 0.4, 0.6)]),
            Utterance("demo", "g", "other", "instruct", 0.7, 0.9, "go",
                      [Word("o", "go", 0.7, 0.9)]),
        ])
        before = {path.name for path in folder.rglob("*")}
        clip = build_instance_speaker_clip(folder, conversation, padding=0.2)
        self.assertEqual({path.name for path in folder.rglob("*")}, before)
        self.assertEqual(clip.channel, 1)
        self.assertTrue(clip.partner_overlap)
        _channels, _rate, samples = _samples(clip.wav)
        self.assertEqual(samples, tuple(range(1002, 1008)))

    @unittest.skipUnless((INSTANCE / "surrounding" / "1.wav").is_file(),
                         "checked-in surrounding clip is absent")
    def test_checked_in_q2nc1_clip_uses_the_follower_channel(self):
        conversation = HCRCAdapter().load_conversation("q2nc1")
        clip = build_instance_speaker_clip(INSTANCE, conversation)
        channels, rate, _samples_kept = _samples(clip.wav)
        self.assertEqual((clip.speaker, clip.channel, channels, rate), ("f", 1, 1, 20000))
        self.assertLessEqual(clip.start, 193.2024)
        self.assertGreaterEqual(clip.end, 193.5421)
        self.assertLess(clip.end - clip.start, 193.5421 - 193.2024 + 2 * DEFAULT_PAD_SECONDS + 0.001)
        expected = False
        for utterance in conversation.utterances:
            if utterance.speaker == "f":
                continue
            for word in utterance.words:
                if word.start is not None and word.end is not None and word.start < clip.end and word.end > clip.start:
                    expected = True
        self.assertEqual(clip.partner_overlap, expected)
        self.assertFalse((INSTANCE / "speaker.wav").exists())


def _expected(folder):
    return [
        padded_clip_path(folder, "target"),
        padded_clip_path(folder, "before", 1),
        padded_clip_path(folder, "after", 1),
        padded_clip_path(folder, "surrounding", 1),
    ]


def _instance(root, name, move, original=b"original-wav"):
    folder = root / "acknowledge" / name
    (folder / "surrounding").mkdir(parents=True)
    (folder / "before").mkdir()
    (folder / "after").mkdir()
    _stereo(folder / "surrounding" / "1.wav", [(index, 1000 + index) for index in range(10)])
    (folder / "before" / "1.wav").write_bytes(b"before-original")
    (folder / "after" / "1.wav").write_bytes(b"after-original")
    record = {
        "move": move, "speaker_id": "f", "start": 0.4, "end": 0.6, "conversation_id": "demo",
    }
    (folder / f"{name}.json").write_text(json.dumps(record))
    (folder / "surrounding" / f"{name}.json").write_text(json.dumps(
        [{"start": 0.0, "end": 1.0, "context_words": 1, "audio": "1.wav"}]))
    (folder / "before" / f"{name}.json").write_text(json.dumps(
        [{"start": 0.0, "end": 0.4, "context_words": 1, "audio": "1.wav"}]))
    (folder / "after" / f"{name}.json").write_text(json.dumps(
        [{"start": 0.6, "end": 1.0, "context_words": 1, "audio": "1.wav"}]))
    (folder / f"{name}.wav").write_bytes(original)
    return folder


class SaveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.conversation = Conversation("hcrc", "demo", [
            Utterance("demo", "f", "target-a", "acknowledge", 0.4, 0.6, "aye",
                      [Word("a", "aye", 0.4, 0.6)]),
            Utterance("demo", "f", "target-b", "acknowledge", 0.4, 0.6, "aye",
                      [Word("b", "aye", 0.4, 0.6)]),
            Utterance("demo", "g", "other", "instruct", 0.7, 0.9, "go",
                      [Word("o", "go", 0.7, 0.9)]),
        ])

    def test_batch_saves_padded_clips_and_keeps_the_originals(self):
        first = _instance(self.root, "instance_1", "target-a", b"original-one")
        second = _instance(self.root, "instance_2", "target-b", b"original-two")
        calls = []

        def load(conversation_id):
            calls.append(conversation_id)
            return self.conversation

        saved, skipped, rejected = save_export_speaker_clips(self.root, load, padding=0.2)
        self.assertEqual(calls, ["demo"])
        self.assertEqual(skipped, [])
        self.assertEqual(rejected, [])
        self.assertEqual(saved, _expected(first) + _expected(second))
        self.assertEqual((first / "instance_1.wav").read_bytes(), b"original-one")
        self.assertEqual((second / "instance_2.wav").read_bytes(), b"original-two")
        self.assertEqual((first / "before" / "1.wav").read_bytes(), b"before-original")
        self.assertEqual((first / "after" / "1.wav").read_bytes(), b"after-original")
        _channels, _rate, samples = _samples(
            (first / "padded" / "instance_1.padded.target.wav").read_bytes())
        self.assertEqual(samples, tuple(range(1002, 1008)))
        sidecar = json.loads((first / "padded" / "instance_1.padded.target.json").read_text())
        self.assertTrue(sidecar["partner_overlap"])
        self.assertTrue(sidecar["full_pad"])
        self.assertIn("boundary_mismatches", sidecar)
        again, skipped_again, rejected_again = save_export_speaker_clips(
            self.root, load, padding=0.2)
        self.assertEqual(again, [])
        self.assertEqual(skipped_again, saved)
        self.assertEqual(rejected_again, [])
        self.assertEqual((first / "instance_1.wav").read_bytes(), b"original-one")
        self.assertEqual(
            save_instance_speaker_clip(first, self.conversation, padding=0.2),
            ([], _expected(first), []))

    def test_context_clips_use_the_speaker_channel_and_the_overlap_flag(self):
        folder = _instance(self.root, "instance_1", "target-a")
        built_clips, rejected = build_instance_padded_clips(
            folder, self.conversation, padding=0.2)
        self.assertEqual(rejected, [])
        built = {
            (clip_type, width): clip
            for clip_type, width, clip in built_clips
        }
        self.assertEqual(set(built), {
            ("target", None), ("before", 1), ("after", 1), ("surrounding", 1)})
        self.assertEqual(built[("before", 1)].channel, 1)
        self.assertFalse(built[("before", 1)].partner_overlap)
        self.assertTrue(built[("after", 1)].partner_overlap)
        self.assertTrue(built[("surrounding", 1)].partner_overlap)
        self.assertFalse((folder / "padded").exists())

    def test_duration_mismatch_skips_that_window_and_continues(self):
        bad = _instance(self.root, "instance_1", "target-a")
        good = _instance(self.root, "instance_2", "target-b")
        surrounding = bad / "surrounding" / "instance_1.json"
        rows = json.loads(surrounding.read_text())
        rows[0]["end"] = 5.0
        surrounding.write_text(json.dumps(rows))

        def load(_conversation_id):
            return self.conversation

        saved, skipped, rejected = save_export_speaker_clips(self.root, load, padding=0.2)
        self.assertEqual(saved, _expected(good))
        self.assertEqual(skipped, [])
        self.assertEqual(rejected, [bad / "surrounding" / "1.wav"])
        self.assertFalse((bad / "padded").exists())
        self.assertTrue((good / "padded" / "instance_2.padded.target.wav").is_file())

    def test_boundary_check_flags_word_time_and_channel_mismatches(self):
        folder = _instance(self.root, "instance_9", "target-a", b"original-wav")
        aligned = check_instance_boundaries(folder, self.conversation)
        self.assertIn("target wav cannot be read", aligned["mismatches"])
        self.assertNotIn("target bounds differ from word times", aligned["mismatches"])
        self.assertNotIn("speaker channel is not the louder channel", aligned["mismatches"])
        record_path = folder / "instance_9.json"
        record = json.loads(record_path.read_text())
        record["start"] = 0.0
        record_path.write_text(json.dumps(record))
        shifted = check_instance_boundaries(folder, self.conversation)
        self.assertIn("target bounds differ from word times", shifted["mismatches"])
        self.assertFalse(shifted["matches"])

    def test_overlap_command_updates_existing_json_and_skips_bad_files(self):
        folder = _instance(self.root, "instance_1", "target-a", b"original-one")
        record_path = folder / "instance_1.json"
        original = json.loads(record_path.read_text())
        original["text"] = "aye"
        record_path.write_text(json.dumps(original))
        wav_before = (folder / "instance_1.wav").read_bytes()
        padded = folder / "padded"
        padded.mkdir()
        sidecar_path = padded / "instance_1.padded.after.1.json"
        sidecar_path.write_text(json.dumps({
            "clip_type": "after", "start": 0.6, "end": 1.0, "full_pad": True,
        }))
        missing = self.root / "instance_gap"
        missing.mkdir()
        bad = self.root / "instance_bad"
        bad.mkdir()
        (bad / "instance_bad.json").write_text("{")

        broken = _instance(self.root, "instance_3", "target-a")
        (broken / "before" / "instance_3.json").write_text("{")

        result = save_export_overlap(self.root, lambda _conversation_id: self.conversation)

        self.assertEqual(result["recorded"], [
            str(record_path), str(broken / "instance_3.json"),
        ])
        self.assertEqual(
            {item["status"] for item in result["skipped"]}, {"missing", "unreadable"})
        broken_before = next(
            item for item in result["skipped"]
            if Path(item["path"]) == broken / "before" / "instance_3.json")
        self.assertEqual(broken_before["status"], "unreadable")
        self.assertEqual((broken / "before" / "instance_3.json").read_text(), "{")
        updated = json.loads(record_path.read_text())
        self.assertEqual(updated["text"], "aye")
        self.assertEqual(updated["move"], "target-a")
        self.assertEqual(updated["start"], 0.4)
        self.assertFalse(updated["partner_overlap"])
        self.assertEqual(updated["partner_words"], [])
        self.assertEqual((folder / "instance_1.wav").read_bytes(), wav_before)
        sidecar = json.loads(sidecar_path.read_text())
        self.assertTrue(sidecar["full_pad"])
        self.assertTrue(sidecar["partner_overlap"])
        self.assertEqual(sidecar["partner_words"][0]["id"], "o")
        self.assertEqual(sidecar["partner_words"][0]["text"], "go")
        self.assertFalse((padded / "instance_1.padded.after.1.wav").exists())
        before = json.loads((folder / "before" / "instance_1.json").read_text())
        self.assertEqual(before[0]["start"], 0.0)
        self.assertEqual(before[0]["end"], 0.4)
        self.assertEqual(before[0]["audio"], "1.wav")
        self.assertFalse(before[0]["partner_overlap"])
        self.assertEqual(before[0]["partner_words"], [])
        after = json.loads((folder / "after" / "instance_1.json").read_text())
        self.assertEqual(after[0]["start"], 0.6)
        self.assertEqual(after[0]["end"], 1.0)
        self.assertTrue(after[0]["partner_overlap"])
        self.assertEqual(after[0]["partner_words"][0]["id"], "o")
        surrounding = json.loads((folder / "surrounding" / "instance_1.json").read_text())
        self.assertEqual(surrounding[0]["start"], 0.0)
        self.assertEqual(surrounding[0]["end"], 1.0)
        self.assertEqual(surrounding[0]["context_words"], 1)
        self.assertTrue(surrounding[0]["partner_overlap"])

    def test_padded_command_is_the_batch_entry(self):
        empty = self.root / "exports"
        empty.mkdir()
        self.assertEqual(main(["padded", str(empty)]), 0)
        self.assertEqual(main(["overlap", str(empty)]), 0)
        with self.assertRaises(SystemExit):
            main([str(empty)])


if __name__ == "__main__":
    unittest.main()
