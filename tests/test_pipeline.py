import io
import json
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_move_lengths import load_moves, print_summary
from dialogue_data.export import example_record, export_conversation, safe_name, write_example
from dialogue_data.labels import LabelMapping
from dialogue_data.selection import select, select_examples, with_context, word_example, word_window
from tests.helpers import conversation, write_wav


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.conversation = conversation()

    def test_label_filter_does_not_filter_context(self):
        example, = select_examples(self.conversation, ["answer"], before=10, after=1)
        self.assertEqual(example.context_ids, ["prior?", "later!"])
        self.assertEqual((example.clip_start, example.clip_end), (0, 5))
        self.assertEqual((example.target_start, example.target_end), (1, 2))

    def test_context_bounds_include_overlapping_prior_end(self):
        example, = select_examples(self.conversation, ["answer"], before=1)
        self.assertEqual((example.clip_start, example.clip_end), (0, 3))
        target, = select_examples(self.conversation, ["answer"], before=1, audio_scope="target")
        self.assertEqual((target.clip_start, target.clip_end), (1, 2))
        self.assertEqual(target.context_ids, ["prior?"])

    def test_time_filter_uses_full_containment(self):
        result = select(self.conversation.utterances, start=0.5, end=2.5)
        self.assertEqual([u.id for u in result], ["target/yes"])

    def test_word_window_interleaves_speakers_by_time(self):
        window, anchors = word_window(self.conversation.utterances, "target/yes", -1, 1, 1)
        self.assertEqual([w.text for w, _ in window], ["you", "yes", "sure"])
        self.assertEqual(anchors, {"w:4"})
        example = word_example(self.conversation, "target/yes", -1, 100, 0)
        self.assertEqual(example.selection["word_index"], 0)
        self.assertEqual(example.selection["anchor_positions"], [2])

    def test_native_labels_survive_mapping_and_exclusions_remain_context(self):
        mapping = LabelMapping("research", "1", {"answer": "affirmation", "question": None, "ack": None})
        mapped = mapping.apply(self.conversation)
        example, = select_examples(mapped, ["affirmation"], before=1, label_space="mapped")
        self.assertEqual(example.context_ids, ["prior?"])
        self.assertEqual(mapped.utterances[1].label, "answer")
        self.assertIsNone(self.conversation.utterances[1].mapped_label)
        row = example_record(mapped, example)
        self.assertEqual(row["label"], "affirmation")
        self.assertEqual(row["native_label"], "answer")
        self.assertEqual(row["provenance"]["label_mapping"]["version"], "1")

    def test_unknown_labels_require_an_explicit_policy(self):
        with self.assertRaisesRegex(ValueError, "unmapped label"):
            LabelMapping("partial", "1", {}).apply(self.conversation)
        mapped = LabelMapping("partial", "1", {"answer": "yes"}, unknown="exclude").apply(self.conversation)
        self.assertEqual(len(list(select_examples(mapped, label_space="mapped"))), 1)
        with self.assertRaisesRegex(ValueError, "explicit label mapping"):
            list(select_examples(self.conversation, label_space="mapped"))

    def test_untimed_text_and_missing_audio_are_supported(self):
        for utterance in self.conversation.utterances:
            utterance.start = utterance.end = None
            for word in utterance.words:
                word.start = word.end = None
        example, = select_examples(self.conversation, ["answer"], before=1)
        self.assertIsNone(example.clip_start)
        window, _ = word_window(self.conversation.utterances, "target/yes", 0, 1)
        self.assertEqual([w.text for w, _ in window], ["sure", "yes"])
        with tempfile.TemporaryDirectory() as tmp:
            row = write_example(self.conversation, example, Path(tmp) / "example")
            self.assertFalse(row["audio_available"])
            self.assertTrue((Path(tmp) / "example.json").is_file())
            with self.assertRaisesRegex(ValueError, "aligned timestamps"):
                write_example(self.conversation, example, Path(tmp) / "audio", save_audio=True)

    def test_invalid_windows_fail_explicitly(self):
        with self.assertRaises(ValueError):
            with_context(self.conversation.utterances, "target/yes", -1)
        with self.assertRaises(IndexError):
            word_window(self.conversation.utterances, "target/yes", 2)
        with self.assertRaises(KeyError):
            word_window(self.conversation.utterances, "missing")
        with self.assertRaises(ValueError):
            list(select_examples(self.conversation, after=-1))
        self.conversation.utterances[0].words[0].start = None
        with self.assertRaisesRegex(ValueError, "complete timing"):
            word_window(self.conversation.utterances, "target/yes", 0)

    def test_metadata_export_round_trip_and_analysis(self):
        with tempfile.TemporaryDirectory() as tmp:
            count = export_conversation(self.conversation, tmp, labels=["answer"], before=1)
            self.assertEqual(count, 1)
            path, = Path(tmp).rglob("manifest.jsonl")
            row = json.loads(path.read_text())
            self.assertEqual(row["target_id"], "target/yes")
            self.assertEqual(row["corpus"], "synthetic")
            self.assertEqual(row["sample_id"], "synthetic:conversation / arbitrary:target/yes")
            self.assertNotIn("schema_version", row)
            self.assertEqual(row["speaker"], "B")
            self.assertEqual(row["role"], "B")
            self.assertEqual(row["context_ids"], ["prior?"])
            self.assertFalse(row["audio_available"])
            sidecar = json.loads((path.parent / "target%2Fyes.json").read_text())
            self.assertEqual(sidecar["speaker"], row["speaker"])
            self.assertEqual(sidecar["role"], row["role"])
            words, seconds = load_moves(Path(tmp))
            self.assertEqual(words["answer"], [1])
            self.assertEqual(seconds["answer"], [1])
            with self.assertRaises(FileExistsError):
                export_conversation(self.conversation, tmp, labels=["answer"])

    def test_audio_export_tracks_actual_bounds_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "arbitrary.wav"
            write_wav(path)
            self.conversation.audio_sources["recording"].path = path
            example, = select_examples(self.conversation, ["answer"], before=1)
            row = write_example(self.conversation, example, Path(tmp) / "context", save_audio=True,
                                padding=1, mono=True, rate=20)
            extraction = row["audio_extraction"]
            self.assertEqual((extraction["start"], extraction["end"]), (0, 4))
            self.assertEqual(extraction["channels"], 1)
            self.assertEqual(extraction["sample_rate"], 20)
            self.assertEqual(extraction["resampler"], "linear")

    def test_legacy_and_untimed_manifests(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "dialogue" / "answer" / "manifest.jsonl"
            path.parent.mkdir(parents=True)
            path.write_text(json.dumps({"text": "yes", "start": None, "end": None}) + "\n")
            words, seconds = load_moves(Path(tmp))
            self.assertEqual(words["answer"], [1])
            self.assertEqual(seconds["answer"], [])
            from contextlib import redirect_stdout
            stream = io.StringIO()
            with redirect_stdout(stream):
                print_summary(words, seconds, ["answer"])
            self.assertIn("n/a", stream.getvalue())

    def test_multiple_sources_require_explicit_audio_resolution(self):
        self.conversation.utterances[0].audio_source = "other"
        example, = select_examples(self.conversation, ["answer"], before=1)
        self.assertIsNone(example.audio_source)
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "one known source"):
                write_example(self.conversation, example, Path(tmp) / "clip", save_audio=True)

    def test_metadata_only_overwrite_does_not_pair_with_stale_audio(self):
        example, = select_examples(self.conversation, ["answer"])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "example"
            base.with_suffix(".wav").write_bytes(b"previous experiment")
            with self.assertRaisesRegex(FileExistsError, "stale"):
                write_example(self.conversation, example, base, overwrite=True)
            self.assertFalse(base.with_suffix(".json").exists())

    def test_output_ids_cannot_traverse_directories(self):
        for value in ("../example", "/tmp/example", "..", "."):
            name = safe_name(value)
            self.assertNotIn("/", name)
            self.assertNotIn(name, {".", ".."})
