import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from scripts.analyze_move_lengths import load_moves, print_summary
from dialogue_data.__main__ import main
from data_loader import (Familiarity, SampleQuery, ambiguous_words, export_conversation_clips,
                        label_diverse_words, load_conversation_index, load_sample, load_samples)
from dialogue_data.export import (conversation_directory, example_record, export_conversation,
                                  load_report, resolve_source_audio, safe_name,
                                  source_audio_reference, write_example)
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
        self.assertEqual(mapped.utterances[1].mapped_label, "affirmation")
        self.assertEqual(mapped.utterances[1].label, "answer")
        self.assertEqual(mapped.metadata["label_mapping"]["version"], "1")
        self.assertEqual(set(example_record(mapped, example)),
                         {"sample_id", "move", "audio", "start", "end", "text", "context_words"})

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
            self.assertIsNone(row["audio"])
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
            self.assertEqual(row["text"], "yes")
            self.assertEqual(row["context_words"], 0)
            self.assertIsNone(row["audio"])
            self.assertEqual(set(row), {"sample_id", "move", "audio", "start", "end", "text", "context_words"})
            sidecar_path = path.parent / "instance_1" / "instance_1.json"
            sidecar = json.loads(sidecar_path.read_text())
            self.assertEqual(sidecar["text"], "yes")
            before_path = sidecar_path.parent / "before" / "instance_1.json"
            before = json.loads(before_path.read_text())
            self.assertTrue(before_path.read_text().startswith("[\n  {"))
            self.assertEqual([item["context_words"] for item in before], [1, 2, 3, 4, 5, 6])
            identity = "answer/target%2Fyes/target/0"
            self.assertEqual(row["move"], "target/yes")
            self.assertEqual(row["sample_id"], identity)
            self.assertEqual(set(before[0]),
                             {"sample_id", "move", "audio", "start", "end", "text", "context_words", "speakers"})
            self.assertEqual(before[0]["move"], "target/yes")
            self.assertEqual(before[0]["sample_id"], "answer/target%2Fyes/before/1")
            self.assertEqual(before[0]["text"], "you yes")
            self.assertEqual((before[0]["start"], before[0]["end"]), (0.5, 2.0))
            self.assertIsNone(before[0]["audio"])
            self.assertEqual(before[0]["speakers"], {"A": "you", "B": "yes"})
            self.assertEqual(before[1]["text"], "are you yes")
            self.assertEqual(before[1]["speakers"], {"A": "are you", "B": "yes"})
            after = json.loads((sidecar_path.parent / "after" / "instance_1.json").read_text())[0]
            self.assertEqual(after["text"], "yes sure")
            self.assertEqual((after["start"], after["end"]), (1.0, 3.0))
            self.assertEqual(after["speakers"], {"B": "yes", "A": "sure"})
            surrounding = json.loads(
                (sidecar_path.parent / "surrounding" / "instance_1.json").read_text())[0]
            self.assertEqual(surrounding["text"], "you yes sure")
            self.assertEqual((surrounding["start"], surrounding["end"]), (0.5, 3.0))
            self.assertEqual(surrounding["speakers"], {"A": "you sure", "B": "yes"})
            words, seconds = load_moves(Path(tmp))
            self.assertEqual(sum(len(group) for group in words.values()), 1)
            self.assertEqual(sum(len(group) for group in seconds.values()), 1)
            with self.assertRaises(FileExistsError):
                export_conversation(self.conversation, tmp, labels=["answer"])

    def test_hcrc_conversations_are_grouped_by_eye_contact_and_familiarity(self):
        self.assertEqual(
            conversation_directory("exports/acknowledge", "q1ec1"),
            Path("exports/acknowledge/conversations/eye_contact/unfamiliar/q1ec1"))
        self.assertEqual(
            conversation_directory("exports/acknowledge", "q1nc3"),
            Path("exports/acknowledge/conversations/no_eye_contact/familiar/q1nc3"))
        self.assertEqual(
            conversation_directory("exports/acknowledge", "q5ec1"),
            Path("exports/acknowledge/conversations/eye_contact/familiar/q5ec1"))
        self.assertEqual(
            conversation_directory("exports/acknowledge", "q8nc8"),
            Path("exports/acknowledge/conversations/no_eye_contact/unfamiliar/q8nc8"))
        placed = conversation_directory("/tmp/out", self.conversation.id)
        self.assertEqual(placed, Path("/tmp/out/conversations") / safe_name(self.conversation.id))

    def test_loader_export_deletes_a_downloaded_mix(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mix = root / "signals" / "conversation.mix.wav"

            def fetch(filename, out_dir, overwrite):
                write_wav(out_dir / filename)

            self.conversation.audio_sources["recording"].path = mix
            with patch("hcrc.download_maptask.download", fetch):
                count = export_conversation_clips(
                    self.conversation, root / "out", labels=["answer"], save_text=False)
            self.assertEqual(count, 1)
            self.assertFalse(mix.exists())
            self.assertFalse(Path(str(mix) + ".part").exists())
            self.assertTrue(any((root / "out").rglob("instance_1.wav")))

            self.conversation.audio_sources["recording"].path = mix
            with patch("hcrc.download_maptask.download", fetch), \
                    patch("dialogue_data.export.export_conversation", side_effect=RuntimeError("boom")):
                with self.assertRaisesRegex(RuntimeError, "boom"):
                    export_conversation_clips(self.conversation, root / "again", labels=["answer"])
            self.assertFalse(mix.exists())

    def test_report_exports_only_listed_utterances_with_audio(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recording = root / "recording.wav"
            write_wav(recording)
            self.conversation.audio_sources["recording"].path = recording
            sample = "synthetic:conversation / arbitrary:target/yes"
            report_path = root / "report.json"
            report_path.write_text(json.dumps({"utterances": [{
                "sample_id": sample, "corpus": "synthetic",
                "conversation_id": self.conversation.id, "utterance_id": "target/yes",
            }, {
                "sample_id": "synthetic:conversation / arbitrary:nope",
                "corpus": "synthetic", "conversation_id": self.conversation.id,
                "utterance_id": "nope",
            }]}))
            with self.assertRaisesRegex(ValueError, "not in"):
                corpus, grouped = load_report(report_path)
                export_conversation(self.conversation, root / "bad",
                                    utterance_ids=grouped[(corpus, self.conversation.id)],
                                    save_audio=True)
            report_path.write_text(json.dumps({"utterances": [{
                "sample_id": sample, "corpus": "synthetic",
                "conversation_id": self.conversation.id, "utterance_id": "target/yes",
            }]}))
            corpus, grouped = load_report(report_path)
            count = export_conversation(
                self.conversation, root / "out",
                utterance_ids=grouped[(corpus, self.conversation.id)],
                save_audio=True, save_text=False)
            self.assertEqual(count, 1)
            manifest, = (root / "out").rglob("manifest.jsonl")
            row = json.loads(manifest.read_text())
            self.assertEqual(row["text"], "yes")
            self.assertEqual(row["audio"], "instance_1/instance_1.wav")
            self.assertEqual(set(row), {"sample_id", "move", "audio", "start", "end", "text", "context_words"})
            self.assertEqual(row["move"], "target/yes")
            self.assertEqual(row["sample_id"], "answer/target%2Fyes/target/0")
            self.assertTrue((manifest.parent / row["audio"]).is_file())
            self.assertFalse((manifest.parent / "prior%3F").exists())
            loaded = load_sample(manifest.parent / "instance_1")
            self.assertEqual(loaded.audio_path, (manifest.parent / row["audio"]).resolve())
            self.assertEqual(loaded.text, "yes")
            self.assertEqual(loaded.context_words, 0)
            self.assertEqual(loaded.context["before"][2]["text"], "are you yes")
            self.assertEqual(loaded.sample_id, "answer/target%2Fyes/target/0")
            self.assertEqual(loaded.context["after"][1]["text"], "yes sure")
            self.assertEqual(loaded.context["after"][1]["speakers"], {"B": "yes", "A": "sure"})
            self.assertEqual((loaded.context["after"][1]["start"], loaded.context["after"][1]["end"]), (1.0, 3.0))
            self.assertTrue((manifest.parent / "instance_1" / "after" / "1.wav").is_file())
            self.assertEqual(len(loaded.context["surrounding"]), 6)

            class ListedAdapter:
                def list_conversations(_self):
                    return [self.conversation.id]

                def load_conversation(_self, cid):
                    if cid != self.conversation.id:
                        raise KeyError(cid)
                    return self.conversation

            cli_out = root / "cli"
            with patch("dialogue_data.__main__.HCRCAdapter", return_value=ListedAdapter()), \
                    redirect_stdout(io.StringIO()):
                main(["--from-report", str(report_path), "--output", str(cli_out)])
            cli_manifest, = cli_out.rglob("manifest.jsonl")
            cli_rows = [json.loads(line) for line in cli_manifest.read_text().splitlines()]
            self.assertEqual([row["text"] for row in cli_rows], ["yes"])
            self.assertEqual(cli_rows[0]["audio"], "instance_1/instance_1.wav")
            self.assertNotIn("schema_version", cli_rows[0])
            self.assertTrue((cli_manifest.parent / cli_rows[0]["audio"]).is_file())
            with self.assertRaisesRegex(ValueError, "does not match"):
                load_report_path = root / "bad-id.json"
                load_report_path.write_text(json.dumps({"utterances": [{
                    "sample_id": "wrong", "corpus": "synthetic",
                    "conversation_id": self.conversation.id, "utterance_id": "target/yes",
                }]}))
                load_report(load_report_path)

    def test_filters_and_label_diversity(self):
        from dialogue_data.models import Conversation, Utterance, Word
        design = load_conversation_index()
        self.assertEqual(design["q1ec1"], {"eye_contact": "yes", "familiar": "no"})
        self.assertEqual(design["q1nc3"], {"eye_contact": "no", "familiar": "yes"})
        self.assertEqual(len(design), 128)

        class Mini:
            def list_conversations(self):
                return ["q1ec1", "q1nc3"]

            def load_conversation(self, cid):
                if cid == "q1ec1":
                    utterances = [
                        Utterance(cid, "f", "a", "acknowledge", 0, 1, "right right",
                                  [Word("w1", "right"), Word("w2", "right")]),
                        Utterance(cid, "f", "b", "align", 1, 2, "right", [Word("w3", "right")]),
                    ]
                else:
                    utterances = [
                        Utterance(cid, "f", "c", "check", 0, 1, "okay", [Word("w4", "okay")]),
                    ]
                return Conversation("hcrc", cid, utterances)

        index = {
            "q1ec1": {"eye_contact": "yes", "familiar": "no"},
            "q1nc3": {"eye_contact": "no", "familiar": "yes"},
        }
        ranked = label_diverse_words(adapter=Mini(), index=index)
        self.assertEqual([(row.word, row.label_count) for row in ranked], [("right", 2), ("okay", 1)])
        self.assertEqual(ranked[0].labels, {"acknowledge": 1, "align": 1})
        eye = label_diverse_words(SampleQuery(eye_contact=True), adapter=Mini(), index=index)
        self.assertEqual([row.word for row in eye], ["right"])
        familiar = label_diverse_words(familiar=Familiarity.YES, adapter=Mini(), index=index)
        self.assertEqual([row.word for row in familiar], ["okay"])
        one_conversation = ambiguous_words(word="right", adapter=Mini(), index=index)
        self.assertIn("acknowledge: 1 conversation", one_conversation)
        self.assertIn("align: 1 conversation", one_conversation)
        self.assertIn("not ambiguous (one conversation)", one_conversation)
        self.assertIn("None.", ambiguous_words(adapter=Mini(), index=index))

        class Two:
            def list_conversations(self):
                return ["q1ec1", "q1nc3"]

            def load_conversation(self, cid):
                label = "acknowledge" if cid == "q1ec1" else "reply_w"
                return Conversation("hcrc", cid, [
                    Utterance(cid, "f", f"{cid}.m", label, 0, 1, "right", [Word(f"{cid}.w", "right")]),
                ])

        listed = ambiguous_words(adapter=Two(), index=index)
        self.assertIn("right: 2 labels, 2 conversations", listed)
        detail = ambiguous_words(word="right", adapter=Two(), index=index)
        self.assertIn("acknowledge: 1 conversation", detail)
        self.assertIn("reply_w: 1 conversation", detail)
        self.assertNotIn("not ambiguous", detail)
        move = ambiguous_words(move_id="a", adapter=Mini(), index=index)
        self.assertIn("a: right right", move)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recording = root / "recording.wav"
            write_wav(recording)
            self.conversation.audio_sources["recording"].path = recording
            export_conversation(self.conversation, root / "out", labels=["answer"], save_audio=True, save_text=False)
            exported_index = {self.conversation.id: {"eye_contact": "yes", "familiar": "no"}}
            matched = load_samples(
                SampleQuery(eye_contact=True, familiar="unfamiliar", word="yes"),
                export_root=root / "out", index=exported_index)
            self.assertEqual([sample.text for sample in matched], ["yes"])
            self.assertEqual(len(matched[0].context["before"]), 6)
            self.assertEqual(load_samples(eye_contact=False, export_root=root / "out",
                                          index=exported_index), [])

    def test_hcrc_source_audio_requires_signals_dir(self):
        from os import environ
        from unittest.mock import patch
        example, = select_examples(self.conversation, ["answer"])
        self.conversation.audio_sources["recording"].path = Path("/tmp/q1ec1.mix.wav")
        with patch.dict(environ, {}, clear=False):
            environ.pop("HCRC_SIGNALS_DIR", None)
            with self.assertRaisesRegex(ValueError, "HCRC_SIGNALS_DIR is not set"):
                source_audio_reference(Path("/tmp/q1ec1.mix.wav"))
            with self.assertRaisesRegex(ValueError, "HCRC_SIGNALS_DIR is not set"):
                resolve_source_audio("$HCRC_SIGNALS_DIR/q1ec1.mix.wav")
        with patch.dict(environ, {"HCRC_SIGNALS_DIR": "/data/signals"}):
            row = example_record(self.conversation, example)
            self.assertEqual(source_audio_reference(Path("/tmp/q1ec1.mix.wav")), "$HCRC_SIGNALS_DIR/q1ec1.mix.wav")
            self.assertEqual(resolve_source_audio("$HCRC_SIGNALS_DIR/q1ec1.mix.wav"), Path("/data/signals/q1ec1.mix.wav"))
            self.assertNotIn("source_audio", row)

    def test_audio_export_tracks_actual_bounds_and_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "arbitrary.wav"
            write_wav(path)
            self.conversation.audio_sources["recording"].path = path
            example, = select_examples(self.conversation, ["answer"], before=1)
            row = write_example(self.conversation, example, Path(tmp) / "context", save_audio=True,
                                padding=1, mono=True, rate=20)
            self.assertEqual((row["start"], row["end"]), (0, 4))
            self.assertEqual(set(row), {"sample_id", "move", "audio", "start", "end", "text", "context_words"})
            self.assertEqual(row["move"], "target/yes")
            import wave
            with wave.open(str(Path(tmp) / "context.wav"), "rb") as audio:
                self.assertEqual(audio.getnchannels(), 1)
                self.assertEqual(audio.getframerate(), 20)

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
