import json
import re
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from baselines.data import (ManifestError, instance_directories, load_examples,
                            split_records)
from baselines.fixtures import build_fixture
from tests.baseline_helpers import (NATIVE_LABELS, export_synthetic, record_directories,
                                    rewrite_record, synthetic_examples)

CONVERSATION = "conversation / arbitrary"


class LoadExamplesTests(unittest.TestCase):
    def test_exported_instances_load_with_shared_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            examples, info = synthetic_examples(tmp)
            self.assertEqual(set(examples), {"prior?", "target/yes", "later!"})
            target = examples["target/yes"]
            self.assertEqual(target.sample_id, "answer/target%2Fyes/target/0")
            self.assertEqual(target.sample_id_source, "export_sample_id")
            self.assertEqual(target.true_label, "answer")
            self.assertEqual(target.move_key, f"synthetic:{CONVERSATION}:target/yes")
            self.assertEqual((target.target_speaker, target.target_text), ("B", "yes"))
            self.assertEqual((target.target_start, target.target_end), (1.0, 2.0))
            self.assertEqual((target.audio.clip_start, target.audio.clip_end), (1.0, 2.0))
            self.assertTrue(target.audio.clip_path.is_file())
            self.assertEqual(target.audio.clip_scope, "target")
            self.assertEqual(info["example_count"], 3)
            self.assertEqual(info["record_formats"], ["instance_v1"])
            self.assertEqual(info["context_verified_against_export"], 3)
            self.assertTrue(info["benchmark_ids"])

    def test_context_is_preceding_words_grouped_by_speaker(self):
        with tempfile.TemporaryDirectory() as tmp:
            examples, _ = synthetic_examples(tmp)
            # Stream order by word time: are, you, yes, sure, okay.
            self.assertEqual([(c.speaker, c.text, c.position) for c in examples["target/yes"].context],
                             [("A", "are you", "before")])
            self.assertEqual([(c.speaker, c.text) for c in examples["later!"].context],
                             [("A", "are you"), ("B", "yes"), ("A", "sure")])
            # Words interleaved with or following the target are never context.
            self.assertEqual(examples["prior?"].context, ())
            self.assertNotIn("sure", " ".join(c.text for c in examples["target/yes"].context))
            self.assertNotIn("okay", " ".join(c.text for c in examples["later!"].context))

    def test_context_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            one, _ = synthetic_examples(tmp, context_words=1)
            self.assertEqual([c.text for c in one["target/yes"].context], ["you"])
            self.assertEqual(one["target/yes"].provenance["selection"]["before"], 1)
        with tempfile.TemporaryDirectory() as tmp:
            none, info = synthetic_examples(tmp, context_words=0)
            self.assertEqual(none["later!"].context, ())
            self.assertEqual(info["context_verified_against_export"], 0)
        with tempfile.TemporaryDirectory() as tmp:
            directories, conversations, _ = export_synthetic(tmp)
            for bad in (-1, True, 2.0):
                with self.assertRaisesRegex(ManifestError, "context_words"):
                    load_examples(directories, context_words=bad, conversations=conversations)

    def test_true_label_is_only_in_the_row_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            examples, info = synthetic_examples(tmp)
            for example in examples.values():
                # The clip id and the folder carry the tag. Both row fields hold it on purpose.
                self.assertTrue(set(example.audio.clip_path.parts) & set(NATIVE_LABELS))
                self.assertEqual(example.sample_id.split("/", 1)[0], example.true_label)
                fields = asdict(example)
                fields["audio"]["clip_path"] = None
                del fields["sample_id"], fields["true_label"]
                # Everything a prompt or backend can read is free of it, the routing key included.
                text = json.dumps(fields, default=str) + json.dumps(info) + example.move_key
                for label in NATIVE_LABELS:
                    self.assertIsNone(re.search(rf"\b{label}\b", text), (label, text))

    def test_rebuilt_context_must_match_exported_window(self):
        with tempfile.TemporaryDirectory() as tmp:
            directories, conversations, _ = export_synthetic(tmp)
            target = record_directories(directories)["later!"]
            windows = target / "before" / f"{target.name}.json"
            rows = json.loads(windows.read_text())
            rows[-1]["text"] = "tampered " + rows[-1]["text"]
            windows.write_text(json.dumps(rows))
            with self.assertRaisesRegex(ManifestError, "differs from the exported window"):
                load_examples(directories, conversations=conversations)
            windows.unlink()
            _, info = load_examples(directories, conversations=conversations)
            self.assertEqual(info["context_without_exported_window"], 1)
            self.assertEqual(info["context_verified_against_export"], 2)

    def test_malformed_records_are_rejected(self):
        cases = [
            (lambda r: r.update(text="other words"), "differs from the annotation"),
            (lambda r: r.update(move="not-a-move"), "not in its conversation"),
            (lambda r: r.pop("move"), "no 'move'"),
            (lambda r: r.update(context_words=2), "context window"),
            (lambda r: r.update(audio="../escape.wav"), "relative filename"),
        ]
        for change, message in cases:
            with self.subTest(message=message), tempfile.TemporaryDirectory() as tmp:
                directories, conversations, _ = export_synthetic(tmp)
                rewrite_record(record_directories(directories)["target/yes"], change)
                with self.assertRaisesRegex(ManifestError, message):
                    load_examples(directories, conversations=conversations)

    def test_missing_record_unknown_conversation_and_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp:
            directories, conversations, _ = export_synthetic(tmp)
            with self.assertRaisesRegex(ManifestError, "duplicate target"):
                load_examples(directories + directories[:1], conversations=conversations)

            def unknown(conversation_id):
                raise KeyError(conversation_id)
            with self.assertRaisesRegex(ManifestError, "annotations are unavailable"):
                load_examples(directories, conversations=unknown)
            (directories[0] / f"{directories[0].name}.json").unlink()
            with self.assertRaisesRegex(ManifestError, "record is missing"):
                load_examples(directories, conversations=conversations)
            with self.assertRaisesRegex(ManifestError, "no examples"):
                load_examples([], conversations=conversations)

    def test_error_messages_do_not_reveal_label_bearing_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            directories, conversations, _ = export_synthetic(tmp, root="TRUE_LABEL_SENTINEL")
            rewrite_record(record_directories(directories)["target/yes"], lambda r: r.update(text="x"))
            with self.assertRaises(ManifestError) as caught:
                load_examples(directories, conversations=conversations)
            message = str(caught.exception)
            self.assertNotIn("TRUE_LABEL_SENTINEL", message)
            for label in NATIVE_LABELS:
                self.assertIsNone(re.search(rf"\b{label}\b", message))

    def test_local_source_recording_is_offered_only_when_present(self):
        with tempfile.TemporaryDirectory() as tmp:
            examples, _ = synthetic_examples(tmp)
            self.assertEqual(examples["target/yes"].audio.source_path, Path(tmp) / "recording.wav")
        with tempfile.TemporaryDirectory() as tmp:
            examples, _ = synthetic_examples(tmp, keep_source=False)
            self.assertIsNone(examples["target/yes"].audio.source_path)


class DirectoryListingTests(unittest.TestCase):
    def test_instance_directories(self):
        with tempfile.TemporaryDirectory() as tmp:
            directories, _, _ = export_synthetic(tmp)
            self.assertEqual(instance_directories(Path(tmp) / "exports"), directories)
            with self.assertRaisesRegex(ManifestError, "no exported instances"):
                instance_directories(directories[0] / "before")
            with self.assertRaisesRegex(ManifestError, "does not exist"):
                instance_directories(Path(tmp) / "absent")

    def test_split_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            directories, conversations, _ = export_synthetic(tmp)
            splits = Path(tmp) / "splits"
            splits.mkdir()

            def row(directory):
                record = json.loads((directory / f"{directory.name}.json").read_text())
                return {"word": record["text"], "sample_id": record["sample_id"], "move": record["move"],
                        "true_label": record["sample_id"].split("/", 1)[0],
                        "directory": directory.relative_to(tmp).as_posix()}

            rows = [row(d) for d in directories]
            for filename, chosen in (("train.json", rows[:1]), ("eval.json", rows[1:2]),
                                     ("test.json", rows[2:])):
                (splits / filename).write_text(json.dumps(chosen))

            def folders(split):
                return [r["directory"] for r in split_records(split, splits, repo_root=tmp)]

            self.assertEqual(folders("train"), directories[:1])
            self.assertEqual(folders("eval"), directories[1:2])
            self.assertEqual(folders("validation"), directories[1:2])
            examples, _ = load_examples(split_records("test", splits, repo_root=tmp),
                                        conversations=conversations)
            self.assertEqual([(e.sample_id, e.true_label) for e in examples],
                             [(rows[2]["sample_id"], rows[2]["true_label"])])
            # A split row that names a different clip than its folder holds is refused.
            (splits / "test.json").write_text(json.dumps([{**rows[2], "sample_id": rows[0]["sample_id"]}]))
            with self.assertRaisesRegex(ManifestError, "split row sample_id differs"):
                load_examples(split_records("test", splits, repo_root=tmp), conversations=conversations)
            with self.assertRaisesRegex(ManifestError, "unknown split"):
                split_records("dev", splits, repo_root=tmp)
            (splits / "test.json").write_text("[]")
            with self.assertRaisesRegex(ManifestError, "is empty"):
                split_records("test", splits, repo_root=tmp)
            (splits / "eval.json").unlink()
            with self.assertRaisesRegex(ManifestError, "split files are missing"):
                split_records("train", splits, repo_root=tmp)

    def test_record_without_a_shared_id_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            directories, conversations, _ = export_synthetic(tmp)
            rewrite_record(directories[0], lambda r: r.update(sample_id="synthetic:conv:move"))
            with self.assertRaisesRegex(ManifestError, "tag/move/target/0"):
                load_examples(directories, conversations=conversations)


class FixtureTests(unittest.TestCase):
    def test_fixture_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_fixture(Path(tmp) / "fx")
            examples, info = load_examples(fixture["directories"], conversations=fixture["conversations"])
            self.assertEqual(len(examples), fixture["sample_count"])
            self.assertEqual(sorted(e.move_key for e in examples),
                             [f"synthetic:fixture-conv:u{n}" for n in (2, 4, 5, 7, 8)])
            self.assertEqual(sorted(e.sample_id for e in examples),
                             ["acknowledge/u2/target/0", "acknowledge/u7/target/0", "agree/u5/target/0",
                              "agree/u8/target/0", "query/u4/target/0"])
            self.assertTrue(all(e.audio.source_path is None for e in examples))
            missing = [e for e in examples if not e.audio.clip_path.is_file()]
            self.assertEqual([e.target_id for e in missing], ["u7"])
            self.assertEqual(info["context_verified_against_export"], 5)
            by_id = {e.target_id: e for e in examples}
            self.assertEqual([(c.speaker, c.text) for c in by_id["u4"].context],
                             [("A", "left"), ("B", "okay"), ("A", "then go down past the well")])


if __name__ == "__main__":
    unittest.main()
