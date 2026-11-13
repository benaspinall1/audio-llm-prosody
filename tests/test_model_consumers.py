import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

from dialogue_data.export import example_record
from dialogue_data.selection import word_example
from scripts.test_audio import build_prompt, evaluate_clip, load_metadata, target_instruction
from tests.helpers import conversation, write_wav


class AudioEvaluationTests(unittest.TestCase):
    def test_generic_prompt_uses_metadata_and_does_not_disclose_gold(self):
        metadata = {
            "corpus_description": "An informal conversation.",
            "speakers": {"A": None, "B": None},
            "target_start": 1.0,
            "target_end": 2.0,
            "audio_extraction": {"start": 0.5},
            "target": {"text": "GOLD_TRANSCRIPT_SECRET", "words": []},
            "anchor_word_ids": [],
            "text": "yes",
        }
        prompt = build_prompt(metadata)
        self.assertIn("An informal conversation", prompt)
        self.assertIn('"A", "B"', prompt)
        self.assertIn("0.500–1.500", prompt)
        self.assertNotIn("HCRC", prompt)
        self.assertNotIn("giver", prompt)
        self.assertNotIn("GOLD_", prompt)
        self.assertNotIn("correct_label", prompt)

    def test_sidecar_and_injected_audio_client(self):
        conv = conversation()
        metadata = example_record(conv, word_example(conv, "target/yes", 0))
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "unrelated-filename.wav"
            write_wav(clip)
            clip.with_suffix(".json").write_text(json.dumps(metadata))
            loaded = load_metadata(clip)
            self.assertEqual(loaded["text"], "yes")
            client = MagicMock()
            client.chat.completions.create.return_value.choices = [
                SimpleNamespace(message=SimpleNamespace(content='{"label":"answer"}'))]
            result = evaluate_clip(clip, loaded, client, "fake-model")
            self.assertEqual(result, '{"label":"answer"}')
            request = client.chat.completions.create.call_args.kwargs
            self.assertEqual(request["model"], "fake-model")
            self.assertEqual(request["messages"][0]["content"][1]["input_audio"]["format"], "wav")

    def test_legacy_transcript_pair(self):
        with tempfile.TemporaryDirectory() as tmp:
            clip = Path(tmp) / "old.w0.b2.a0.wav"
            clip.with_suffix(".txt").write_text(">> [ 1.0- 2.0] giver (instruct): *go*\n")
            metadata = load_metadata(clip)
            self.assertEqual(metadata["target_word"], "go")
            self.assertEqual(metadata["label"], "instruct")
            self.assertIn("word number 3", target_instruction(metadata))

    def test_explicit_metadata_is_never_silently_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            sidecar = Path(tmp) / "example.json"
            sidecar.write_text('{"id": "stale"}')
            with self.assertRaises(ValueError):
                load_metadata(Path(tmp) / "clip.wav", sidecar)


@unittest.skipUnless(importlib.util.find_spec("typesafe_sdk") and importlib.util.find_spec("dotenv"),
                     "optional TypeSafe SDK and dotenv required")
class ContextSelectionTests(unittest.TestCase):
    def test_generic_context_selection_with_fake_jev(self):
        from scripts.context_select import save_selection, select_window
        conv = conversation()
        captured = {}

        def respond(**request):
            captured.update(request)
            windows = request["state"]["windows"]
            answers = {"best_window": SimpleNamespace(
                probabilities={wid: 1.0 if wid == "B00" else 0.0 for wid in windows}, choice="B00")}
            answers.update({f"enough_{wid}": SimpleNamespace(noul=0.8) for wid in windows})
            return SimpleNamespace(answers=answers, model="fake-jev",
                                   usage=SimpleNamespace(input_tokens=1, output_tokens=1))

        result = select_window(conv, "target/yes", 0, max_len=2,
                               client=SimpleNamespace(system_one=respond),
                               label_descriptions={"answer": "Answers a question"})
        self.assertEqual(captured["state"]["setting"], "An informal conversation.")
        self.assertEqual(captured["state"]["target"]["speaker"], "B")
        self.assertEqual(captured["state"]["target"]["correct_label"], "answer")
        self.assertTrue(result.provenance["uses_gold_label"])
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "selected"
            record = save_selection(conv, result, base)
            self.assertEqual(record["text"], "yes")
            self.assertNotIn("schema_version", record)
            self.assertEqual(record["best"]["id"], "B00")
            self.assertEqual(record["label_descriptions"], {"answer": "Answers a question"})
            self.assertEqual(record["context_selection"]["provenance"]["strategy"], "jev-text-gold-label")
            self.assertEqual(load_metadata(base.with_suffix(".wav"))["text"], "yes")


if __name__ == "__main__":
    unittest.main()
