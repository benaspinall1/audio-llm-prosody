import importlib.util
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from unittest.mock import patch

from scripts.analyze_word import main, plot_report
from dialogue_data.labels import LabelMapping
from dialogue_data.models import Conversation, Utterance, Word
from dialogue_data.word_stats import analyze_word


class WordAdapter:
    def list_conversations(self):
        return ["first", "second", "empty"]

    def load_conversation(self, cid):
        rows = {
            "first": [
                Utterance(cid, "A", "1", "answer", 0, 1, "Right, RIGHT!", [
                    Word("1a", "Right,", 0, 0.5), Word("1b", "RIGHT!", 0.5, 1)]),
                Utterance(cid, "B", "2", "ack", 1, 2, "right", [Word("2a", "right", 1, 2)]),
                Utterance(cid, "A", "3", "other", 2, 3, "bright rightly", [
                    Word("3a", "bright", 2, 2.5), Word("3b", "rightly", 2.5, 3)]),
            ],
            "second": [
                Utterance(cid, "speaker", "4", "answer", None, None, "right right"),
                Utterance(cid, "speaker", "5", "uncodable", None, None, "right"),
                Utterance(cid, "speaker", "6", "other", None, None, "don't uh-huh ＲＩＧＨＴ"),
            ],
            "empty": [Utterance(cid, "speaker", "7", "other", None, None, "nothing here")],
        }
        return Conversation("example", cid, rows[cid], label_set="native",
                            label_descriptions={"answer": "An answer", "ack": "An acknowledgment"})


class WordStatsTests(unittest.TestCase):
    def setUp(self):
        self.adapter = WordAdapter()

    def test_counts_repetitions_and_distinct_conversations(self):
        report = analyze_word(self.adapter, "RIGHT!")
        self.assertEqual(report["occurrence_count"], 7)
        self.assertEqual(report["utterance_count"], 5)
        self.assertEqual(report["conversation_count"], 2)
        self.assertEqual(report["label_count"], 4)
        self.assertTrue(report["multi_label_candidate"])
        rows = {row["label"]: row for row in report["labels"]}
        self.assertEqual(rows["answer"]["occurrence_count"], 4)
        self.assertEqual(rows["answer"]["utterance_count"], 2)
        self.assertEqual(rows["answer"]["conversation_ids"], ["first", "second"])
        self.assertEqual(report["conversations"][0]["labels"], {"ack": 1, "answer": 2})
        self.assertEqual(report["conversations"][0]["utterance_count"], 2)
        self.assertAlmostEqual(sum(row["occurrence_fraction"] for row in report["labels"]), 1)

    def test_scope_is_deduplicated_and_unknown_ids_rejected(self):
        report = analyze_word(self.adapter, "right", ["first", "first"])
        self.assertEqual(report["scope"]["conversations_scanned"], 1)
        self.assertEqual(report["occurrence_count"], 3)
        with self.assertRaisesRegex(ValueError, "unknown conversation"):
            analyze_word(self.adapter, "right", ["missing"])

    def test_matching_handles_case_and_keeps_whole_words(self):
        report = analyze_word(self.adapter, "Right", case_sensitive=True)
        self.assertEqual(report["occurrence_count"], 1)
        self.assertEqual(analyze_word(self.adapter, "rightly")["occurrence_count"], 1)
        self.assertEqual(analyze_word(self.adapter, "don’t")["occurrence_count"], 1)
        self.assertEqual(analyze_word(self.adapter, "don't")["occurrence_count"], 1)
        self.assertEqual(analyze_word(self.adapter, "don")["occurrence_count"], 0)
        self.assertEqual(analyze_word(self.adapter, "uh-huh")["occurrence_count"], 1)

    def test_missing_word_has_zero_counts_and_no_nan(self):
        report = analyze_word(self.adapter, "absent")
        for key in ("occurrence_count", "utterance_count", "conversation_count", "label_count"):
            self.assertEqual(report[key], 0)
        self.assertFalse(report["multi_label_candidate"])
        self.assertEqual(report["labels"], [])
        json.dumps(report, allow_nan=False)

    def test_multiword_annotations_are_tokenized_without_double_counting_transcript(self):
        conversation = self.adapter.load_conversation("first")
        conversation.utterances[0].words = [Word("1a", "all right", 0, 1)]
        with patch.object(self.adapter, "load_conversation", return_value=conversation):
            report = analyze_word(self.adapter, "right", ["first"])
        self.assertEqual(report["occurrence_count"], 2)
        answer = next(row for row in report["labels"] if row["label"] == "answer")
        self.assertEqual(answer["occurrence_count"], 1)
        self.assertEqual(answer["examples"][0]["matches"][0]["text"], "all right")

    def test_examples_preserve_evidence_without_invented_word_alignment(self):
        report = analyze_word(self.adapter, "right", examples_per_label=1)
        self.assertTrue(all(len(row["examples"]) == 1 for row in report["labels"]))
        report = analyze_word(self.adapter, "right", ["second"])
        example = next(row for row in report["labels"] if row["label"] == "answer")["examples"][0]
        self.assertEqual(example["token_source"], "transcript")
        self.assertIsNone(example["matches"][0]["word_id"])
        self.assertIsNone(example["matches"][0]["start"])
        report = analyze_word(self.adapter, "right", examples_per_label=0)
        self.assertTrue(all(row["examples"] == [] for row in report["labels"]))

    def test_exclusions_and_mapping_merge_counts(self):
        report = analyze_word(self.adapter, "right", exclude_labels=["uncodable"])
        self.assertEqual(report["occurrence_count"], 6)
        self.assertEqual(report["label_count"], 3)
        mapping = LabelMapping("review", "1", {"answer": "response", "ack": "response"}, unknown="exclude")
        report = analyze_word(self.adapter, "right", label_space="mapped", mapping=mapping)
        self.assertEqual(report["label_count"], 1)
        self.assertEqual(report["occurrence_count"], 5)
        self.assertEqual(report["labels"][0]["conversation_count"], 2)
        self.assertEqual(report["scope"]["label_mapping"]["name"], "review")
        self.assertFalse(report["multi_label_candidate"])

    def test_invalid_queries_and_options(self):
        for word in ("", "!!!", "two words"):
            with self.subTest(word=word), self.assertRaises(ValueError):
                analyze_word(self.adapter, word)
        with self.assertRaises(ValueError):
            analyze_word(self.adapter, "right", examples_per_label=-1)
        with self.assertRaises(ValueError):
            analyze_word(self.adapter, "right", label_space="mapped")

    def test_json_cli_and_output_file(self):
        with tempfile.TemporaryDirectory() as tmp, patch("scripts.analyze_word.HCRCAdapter", return_value=self.adapter):
            path = Path(tmp) / "word.json"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                main(["right", "--json", "-c", "fi*", "--output", str(path)])
            result = json.loads(stdout.getvalue())
            self.assertEqual(result, json.loads(path.read_text()))
            self.assertEqual(result["occurrence_count"], 3)
            self.assertIn("Saved JSON", stderr.getvalue())

    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "optional matplotlib required")
    def test_plot_has_labels_and_handles_no_matches(self):
        with tempfile.TemporaryDirectory() as tmp:
            for word in ("right", "absent"):
                path = Path(tmp) / f"{word}.svg"
                plot_report(analyze_word(self.adapter, word), path)
                content = path.read_text()
                self.assertIn("<svg", content)
                self.assertIn(word, content)
                if word == "right":
                    self.assertIn("answer", content)
                else:
                    self.assertIn("No matching occurrences", content)


if __name__ == "__main__":
    unittest.main()
