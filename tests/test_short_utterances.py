import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from dialogue_data.models import Conversation, Utterance, Word
from dialogue_data.short_utterances import assign_splits, summarize_short
from scripts.select_short import main


def utterance(cid, uid, label, text, words="auto", start=0.0, end=1.0, speaker="A"):
    if words == "auto":
        words = [Word(f"{uid}.w", text, start, end)]
    return Utterance(cid, speaker, uid, label, start, end, text, words)


class ShortAdapter:
    def __init__(self):
        self.rows = {
            "first": [
                utterance("first", "y1", "acknowledge", "Yeah!"),
                utterance("first", "y3", "acknowledge", "YEAH."),
                utterance("first", "or1", "reply_y", "oh, right"),
                utterance("first", "ry", "other", "rightly"),
                utterance("first", "long", "instruct", "one two three four"),
                utterance("first", "empty", "acknowledge", "..."),
                utterance("first", "abc", "align", "a b c"),
                utterance("first", "aw", "explain", "all right please ignore",
                          [Word("aw.w", "all right", 0, 1)]),
                utterance("first", "ok1", "align", "okay"),
                utterance("first", "unc", "uncodable", "mm-hmm"),
            ],
            "second": [
                utterance("second", "y2", "reply_y", "yeah", words=[], start=None, end=None, speaker="B"),
                utterance("second", "pref", "check", "IGNORE this transcript",
                          [Word("pref.w", "Yeah!")], start=None, end=None, speaker="B"),
                utterance("second", "ok2", "reply_n", "okay", speaker="B"),
                utterance("second", "ry2", "uncodable", "Rightly!", speaker="B"),
            ],
            "long-only": [
                utterance("long-only", "l1", "instruct", "this utterance is much longer than three"),
            ],
            "excluded-only": [
                utterance("excluded-only", "hmm", "uncodable", "hmm"),
            ],
        }
        for index in range(10):
            cid = f"c{index:02d}"
            self.rows[cid] = [utterance(cid, f"{cid}.u", "reply_y", "yes")]

    def list_conversations(self):
        return list(self.rows)

    def load_conversation(self, cid):
        return Conversation(
            "example", cid, self.rows[cid], label_set="native",
            label_descriptions={"acknowledge": "Heard", "reply_y": "Yes"},
        )


class ShortUtteranceTests(unittest.TestCase):
    def setUp(self):
        self.adapter = ShortAdapter()
        self.core = ["first", "second", "long-only"]

    def report(self, conversations=None, label="acknowledge", **kwargs):
        kwargs.setdefault("min_conversations", 1)
        return summarize_short(
            self.adapter, self.core if conversations is None else conversations, label=label, **kwargs)

    def test_label_filter_keeps_only_the_exact_tag(self):
        report = self.report(label="reply_n")
        self.assertEqual([row["utterance_id"] for row in report["utterances"]], ["ok2"])
        self.assertEqual(report["scope"]["label"], "reply_n")
        self.assertEqual(report["definition"]["label"], "reply_n")
        self.assertTrue(all(row["native_label"] == "reply_n" for row in report["utterances"]))
        self.assertTrue(all(item["label"] == "reply_n"
                            for form in report["forms"] for item in form["labels"]))
        empty = self.report(label="Acknowledge")
        self.assertEqual(empty["utterances"], [])
        self.assertEqual(empty["scope"]["label"], "Acknowledge")

    def test_short_boundary_and_whole_utterance_forms(self):
        report = self.report(label="acknowledge")
        self.assertEqual([row["utterance_id"] for row in report["utterances"]], ["y1", "y3"])
        yeah = report["forms"][0]
        self.assertEqual(yeah["form"], "yeah")
        self.assertEqual(yeah["token_count"], 1)
        self.assertEqual(yeah["utterance_count"], 2)
        self.assertEqual(yeah["conversation_ids"], ["first"])
        self.assertEqual(
            [(item["utterance_id"], item["sample_id"]) for item in yeah["occurrences"]],
            [("y1", "example:first:y1"), ("y3", "example:first:y3")],
        )
        self.assertEqual([item["label"] for item in yeah["labels"]], ["acknowledge"])
        self.assertEqual(yeah["labels"][0]["description"], "Heard")
        self.assertFalse(yeah["multi_label"])
        self.assertEqual(report["multi_label_form_count"], 0)
        self.assertNotIn("long-only", self.split_ids(report))
        self.assertNotIn("second", self.split_ids(report))

    def test_transcript_fallback_preserves_text_and_does_not_invent_times(self):
        reply = self.report(["second"], label="reply_y")
        y2 = reply["utterances"][0]
        self.assertEqual(y2["utterance_id"], "y2")
        self.assertEqual(y2["token_source"], "transcript")
        self.assertEqual(y2["form"], "yeah")
        self.assertIsNone(y2["start"])
        self.assertIsNone(y2["end"])
        check = self.report(["second"], label="check")
        pref = check["utterances"][0]
        self.assertEqual(pref["token_source"], "annotated_words")
        self.assertEqual(pref["form"], "yeah")
        self.assertEqual(pref["text"], "IGNORE this transcript")
        self.assertIsNone(pref["start"])
        self.assertIsNone(pref["end"])

    def test_exclusion_removes_the_selected_label(self):
        kept = self.report(["first", "second", "excluded-only"], label="uncodable")
        self.assertEqual([row["utterance_id"] for row in kept["utterances"]], ["unc", "ry2", "hmm"])
        report = self.report(["first", "second", "excluded-only"], label="uncodable",
                             exclude_labels=["uncodable"])
        self.assertEqual(report["utterances"], [])
        self.assertNotIn("excluded-only", self.split_ids(report))

    def test_examples_follow_scan_order_and_json_has_no_nan(self):
        report = self.report(label="acknowledge", examples_per_label=1)
        acknowledge = report["forms"][0]["labels"][0]
        self.assertEqual([example["utterance_id"] for example in acknowledge["examples"]], ["y1"])
        self.assertEqual(acknowledge["utterance_count"], 2)
        empty = self.report(label="acknowledge", examples_per_label=0)
        self.assertEqual(empty["forms"][0]["labels"][0]["examples"], [])
        json.dumps(report, allow_nan=False)

    def test_splits_cover_conversations_for_repeated_forms(self):
        report = summarize_short(self.adapter, label="reply_y")
        split_ids = self.split_ids(report)
        utterance_ids = {row["conversation_id"] for row in report["utterances"]}
        self.assertEqual(split_ids, utterance_ids)
        self.assertEqual({row["form"] for row in report["utterances"]}, {"yes"})
        yes = next(form for form in report["forms"] if form["form"] == "yes")
        self.assertEqual(
            [item["utterance_id"] for item in yes["occurrences"]],
            [row["utterance_id"] for row in report["utterances"]],
        )
        self.assertTrue(all(item["sample_id"] == row["sample_id"]
                            for item, row in zip(yes["occurrences"], report["utterances"])))
        self.assertNotIn("first", split_ids)
        self.assertNotIn("second", split_ids)
        self.assertNotIn("long-only", split_ids)
        self.assertNotIn("excluded-only", split_ids)
        self.assertIn("c00", split_ids)
        self.assertEqual(report["definition"]["min_conversations"], 10)
        groups = [set(report["splits"][name]) for name in ("train", "validation", "test")]
        self.assertEqual(len(set.union(*groups)), sum(len(group) for group in groups))
        again = summarize_short(self.adapter, label="reply_y")
        self.assertEqual(report["splits"], again["splits"])
        self.assertEqual(report["splits"]["seed"], 576)
        self.assertEqual(report["splits"]["ratios"], {"train": 0.8, "validation": 0.1, "test": 0.1})
        self.assertEqual(report["splits"]["population"],
                         "conversations with a short form in at least 10 conversations")

    def test_assign_splits_is_deterministic_and_exhaustive(self):
        ids = [f"c{index:02d}" for index in range(10)]
        splits = assign_splits(ids)
        self.assertEqual([len(splits[name]) for name in ("train", "validation", "test")], [8, 1, 1])
        self.assertEqual(sorted(sum((splits[name] for name in splits), [])), ids)
        self.assertEqual(assign_splits(list(reversed(ids))), splits)
        self.assertTrue(all(group == sorted(group) for group in splits.values()))
        self.assertEqual(assign_splits(["b", "a", "a"]), assign_splits(["a", "b"]))
        self.assertNotEqual(assign_splits(ids, seed=576), assign_splits(ids, seed=1))
        report = self.report(ids, label="reply_y")
        self.assertEqual({name: report["splits"][name] for name in splits}, splits)

    def test_largest_remainder_prefers_earlier_splits(self):
        self.assertEqual(assign_splits(["only"]), {"train": ["only"], "validation": [], "test": []})
        four = assign_splits(["a", "b", "c", "d"], seed=576)
        self.assertEqual([len(four[name]) for name in ("train", "validation", "test")], [3, 1, 0])
        self.assertEqual(len(set.union(*(set(group) for group in four.values()))), 4)

    def test_invalid_inputs_and_mixed_label_sets(self):
        with self.assertRaises(TypeError):
            summarize_short(self.adapter, ["first"])
        with self.assertRaisesRegex(ValueError, "unknown conversation"):
            summarize_short(self.adapter, ["missing"], label="acknowledge")
        for kwargs in ({"max_tokens": 0}, {"max_tokens": True}, {"examples_per_label": -1},
                       {"min_conversations": 0}, {"min_conversations": True}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                summarize_short(self.adapter, ["first"], label="acknowledge", **kwargs)
        with self.assertRaisesRegex(ValueError, "ratios"):
            assign_splits(["a"], ratios=(0.5, 0.5))
        with self.assertRaisesRegex(ValueError, "seed"):
            assign_splits(["a"], seed=True)

        class MixedAdapter(ShortAdapter):
            def list_conversations(self):
                return ["first", "second"]

            def load_conversation(self, cid):
                conversation = super().load_conversation(cid)
                if cid == "second":
                    conversation.label_set = "swda"
                return conversation

        with self.assertRaisesRegex(ValueError, "native label sets"):
            summarize_short(MixedAdapter(), ["first", "second"], label="acknowledge")

    def test_cli_requires_label_and_passes_it_through(self):
        with self.assertRaises(SystemExit):
            main([])
        fake = {
            "definition": {"max_tokens": 3},
            "scope": {"conversations_scanned": 1, "utterances_scanned": 1, "label": "Acknowledge"},
            "utterance_count": 0, "conversation_count": 0, "form_count": 0,
            "multi_label_form_count": 0, "forms": [], "utterances": [],
            "splits": {"seed": 576, "population": "conversations with a short form in at least 10 conversations",
                       "train": [], "validation": [], "test": []},
        }
        with tempfile.TemporaryDirectory() as tmp, \
                patch("scripts.select_short.HCRCAdapter", return_value=self.adapter), \
                patch("scripts.select_short.summarize_short", return_value=fake) as summarize:
            path = Path(tmp) / "short.json"
            stdout, stderr = io.StringIO(), io.StringIO()
            with redirect_stdout(stdout), redirect_stderr(stderr):
                main(["--label", "Acknowledge", "-c", "first", "--json", "--output", str(path)])
            self.assertEqual(summarize.call_args.kwargs["label"], "Acknowledge")
            self.assertEqual(summarize.call_args.kwargs["min_conversations"], 10)
            self.assertEqual(json.loads(stdout.getvalue())["scope"]["label"], "Acknowledge")
            self.assertEqual(json.loads(path.read_text())["scope"]["label"], "Acknowledge")
            self.assertIn("Saved JSON", stderr.getvalue())

    def split_ids(self, report):
        return {cid for name in ("train", "validation", "test") for cid in report["splits"][name]}


if __name__ == "__main__":
    unittest.main()
