import json
import tempfile
import unittest
from pathlib import Path

from baselines.rows import condition_of, move_of, read_rows
from dialogue_data.labels import load_label_index

RESULTS = Path(__file__).resolve().parents[1] / "results" / "initial_zero_shot"
INDEX = load_label_index()


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


class RowFormatTests(unittest.TestCase):
    def test_move_id_from_both_formats(self):
        self.assertEqual(move_of("hcrc:q1ec1:q1ec1.f.move.11"), "q1ec1.f.move.11")
        self.assertEqual(move_of("acknowledge/q1ec1.f.move.11/target/0"), "q1ec1.f.move.11")

    def test_condition_from_experiment_id(self):
        self.assertEqual(condition_of({"experiment_id": "qwen25omni3b_text_only_zs_prompt_v2"}), "text_only")
        self.assertEqual(condition_of({"experiment_id": "qwen25omni3b_pitch_flat_v1_audio_context_zs_prompt_v2"}),
                         "audio_context")
        self.assertEqual(condition_of({"experiment_id": "x", "condition": "audio_only"}), "audio_only")
        self.assertIsNone(condition_of({"experiment_id": "no_condition_here"}))

    def test_both_formats_read_the_same(self):
        eid = "m_audio_only_v"
        legacy = [
            {"sample_id": "hcrc:q1ec1:q1ec1.f.move.11", "experiment_id": eid, "condition": "audio_only",
             "predicted_label": "reply_y", "status": "ok"},
            {"sample_id": "hcrc:q1ec1:q1ec1.g.move.12", "experiment_id": eid, "condition": "audio_only",
             "predicted_label": None, "status": "invalid_output"},
        ]
        shared = [
            {"sample_id": "acknowledge/q1ec1.f.move.11/target/0", "experiment_id": eid,
             "true_label": "acknowledge", "prediction_label": INDEX["reply_y"], "status": "ok"},
            {"sample_id": "align/q1ec1.g.move.12/target/0", "experiment_id": eid,
             "true_label": "align", "prediction_label": "not json", "status": "invalid"},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            keys = ("move", "conversation_id", "condition", "predicted_label")
            a = [{k: r[k] for k in keys} for r in read_rows(write_jsonl(Path(tmp) / "a.jsonl", legacy))]
            b = [{k: r[k] for k in keys} for r in read_rows(write_jsonl(Path(tmp) / "b.jsonl", shared))]
        self.assertEqual(a, b)
        self.assertEqual(a[0], {"move": "q1ec1.f.move.11", "conversation_id": "q1ec1",
                                "condition": "audio_only", "predicted_label": "reply_y"})
        self.assertIsNone(a[1]["predicted_label"])

    def test_ok_row_with_unknown_index_is_refused(self):
        row = {"sample_id": "acknowledge/q1ec1.f.move.11/target/0", "experiment_id": "m_text_only_v",
               "true_label": "acknowledge", "prediction_label": 99, "status": "ok"}
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                read_rows(write_jsonl(Path(tmp) / "p.jsonl", [row]))


@unittest.skipUnless((RESULTS / "predictions_shared.jsonl").is_file(), "committed zero-shot results not present")
class CommittedResultsTests(unittest.TestCase):
    def test_converted_run_reads_like_the_original(self):
        def keyed(path):
            return {(r["experiment_id"], r["move"]): (r["condition"], r["predicted_label"]) for r in read_rows(path)}
        legacy = keyed(RESULTS / "predictions.jsonl")
        shared = keyed(RESULTS / "predictions_shared.jsonl")
        self.assertEqual(len(legacy), 33412)
        self.assertEqual(legacy, shared)


if __name__ == "__main__":
    unittest.main()
