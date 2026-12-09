import contextlib
import io
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from baselines import CONDITIONS
from baselines.__main__ import main
from baselines.backends import FakeBackend
from baselines.data import load_examples
from baselines.fixtures import build_fixture
from baselines.prompts import ConfigError, load_config
from baselines.runner import STATUSES, parse_prediction, run_experiment
from data_loader import check_predictions
from tests.baseline_helpers import read_jsonl, rewrite_record, synthetic_examples

REPO = Path(__file__).resolve().parents[1]
CONFIG = REPO / "baselines" / "configs" / "fixture_v1.json"
HCRC_CONFIG = CONFIG.with_name("hcrc_native_proposed_v1.json")
LABELS = ("inform", "acknowledge", "agree", "query")


FIXTURE_TAGS = {2: "acknowledge", 4: "query", 5: "agree", 7: "acknowledge", 8: "agree"}
CLASS_INDEX = {"inform": 0, "acknowledge": 1, "agree": 2, "query": 3}


def _fid(number):
    """Label-free move key of fixture utterance u<number>; what the backend sees."""
    return f"synthetic:fixture-conv:u{number}"


def _sid(number):
    """Shared clip id of fixture utterance u<number>; what a prediction row carries."""
    return f"{FIXTURE_TAGS[number]}/u{number}/target/0"


def _reasons(run_dir):
    return {(d["sample_id"], d["condition"]): d["reason"] for d in read_jsonl(run_dir / "diagnostics.jsonl")}


class ParsePredictionTests(unittest.TestCase):
    def test_valid_and_fenced(self):
        self.assertEqual(parse_prediction('{"label": "agree"}', LABELS), ("agree", "ok", None))
        self.assertEqual(parse_prediction('  {"label":"query"}\n', LABELS)[:2], ("query", "ok"))
        self.assertEqual(parse_prediction('```json\n{"label": "inform"}\n```', LABELS)[:2], ("inform", "ok"))

    def test_rejections(self):
        for raw in ['{"label": ', "", "   ", None, '{"label": "Agree"}', '{"label": "unknown"}',
                    '{"label": "agree", "label": "agree"}', '{"label": "agree", "reason": "x"}',
                    'The label is {"label": "agree"}', '{"label": "agree"} {"label": "query"}',
                    '["agree"]', '{"label": ["agree"]}', "agree", '```\n{"label": "agree"}']:
            label, status, detail = parse_prediction(raw, LABELS)
            self.assertIsNone(label, raw)
            self.assertEqual(status, "invalid_output", raw)
            self.assertTrue(detail)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixture = build_fixture(self.root / "fx")
        self.examples, self.inputs = load_examples(self.fixture["directories"],
                                                   conversations=self.fixture["conversations"])
        self.config = load_config(CONFIG)

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, name="run", backend=None, examples=None, **kwargs):
        backend = backend or FakeBackend({_fid(4): "malformed",
                                          (_fid(8), "text_context"): "raise",
                                          (_fid(2), "audio_only"): "unknown_label",
                                          (_fid(5), "text_only"): "empty"})
        metadata = run_experiment(examples or self.examples, self.config, backend, self.root / name,
                                  inputs_provenance=self.inputs, **kwargs)
        return metadata, read_jsonl(self.root / name / "predictions.jsonl")

    def test_output_contract_and_failure_statuses(self):
        metadata, rows = self._run()
        n = len(self.examples)
        self.assertEqual(n, 5)
        self.assertEqual(len(rows), 4 * n)
        self.assertEqual(len({(r["sample_id"], r["experiment_id"]) for r in rows}), 4 * n)
        for row in rows:
            self.assertEqual(list(row), ["sample_id", "experiment_id", "true_label", "prediction_label",
                                         "status"])
            self.assertIn(row["status"], STATUSES)
            self.assertEqual(row["prediction_label"] is None, row["status"] != "ok")
            self.assertEqual(row["true_label"], row["sample_id"].split("/", 1)[0])
            if row["status"] == "ok":
                self.assertIn(row["prediction_label"], CLASS_INDEX.values())
        experiments = {r["experiment_id"] for r in rows}
        self.assertEqual(experiments, {e["experiment_id"] for e in metadata["experiments"]})
        self.assertEqual(len(metadata["experiments"]), 4)
        # Same sample set in every condition.
        by_exp = {e: sorted(r["sample_id"] for r in rows if r["experiment_id"] == e) for e in experiments}
        self.assertEqual(len({tuple(v) for v in by_exp.values()}), 1)
        reason = _reasons(self.root / "run")
        for condition in CONDITIONS:
            self.assertEqual(reason[(_sid(4), condition)], "invalid_output")
            self.assertEqual(reason[(_sid(7), condition)],
                             "missing_audio" if condition.startswith("audio_") else "ok")
        self.assertEqual(reason[(_sid(8), "text_context")], "inference_error")
        self.assertEqual(reason[(_sid(2), "audio_only")], "invalid_output")
        self.assertEqual(reason[(_sid(5), "text_only")], "invalid_output")
        # Each reason is written as one of the three statuses check_predictions accepts.
        condition_of = {e["experiment_id"]: e["condition"] for e in metadata["experiments"]}
        status = {(r["sample_id"], condition_of[r["experiment_id"]]): r["status"] for r in rows}
        self.assertEqual(status[(_sid(4), "text_only")], "invalid")
        self.assertEqual(status[(_sid(7), "audio_only")], "error")
        self.assertEqual(status[(_sid(8), "text_context")], "error")
        self.assertEqual(status[(_sid(7), "text_only")], "ok")
        self.assertEqual(metadata["status"], "complete")
        self.assertEqual(metadata["written_records"], 4 * n)
        for entry in metadata["experiments"]:
            self.assertEqual(entry["attempted"], n)
            self.assertEqual(sum(entry["status_counts"].values()), n)
            self.assertEqual(sum(entry["reason_counts"].values()), n)
            self.assertLessEqual(set(entry["status_counts"]), set(STATUSES))
        self.assertEqual(metadata["prediction_contract"]["class_index"], CLASS_INDEX)
        self.assertTrue(metadata["synthetic_fixture"])
        self.assertFalse(metadata["backend_is_real_model"])
        self.assertFalse(metadata["benchmark_ready"])
        self.assertTrue(metadata["research_use"].startswith("NOT A RESEARCH RESULT"))
        self.assertTrue(all(e.startswith("fixture_fake_") for e in experiments))
        diagnostics = read_jsonl(self.root / "run" / "diagnostics.jsonl")
        self.assertEqual([(d["sample_id"], d["experiment_id"]) for d in diagnostics],
                         [(r["sample_id"], r["experiment_id"]) for r in rows])
        audio = [d["audio"] for d in diagnostics if d["condition"] == "audio_only" and d["audio"]]
        self.assertTrue(audio and all(a["method"] == "crop_exported_clip" for a in audio))

    def test_existing_output_directory_is_refused(self):
        (self.root / "run").mkdir()
        with self.assertRaises(FileExistsError):
            self._run()
        self.assertEqual(list((self.root / "run").iterdir()), [])

    def test_rows_pass_check_predictions(self):
        _, rows = self._run()
        splits = self.root / "splits"
        splits.mkdir()
        ids = sorted({r["sample_id"] for r in rows})
        for filename, chosen in (("train.json", ids[:1]), ("eval.json", ids[1:2]), ("test.json", ids[2:])):
            (splits / filename).write_text(json.dumps([{"sample_id": i} for i in chosen]))
        self.assertEqual(check_predictions(self.root / "run" / "predictions.jsonl", splits), rows)

    def test_deterministic_and_independent_of_true_labels(self):
        def predicted(rows):
            return [(r["sample_id"].split("/", 1)[1], r["experiment_id"], r["prediction_label"], r["status"])
                    for r in rows]

        _, first = self._run("a", FakeBackend())
        # Rewrite the true label of every exported clip; predictions must not move.
        for directory in self.fixture["directories"]:
            rewrite_record(directory, lambda r: r.update(
                sample_id="inform/" + r["sample_id"].split("/", 1)[1], true_label="inform"))
        examples, _ = load_examples(self.fixture["directories"],
                                    conversations=self.fixture["conversations"])
        _, second = self._run("b", FakeBackend(), examples=examples)
        self.assertTrue(all(r["true_label"] == "inform" for r in second))
        self.assertEqual(predicted(first), predicted(second))

    def test_interrupted_run_is_marked(self):
        class Interrupting(FakeBackend):
            def generate(self, request):
                if len(self.calls) == 3:
                    raise KeyboardInterrupt
                return super().generate(request)
        with self.assertRaises(KeyboardInterrupt):
            self._run(backend=Interrupting())
        metadata = json.loads((self.root / "run" / "metadata.json").read_text())
        self.assertEqual(metadata["status"], "interrupted")
        self.assertEqual(metadata["written_records"], 3)
        self.assertLess(metadata["written_records"], metadata["expected_records"])

    def test_input_error_and_preflight(self):
        broken = [replace(e, target_start=None) if e.sample_id == _sid(2) else e for e in self.examples]
        self._run(examples=broken, backend=FakeBackend())
        reason = _reasons(self.root / "run")
        self.assertEqual(reason[(_sid(2), "audio_only")], "input_error")
        self.assertEqual(reason[(_sid(2), "text_only")], "ok")
        with self.assertRaisesRegex(ConfigError, "true label"):
            self._run("unlabeled", examples=[replace(e, true_label=None) for e in self.examples])
        with self.assertRaisesRegex(ConfigError, "no class index"):
            run_experiment(self.examples, load_config(CONFIG) | {"label_policy": {
                **self.config["label_policy"], "class_index": {"inform": 0}}},
                FakeBackend(), self.root / "unindexed", inputs_provenance=self.inputs)
        with self.assertRaisesRegex(ConfigError, "duplicate"):
            self._run("dup", examples=self.examples + self.examples[:1])
        other = [replace(e, provenance={**e.provenance, "selection": {"before": 3}}) for e in self.examples]
        with self.assertRaisesRegex(ConfigError, "other than 8 preceding words"):
            self._run("other", examples=other)
        self._run("other-no-context", examples=other, conditions=["text_only", "audio_only"])

    def test_backend_requests_and_outputs_do_not_expose_true_labels_or_paths(self):
        by_move, inputs = synthetic_examples(self.root / "", root="TRUE_LABEL_DIR_SENTINEL")
        examples = list(by_move.values())
        backend = FakeBackend({examples[0].move_key: "raise"})
        run_experiment(examples, self.config, backend, self.root / "leak", inputs_provenance=inputs)
        # The clip id and the true label are in the prediction rows. A request has neither.
        self.assertEqual(len(backend.calls), 4 * len(examples))
        for request in backend.calls:
            sent = json.dumps([request.key, request.describe()])
            self.assertNotIn("/target/0", sent)
            for example in examples:
                self.assertNotIn(f'"{example.true_label}"', sent)
                self.assertNotIn(f"{example.true_label}/", sent)
        self.assertEqual({r["reason"] for r in read_jsonl(self.root / "leak" / "diagnostics.jsonl")
                          if r["sample_id"] == examples[0].sample_id}, {"inference_error"})
        for path in (self.root / "leak").iterdir():
            text = path.read_text(encoding="utf-8")
            self.assertNotIn("SENTINEL", text, path.name)
            self.assertNotIn(self.tmp.name.replace("\\", "/"), text.replace("\\\\", "/"), path.name)


class ConvertLegacyTests(unittest.TestCase):
    def test_old_rows_become_rows_check_predictions_accepts(self):
        from baselines.convert_legacy import convert
        old = [("hcrc:c1:c1.f.move.2", "text_only", "agree", "ok"),
               ("hcrc:c1:c1.g.move/3", "text_only", None, "invalid_output"),
               ("hcrc:c1:c1.f.move.2", "audio_only", None, "missing_audio"),
               ("hcrc:c1:c1.g.move/3", "audio_only", None, "input_error")]
        tags = {"c1.f.move.2": "query", "c1.g.move/3": "agree"}
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            (tmp / "old.jsonl").write_text("".join(json.dumps(
                {"sample_id": s, "experiment_id": f"m_{c}_v", "condition": c, "predicted_label": label,
                 "status": status}) + chr(10) for s, c, label, status in old))
            self.assertEqual(convert(tmp / "old.jsonl", tmp / "new.jsonl", labels=lambda c: tags,
                                     table=CLASS_INDEX), 4)
            ids = ["query/c1.f.move.2/target/0", "agree/c1.g.move%2F3/target/0"]
            for filename, chosen in (("train.json", ids[:1]), ("eval.json", ids[1:]), ("test.json", [])):
                (tmp / filename).write_text(json.dumps([{"sample_id": i} for i in chosen]))
            rows = check_predictions(tmp / "new.jsonl", tmp)
            self.assertEqual([(r["sample_id"], r["true_label"], r["prediction_label"], r["status"])
                              for r in rows],
                             [(ids[0], "query", 2, "ok"), (ids[1], "agree", None, "invalid"),
                              (ids[0], "query", None, "error"), (ids[1], "agree", None, "error")])
            self.assertEqual([r["experiment_id"] for r in rows],
                             ["m_text_only_v", "m_text_only_v", "m_audio_only_v", "m_audio_only_v"])
            with self.assertRaises(FileExistsError):
                convert(tmp / "old.jsonl", tmp / "new.jsonl", labels=lambda c: tags, table=CLASS_INDEX)
            with self.assertRaisesRegex(ValueError, "no tag in the annotations"):
                convert(tmp / "old.jsonl", tmp / "other.jsonl", labels=lambda c: {}, table=CLASS_INDEX)


class CliTests(unittest.TestCase):
    def test_fixture_cli_runs_and_refuses_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["--backend", "fake", "--fixture", "--conditions", "all",
                                       "--output", str(output)]), 0)
            self.assertIn("NOT A RESEARCH RESULT", stdout.getvalue())
            rows = read_jsonl(output / "predictions.jsonl")
            self.assertEqual(len(rows), 20)
            reason = _reasons(output)
            self.assertEqual(reason[(_sid(4), "text_only")], "invalid_output")
            self.assertEqual(reason[(_sid(8), "text_context")], "inference_error")
            self.assertEqual(reason[(_sid(7), "audio_only")], "missing_audio")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                main(["--backend", "fake", "--fixture", "--output", str(output)])

    def test_exports_without_known_annotations_are_rejected_before_inference(self):
        # A synthetic export is not in the HCRC corpus, so the default lookup must refuse it.
        with tempfile.TemporaryDirectory() as tmp:
            fixture = build_fixture(Path(tmp) / "fx")
            args = ["--backend", "fake", "--output", str(Path(tmp) / "run"), "--config", str(CONFIG),
                    "--exports", str(fixture["export_root"])]
            with contextlib.redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exit_:
                main(args)
            self.assertEqual(exit_.exception.code, 2)
            self.assertIn("annotations are unavailable", stderr.getvalue())
            self.assertFalse((Path(tmp) / "run").exists())

    def test_real_runs_require_a_config_and_a_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            for args in (["--split", "test"], ["--exports", tmp], ["--config", str(CONFIG)]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exit_:
                    main(["--backend", "fake", "--output", str(Path(tmp) / "run")] + args)
                self.assertEqual(exit_.exception.code, 2)

    @unittest.skipUnless((REPO / "exports" / "splits" / "test.json").is_file(),
                         "repository export and split files are not present")
    def test_committed_test_split_runs_text_conditions(self):
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "run"
            with contextlib.redirect_stdout(io.StringIO()) as stdout:
                self.assertEqual(main(["--backend", "fake", "--split", "test", "--config", str(HCRC_CONFIG),
                                       "--conditions", "text_only,text_context", "--output", str(output)]), 0)
            rows = read_jsonl(output / "predictions.jsonl")
            self.assertTrue(rows and all(r["status"] == "ok" for r in rows))
            # The rows are keyed by the split file's sample ids and pass Member 4's preflight.
            split = json.loads((REPO / "exports" / "splits" / "test.json").read_text())
            self.assertEqual({r["sample_id"] for r in rows}, {s["sample_id"] for s in split})
            self.assertEqual({(r["sample_id"], r["true_label"]) for r in rows},
                             {(s["sample_id"], s["true_label"]) for s in split})
            self.assertEqual(check_predictions(output / "predictions.jsonl"), rows)
            self.assertIn(f"check_predictions: {len(rows)} rows accepted", stdout.getvalue())
            metadata = json.loads((output / "metadata.json").read_text())
            self.assertEqual(metadata["inputs"]["split"], "test")
            self.assertEqual(metadata["inputs"]["context_without_exported_window"], 0)
            self.assertFalse(metadata["backend_is_real_model"])
            text = "".join(p.read_text(encoding="utf-8") for p in output.iterdir())
            self.assertNotIn("exports/", text.replace("\\\\", "/"))


if __name__ == "__main__":
    unittest.main()
